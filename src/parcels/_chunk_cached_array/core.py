from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from typing import TYPE_CHECKING, Any

import dask
import numpy as np
from xarray.core.indexing import BasicIndexer, ExplicitlyIndexedNDArrayMixin, OuterIndexer, VectorizedIndexer
from xarray.namedarray.pycompat import is_duck_array

from ._checks import warn_if_cache_too_small, warn_if_time_chunks_misaligned
from ._memory import release_freed_memory
from .lru_cache import ByteBoundedLRUCache

if TYPE_CHECKING:
    import dask.array
    import xarray as xr

# Up to four concurrent prefetch batches (roughly one batch per field). Each Dask
# batch is limited to one thread below, so this pool does not create nested
# CPU-sized Dask thread pools.
_CPU_COUNT = min(4, os.cpu_count() or 1)
_PREFETCH_POOL: ThreadPoolExecutor | None = None


def _prefetch_pool() -> ThreadPoolExecutor:
    """One small pool for all chunk caches"""
    global _PREFETCH_POOL
    if _PREFETCH_POOL is None:
        _PREFETCH_POOL = ThreadPoolExecutor(max_workers=_CPU_COUNT, thread_name_prefix="parcels-prefetch")
    return _PREFETCH_POOL


def _compute_blocks(
    blocks: dict[tuple[int, ...], dask.array.Array], *, parallel: bool
) -> dict[tuple[int, ...], np.ndarray]:
    """Compute {chunk key: lazy block} into {chunk key: numpy array}: all in one go, or one by one."""
    if parallel:
        # One compute: Dask runs any read shared between blocks once, using one worker.
        return dict(zip(blocks, dask.compute(*blocks.values(), num_workers=1), strict=True))
    return {key: block.compute(num_workers=1) for key, block in blocks.items()}


def wrap_dataset(ds: xr.Dataset, max_cache_bytes: int, *, parallel: bool = True, prefetch: bool = True) -> xr.Dataset:
    """Replace all dask-backed data variables with ChunkCachedArray wrappers.

    Returns a shallow copy of the dataset. Each dask-backed data variable's
    internal ``variable._data`` is swapped for a ``ChunkCachedArray`` that
    caches chunks on vectorized indexing. Coordinate variables are loaded
    eagerly into memory to avoid dask task-graph overhead on every
    ``.isel()`` call.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset (not modified).
    max_cache_bytes : int
        Maximum cache size in bytes, per variable.
    parallel : bool, optional
        Download all missing chunks as one Dask compute batch. Defaults to True.
        Dask is limited to one internal worker per batch.
    prefetch : bool, optional
        While kernels are executed, download the next time chunk in the background. Defaults to True.

    Returns
    -------
    xr.Dataset
        Copy with dask arrays wrapped in ChunkCachedArray. Data variables that
        were already ChunkCachedArray-backed are wrapped again, around the dask
        array they wrap, with ``max_cache_bytes``; their caches are reset.
    """
    from dask.base import is_dask_collection

    ds = ds.copy()
    # Load coordinates eagerly — they are small 1D arrays and keeping them
    # as dask arrays causes expensive task-graph construction on every .isel().
    for name in list(ds.coords):
        # During grid construction dask backed time varying z data is backed by a ChunkCachedArray, time varying z
        # coordinates can be large, so we don't load automatically
        if isinstance(ds[name].variable._data, ChunkCachedArray):
            continue
        ds[name].load()
    for name in ds.data_vars:
        var = ds.variables[name]
        data: Any = var._data
        if isinstance(data, ChunkCachedArray):
            data = data.array
        if is_duck_array(data) and is_dask_collection(data):
            # Cull the graph to this variable's own tasks once, so each block fetch doesn't re-scan
            # everything the source dataset defines (e.g. a whole remote copernicusmarine product)
            (arr,) = dask.optimize(data)
            time_axis = var.dims.index("time") if "time" in var.dims else None
            warn_if_cache_too_small(name, arr, max_cache_bytes, time_axis)
            warn_if_time_chunks_misaligned(name, arr, var.dims)
            var._data = ChunkCachedArray(  # type: ignore[assignment]
                arr, max_cache_bytes, time_axis=time_axis, parallel=parallel, prefetch=prefetch
            )
    return ds


def unwrap_dataset(ds: xr.Dataset) -> xr.Dataset:
    """Replace all ChunkCachedArray-backed data variables with the dask arrays they wrap.

    Inverse of :func:`wrap_dataset` for the data variables. Returns a shallow
    copy of the dataset; the cached chunks are dropped. Coordinates that
    ``wrap_dataset`` loaded into memory stay loaded.

    Parameters
    ----------
    ds : xr.Dataset
        Source dataset (not modified).

    Returns
    -------
    xr.Dataset
        Copy with ChunkCachedArray-backed data variables restored to dask arrays.
    """
    ds = ds.copy()
    for name in ds.data_vars:
        var = ds.variables[name]
        if isinstance(var._data, ChunkCachedArray):
            var._data = var._data.array  # type: ignore[assignment]
    return ds


class ChunkCachedArray(ExplicitlyIndexedNDArrayMixin):
    """Chunk-level LRU cache on top of a dask array for vectorized indexing.

    Implements xarray's ExplicitlyIndexed protocol so it can be used as
    a drop-in replacement for the dask array in ``da.data``. Xarray's
    ``.isel()`` with vectorized indexers will route through ``_vindex_get``,
    which uses the chunk cache. Other indexing modes delegate to the
    underlying dask array.

    On each vectorized index:
      1. Maps global indices -> (chunk_coord, local_index) per dimension.
      2. Fetches missing chunks via dask_array.blocks[...].compute().
      3. Assembles the result from cached numpy arrays.
    """

    def __init__(
        self,
        dask_array: dask.array.Array,
        max_cache_bytes: int,
        *,
        time_axis: int | None = None,
        parallel: bool = True,
        prefetch: bool = True,
    ) -> None:
        self.array = dask_array
        self.cache = ByteBoundedLRUCache(max_cache_bytes)
        self.time_axis = time_axis
        self.parallel = parallel
        self.prefetch = prefetch and time_axis is not None  # If no time_axis, then we don't know what to prefetch!
        self._inflight: dict[tuple[int, ...], Future] = {}  # Chunk key -> background download
        self._time_direction = 1  # +1 for forward in time, -1 for backward; inferred from lookups
        self._last_time_blocks: tuple[int, int] | None = None

        # Precompute chunk boundaries per dimension.
        # _boundaries[d] is a 1D array of cumulative chunk sizes, e.g., [0, 15, 30].
        self._boundaries: list[np.ndarray] = []
        for dim_chunks in dask_array.chunks:
            self._boundaries.append(np.concatenate(([0], np.cumsum(dim_chunks))))

    def get_duck_array(self):
        raise NotImplementedError(
            "Full materialisation of the ChunkCachedArray is not supported, as it has serious (negative) "
            "performance implications. See discussion in https://github.com/Parcels-code/Parcels/issues/2910. "
            "Feel free to continue that discussion if you're running into this error message in your simulations."
        )

    def _raw_vindex(self, *indices: np.ndarray) -> np.ndarray:
        """Vectorized indexing with chunk caching.

        Parameters
        ----------
        *indices : np.ndarray
            One integer index array per dimension. The arrays are broadcast against each other.

        Returns
        -------
        np.ndarray
            Array with the broadcast shape of ``indices`` holding the selected values.
        """
        ndim = len(self.array.chunks)
        assert len(indices) == ndim

        # Step 0: Broadcast the index arrays and flatten them into a list of points,
        # restoring the broadcast shape at the end.
        broadcast = np.broadcast_arrays(*indices)
        out_shape = broadcast[0].shape
        indices = tuple(idx.ravel() for idx in broadcast)
        n_points = int(np.prod(out_shape))
        if n_points == 0:
            return np.empty(out_shape, dtype=self.array.dtype)

        # Step 1: Map global indices to chunk coords and local indices.
        # Normalize negative indices (e.g. -1 → last element) to positive,
        # matching standard numpy fancy-indexing semantics.
        normalized = []
        for d, idx in enumerate(indices):
            size = self.array.shape[d]
            out_of_bounds = (idx < -size) | (idx >= size)
            if out_of_bounds.any():
                raise IndexError(f"index {idx[out_of_bounds][0]} is out of bounds for axis {d} with size {size}")
            normalized.append(np.where(idx < 0, idx + size, idx))
        indices = tuple(normalized)
        chunk_ids = np.empty((ndim, n_points), dtype=np.intp)
        local_indices = np.empty((ndim, n_points), dtype=np.intp)
        for d in range(ndim):
            cid = np.searchsorted(self._boundaries[d], indices[d], side="right") - 1
            chunk_ids[d] = cid
            local_indices[d] = indices[d] - self._boundaries[d][cid]

        # Step 2: Group points by chunk using a structured array for vectorized grouping.
        # Encode each point's chunk coords as a single int for fast grouping.
        # Use np.ravel_multi_index on chunk_ids to get a flat chunk key per point.
        numblocks = np.array(self.array.numblocks, dtype=np.intp)
        flat_keys = np.ravel_multi_index(chunk_ids, numblocks)

        # Sort points by flat chunk key to group them.
        sort_order = np.argsort(flat_keys, kind="quicksort")
        sorted_flat_keys = flat_keys[sort_order]  # type: ignore[call-overload]

        # Find group boundaries.
        boundaries = np.concatenate(([0], np.flatnonzero(np.diff(sorted_flat_keys)) + 1, [n_points]))

        # Step 3: get every block this lookup needs. Keep a reference to each one, so a block that was a
        # cache hit can't be evicted by this lookup's own new blocks before we read it
        n_collected = self._collect_finished_prefetches()
        groups = []  # (chunk key, positions of the points in that chunk)
        blocks = {}  # chunk key -> numpy array, for every block this lookup uses
        arrived = {}  # chunk key -> numpy array, for blocks that weren't cached yet
        missing = {}  # chunk key -> lazy dask block, to download now
        for g in range(len(boundaries) - 1):
            grp_indices = sort_order[boundaries[g] : boundaries[g + 1]]
            key = tuple(int(chunk_ids[d, grp_indices[0]]) for d in range(ndim))
            groups.append((key, grp_indices))
            chunk_data = self.cache.get(key)
            if chunk_data is not None:
                blocks[key] = chunk_data
            elif key in self._inflight:
                future = self._inflight.pop(key)
                if future.exception() is None:  # waits for that background dl to finish
                    arrived[key] = future.result()[key]
                else:  # The background download failed
                    missing[key] = self.array.blocks[key]
            else:
                missing[key] = self.array.blocks[key]
        if missing:
            arrived.update(_compute_blocks(missing, parallel=self.parallel))
        for key, chunk_data in arrived.items():
            self.cache.put(key, chunk_data)
        blocks.update(arrived)

        if arrived or n_collected:
            release_freed_memory()
        if self.prefetch:
            self._prefetch_next([key for key, _ in groups])

        # Step 4: assemble the result from the blocks we hold
        out = np.empty(n_points, dtype=self.array.dtype)
        for key, grp_indices in groups:
            local_idx = tuple(local_indices[d, grp_indices] for d in range(ndim))
            out[grp_indices] = blocks[key][local_idx]
        return out.reshape(out_shape)

    def _collect_finished_prefetches(self) -> int:
        """Move finished background downloads into the cache. Returns how many"""
        n = 0
        for key, future in list(self._inflight.items()):
            if future.done():
                del self._inflight[key]
                if future.exception() is None:  # Failed ones are fetched again when needed
                    self.cache.put(key, future.result()[key])
                    n += 1
        return n

    def _prefetch_next(self, keys: list[tuple[int, ...]]) -> None:
        """Start downloading, in the background, the next time block of every block this lookup used"""
        t = self.time_axis
        assert t is not None  # prefetch is only on when there is a time axis (tells mypy too)
        lo, hi = min(k[t] for k in keys), max(k[t] for k in keys)
        if self._last_time_blocks is not None:  # Infer the direction of time from successive lookups
            if hi > self._last_time_blocks[1]:
                self._time_direction = 1
            elif lo < self._last_time_blocks[0]:
                self._time_direction = -1
        self._last_time_blocks = (lo, hi)

        ahead: dict[tuple[int, ...], dask.array.Array] = {}
        for key in keys:
            nxt = key[:t] + (key[t] + self._time_direction,) + key[t + 1 :]  # same block, one step along time
            if 0 <= nxt[t] < self.array.numblocks[t] and nxt not in self._inflight and nxt not in self.cache:
                ahead[nxt] = self.array.blocks[nxt]
        if ahead:
            future = _prefetch_pool().submit(_compute_blocks, ahead, parallel=self.parallel)
            for key in ahead:  # One background job for the batch
                self._inflight[key] = future

    # --- ExplicitlyIndexed protocol ---

    def _vindex_get(self, indexer: VectorizedIndexer):
        # Dimensions not given an indexer in ``.isel()`` (e.g. a size-1 ``mockZ``)
        # arrive as slices. Under vectorized indexing semantics the output has the
        # broadcast dims of the array indexers first, then one dim per slice. Expand
        # each slice to an index array over its own trailing dim to match.
        key = indexer.tuple
        slices = [np.arange(n)[k] for k, n in zip(key, self.array.shape, strict=True) if isinstance(k, slice)]
        slice_grids = iter(np.meshgrid(*slices, indexing="ij", sparse=True))
        trailing = (np.newaxis,) * len(slices)
        return self._raw_vindex(
            *(next(slice_grids) if isinstance(k, slice) else np.asarray(k)[(..., *trailing)] for k in key)
        )

    def _oindex_get(self, indexer: OuterIndexer):
        # Delegate to dask for orthogonal indexing
        return self.array[indexer.tuple]

    def __getitem__(self, indexer):
        if isinstance(indexer, VectorizedIndexer):
            return self._vindex_get(indexer)
        if isinstance(indexer, OuterIndexer):
            return self._oindex_get(indexer)
        if isinstance(indexer, BasicIndexer):
            return self.array[indexer.tuple]
        return self.array[indexer]
