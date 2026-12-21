import dask.array as da
import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st
from xarray.core.indexing import NumpyIndexingAdapter, VectorizedIndexer

import parcels._strategies.chunk_cached_array as ccast
from parcels._chunk_cached_array import ChunkCachedArray, wrap_dataset
from parcels._core.warnings import FieldSetWarning, FileWarning


def _expected_vindex(cca: ChunkCachedArray, indexer: VectorizedIndexer) -> np.ndarray:
    """Reference result for vectorized indexing, using xarray's numpy backend."""
    return NumpyIndexingAdapter(cca.array.compute()).vindex[indexer]


def _counting_array(data, chunks, reads):
    """A dask array that counts how often a source block is read."""
    src = da.from_array(data, chunks=chunks)

    def count(block):
        reads["n"] += 1
        return block

    # meta= stops dask calling `count` once up front to infer the output type (that would add 1)
    return src.map_blocks(count, meta=np.array((), dtype=src.dtype))


@st.composite
def cca_and_vectorized_indexer(draw, **kwargs) -> tuple[ChunkCachedArray, VectorizedIndexer]:
    cca = draw(ccast.chunk_cached_array())
    indexer = draw(ccast.vectorized_indexer(cca.shape, **kwargs))
    return cca, indexer


# Dask can be slow on first call, which would otherwise trip Hypothesis' deadline
no_deadline = settings(deadline=None)


# --- Strategies ---


@given(ccast.chunk_cached_array())
@no_deadline
def test_chunk_cached_array_strategy(cca):
    assert isinstance(cca, ChunkCachedArray)
    assert isinstance(cca.array, da.Array)


@given(ccast.numpy_array().flatmap(lambda arr: st.tuples(st.just(arr), ccast.dask_array(arr))))
@no_deadline
def test_dask_array_strategy_preserves_values(arrays):
    arr, darr = arrays
    np.testing.assert_array_equal(darr.compute(), arr)


@given(ccast.numpy_array().flatmap(lambda arr: st.tuples(st.just(arr), ccast.vectorized_indexer(arr.shape))))
@no_deadline
def test_vectorized_indexer_strategy_is_valid_for_numpy(args):
    arr, indexer = args
    NumpyIndexingAdapter(arr).vindex[indexer]  # shouldn't error


@given(
    ccast.numpy_array().flatmap(lambda arr: st.tuples(st.just(arr), ccast.out_of_bounds_vectorized_indexer(arr.shape)))
)
@no_deadline
def test_out_of_bounds_vectorized_indexer_strategy_raises_for_numpy(args):
    arr, indexer = args
    with pytest.raises(IndexError):
        NumpyIndexingAdapter(arr).vindex[indexer]


# --- Vectorized indexing ---


@given(cca_and_vectorized_indexer(allow_slices=False, allow_broadcasting=False, max_index_dims=1, min_index_side=1))
@no_deadline
def test_vindex_1d_integer_arrays(args):
    """The case used within Parcels: one (non-empty) 1D integer array per dimension, all of equal length."""
    cca, indexer = args
    np.testing.assert_array_equal(cca.vindex[indexer], _expected_vindex(cca, indexer))


@given(cca_and_vectorized_indexer(allow_slices=False, allow_broadcasting=False, max_index_dims=1, min_index_side=1))
@no_deadline
def test_vindex_repeated_indexing_uses_cache_consistently(args):
    cca, indexer = args
    expected = _expected_vindex(cca, indexer)
    np.testing.assert_array_equal(cca.vindex[indexer], expected)
    np.testing.assert_array_equal(cca.vindex[indexer], expected)  # now (partially) served from cache
    assert cca.cache.current_bytes <= cca.cache._max_bytes


@given(cca_and_vectorized_indexer(allow_slices=False, max_index_dims=1, max_index_side=0))
@no_deadline
def test_vindex_empty_integer_arrays(args):
    cca, indexer = args
    np.testing.assert_array_equal(cca.vindex[indexer], _expected_vindex(cca, indexer))


@given(cca_and_vectorized_indexer(allow_slices=False, max_index_dims=1, min_index_side=1))
@no_deadline
def test_vindex_1d_integer_arrays_broadcasting(args):
    cca, indexer = args
    np.testing.assert_array_equal(cca.vindex[indexer], _expected_vindex(cca, indexer))


@given(cca_and_vectorized_indexer(allow_slices=False, allow_broadcasting=False, min_index_dims=2, min_index_side=1))
@no_deadline
def test_vindex_nd_integer_arrays(args):
    cca, indexer = args
    np.testing.assert_array_equal(cca.vindex[indexer], _expected_vindex(cca, indexer))


@given(cca_and_vectorized_indexer().filter(lambda args: any(isinstance(k, slice) for k in args[1].tuple)))
@no_deadline
def test_vindex_integer_arrays_and_slices(args):
    cca, indexer = args
    np.testing.assert_array_equal(cca.vindex[indexer], _expected_vindex(cca, indexer))


@given(cca_and_vectorized_indexer())
@no_deadline
def test_vindex_any_vectorized_indexer(args):
    cca, indexer = args
    np.testing.assert_array_equal(cca.vindex[indexer], _expected_vindex(cca, indexer))


@st.composite
def cca_and_out_of_bounds_vectorized_indexer(draw, **kwargs) -> tuple[ChunkCachedArray, VectorizedIndexer]:
    cca = draw(ccast.chunk_cached_array())
    indexer = draw(ccast.out_of_bounds_vectorized_indexer(cca.shape, **kwargs))
    return cca, indexer


@given(cca_and_out_of_bounds_vectorized_indexer(allow_slices=False))
@no_deadline
def test_vindex_out_of_bounds_raises_index_error(args):
    cca, indexer = args
    with pytest.raises(IndexError):
        cca.vindex[indexer]


# --- Parallelization ---


@pytest.mark.parametrize("parallel", [True, False])
def test_vindex_when_cache_holds_part_of_one_lookup(parallel):
    """A cached block must survive this lookup's own new blocks (crashed the prototype with a too-small cache)."""
    data = np.random.default_rng(0).random((4, 40, 60)).astype("float32")
    arr = da.from_array(data, chunks=(2, 20, 30))
    block_bytes = 2 * 20 * 30 * 4
    cca = ChunkCachedArray(arr, 2 * block_bytes, time_axis=0, parallel=parallel, prefetch=False)
    t, y, x = np.zeros(4, int), np.array([0, 0, 25, 25]), np.array([0, 35, 0, 35])  # 4 blocks, cache holds 2
    cca._raw_vindex(t[:2], y[:2], x[:2])  # two of them are now cached
    np.testing.assert_array_equal(cca._raw_vindex(t, y, x), data[t, y, x])


def test_parallel_fetch_runs_shared_reads_once():
    """Two blocks built from the same source read (like the global wrap column) download it once."""
    data = np.random.default_rng(0).random((2, 20, 30)).astype("float32")
    reads = {"n": 0}
    src = _counting_array(data, (2, 20, 30), reads)
    wrapped = da.concatenate([src, src[..., :1]], axis=-1)  # lon block 0 + a 1-column copy of it
    cca = ChunkCachedArray(wrapped, 10**9, parallel=True, prefetch=False)
    cca._raw_vindex(np.array([0, 0]), np.array([0, 0]), np.array([0, 30]))
    assert reads["n"] == 1


def test_parallel_fetch_limits_dask_workers(monkeypatch):
    from parcels._chunk_cached_array import core

    calls = {}

    def fake_compute(*arrays, num_workers=None):
        calls["num_workers"] = num_workers
        return tuple(np.ones((1,), dtype="float32") for _ in arrays)

    monkeypatch.setattr(core.dask, "compute", fake_compute)
    arr = da.zeros((2,), chunks=1)
    core._compute_blocks({(0,): arr.blocks[(0,)], (1,): arr.blocks[(1,)]}, parallel=True)
    assert calls["num_workers"] == 1


def test_sequential_fetch_limits_dask_workers():
    from parcels._chunk_cached_array import core

    class SingleBlock:
        def __init__(self):
            self.num_workers = None

        def compute(self, num_workers=None):
            self.num_workers = num_workers
            return np.ones((1,), dtype="float32")

    block = SingleBlock()
    result = core._compute_blocks({(0,): block}, parallel=False)
    assert block.num_workers == 1
    assert result[(0,)].shape == (1,)


# --- wrap_dataset ---


def test_wrap_dataset_culls_graph_and_keeps_values():
    """Like a Copernicus product: the source covers far more time than we use."""
    data = np.arange(40 * 6 * 8, dtype="float32").reshape(40, 6, 8)
    source = da.from_array(data, chunks=(1, 3, 4))  # 160 source chunks
    ds = xr.Dataset({"U": (("time", "lat", "lon"), source[:4])})  # we only use 4 time steps (16 chunks)
    wrapped = wrap_dataset(ds, max_cache_bytes=10**9)
    arr = wrapped.variables["U"]._data.array
    assert len(arr.__dask_graph__()) < len(ds.U.data.__dask_graph__())  # culled
    np.testing.assert_array_equal(arr.compute(), data[:4])


def test_wrap_dataset_twice_applies_new_settings():
    ds = xr.Dataset({"U": (("time", "lat", "lon"), da.zeros((4, 4, 4), chunks=2))})
    once = wrap_dataset(ds, max_cache_bytes=10**9, prefetch=True)
    twice = wrap_dataset(once, max_cache_bytes=10**6, prefetch=False)
    cca = twice.variables["U"]._data
    assert isinstance(cca.array, da.Array)  # wraps the source, not the old wrapper
    assert not cca.prefetch
    assert cca.cache._max_bytes == 10**6


# --- prefetching ---


def _time_blocks_held(cca, time_indices):
    """Look up one point per time index; return the time blocks then cached or downloading."""
    for t in time_indices:
        cca._raw_vindex(np.array([t]), np.array([0]), np.array([0]))
    return {k[0] for k in cca._inflight} | {k[0] for k in cca.cache._cache}


def test_prefetch_follows_time_forward():
    data = np.random.default_rng(0).random((12, 4, 4)).astype("float32")
    cca = ChunkCachedArray(da.from_array(data, chunks=(2, 4, 4)), 10**9, time_axis=0, prefetch=True)
    held = _time_blocks_held(cca, [0, 2, 4])  # time blocks 0, 1, 2
    assert 3 in held  # the next block, going forward, was fetched ahead


def test_prefetch_follows_time_backward():
    data = np.random.default_rng(0).random((12, 4, 4)).astype("float32")
    cca = ChunkCachedArray(da.from_array(data, chunks=(2, 4, 4)), 10**9, time_axis=0, prefetch=True)
    held = _time_blocks_held(cca, [11, 9, 7])  # time blocks 5, 4, 3
    assert 2 in held  # the next block, going backward, was fetched ahead


def test_no_prefetch_without_time_axis():
    cca = ChunkCachedArray(da.zeros((4, 4), chunks=2), 10**9, time_axis=None, prefetch=True)
    cca._raw_vindex(np.array([0]), np.array([0]))
    assert not cca._inflight


def test_failed_prefetch_is_raised_when_block_is_needed():
    data = np.zeros((4, 2), dtype="float32")
    calls = {"n": 0}

    def fail_on_block_1(block, block_info=None):
        if block_info[0]["chunk-location"][0] == 1:
            calls["n"] += 1
            raise OSError("network down")
        return block

    arr = da.from_array(data, chunks=(2, 2)).map_blocks(fail_on_block_1, dtype="float32")
    cca = ChunkCachedArray(arr, 10**9, time_axis=0, prefetch=True)
    cca._raw_vindex(np.array([0]), np.array([0]))  # starts prefetching block 1, which fails
    with pytest.raises(OSError, match="network down"):
        cca._raw_vindex(np.array([2]), np.array([0]))  # needs block 1: retried in the foreground, raises


# --- Memory trimming ---


def test_release_freed_memory_is_a_noop_without_glibc(monkeypatch):
    from parcels._chunk_cached_array import _memory

    monkeypatch.setattr(_memory, "_MALLOC_TRIM", None)
    _memory.release_freed_memory()  # must not raise


def test_memory_released_only_when_new_blocks_arrive(monkeypatch):
    from parcels._chunk_cached_array import core

    calls = []
    monkeypatch.setattr(core, "release_freed_memory", lambda: calls.append(1))
    cca = ChunkCachedArray(da.zeros((4, 4), chunks=2), 10**9, prefetch=False)
    cca._raw_vindex(np.array([0]), np.array([0]))  # downloads a block
    cca._raw_vindex(np.array([0]), np.array([0]))  # cache hit
    assert calls == [1]


# --- warnings ---


def test_warns_when_cache_cannot_hold_two_time_chunks():
    ds = xr.Dataset({"U": (("time", "lat", "lon"), da.zeros((10, 100, 100), chunks=(5, 100, 100), dtype="float32"))})
    with pytest.warns(FieldSetWarning, match="chunk cache holds"):
        wrap_dataset(ds, max_cache_bytes=100_000)  # two time chunks = 400 kB


def test_no_cache_warning_when_it_fits(recwarn):
    ds = xr.Dataset({"U": (("time", "lat", "lon"), da.zeros((10, 100, 100), chunks=(5, 100, 100), dtype="float32"))})
    wrap_dataset(ds, max_cache_bytes=10**9)
    assert not [w for w in recwarn if issubclass(w.category, FieldSetWarning)]


@pytest.fixture
def stored_daily(tmp_path):
    """20 'days' stored one day per chunk, like the Copernicus ARCO store."""
    ds = xr.Dataset(
        {"U": (("time", "lat", "lon"), np.random.default_rng(0).random((20, 8, 12)).astype("float32"))},
        coords={"time": np.arange(20), "lat": np.arange(8), "lon": np.arange(12)},
    )
    path = tmp_path / "store.zarr"
    ds.to_zarr(path, encoding={"U": {"chunks": (1, 4, 6)}}, consolidated=False)
    # Read in 2-day pieces counted from day 0, like copernicusmarine with chunk_size_limit=5
    return xr.open_zarr(path, chunks={"time": 2, "lat": 4, "lon": 6}, consolidated=False)


def test_warns_on_misaligned_time_chunks(stored_daily):
    ds = stored_daily.isel(time=slice(1, 13)).chunk(time=2)  # starts mid-piece
    with pytest.warns(FileWarning, match=r"don't line up.*up to \d\.\dx"):
        wrap_dataset(ds, max_cache_bytes=10**9)


def test_no_warning_on_aligned_time_chunks(stored_daily, recwarn):
    wrap_dataset(stored_daily.isel(time=slice(0, 12)).chunk(time=2), max_cache_bytes=10**9)
    assert not [w for w in recwarn if issubclass(w.category, FileWarning)]


def test_no_warning_for_global_wrap_column(stored_daily, recwarn):
    ds = stored_daily.isel(time=slice(0, 12))
    wrapped = xr.concat([ds, ds.isel(lon=slice(0, 1))], dim="lon")  # shares reads along longitude only
    wrap_dataset(wrapped, max_cache_bytes=10**9)
    assert not [w for w in recwarn if issubclass(w.category, FileWarning)]
