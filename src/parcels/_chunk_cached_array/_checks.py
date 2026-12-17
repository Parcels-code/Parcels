"""Setup time checks that warn when chunk caching is likely to be slow"""

from __future__ import annotations

import math
import warnings
from collections import defaultdict
from collections.abc import Hashable

from dask.core import get_dependencies

from parcels._core.warnings import FieldSetWarning, FileWarning

# Report warnings at the user's `fieldset.to_chunk_cached_arrays()` line, five calls up:
# warnings.warn -> check -> wrap_dataset -> ModelData.to_chunk_cached_arrays -> FieldSet.to_chunk_cached_arrays -> user.
# Update this if that call chain changes (e.g. when wrapping becomes automatic, #3005).
_STACKLEVEL = 5


def required_cache_bytes_per_field(arr, time_axis: int | None) -> int:
    """Bytes one field's cache needs: three consecutive time chunks across the whole domain (a step interpolates between two times, and one for prefetching)."""
    if time_axis is None:
        return arr.nbytes
    rest = math.prod(n for d, n in enumerate(arr.shape) if d != time_axis)
    return 3 * max(arr.chunks[time_axis]) * rest * arr.dtype.itemsize


def warn_if_cache_too_small(name: Hashable, arr, max_cache_bytes: int, time_axis: int | None) -> None:
    needed = required_cache_bytes_per_field(arr, time_axis)
    if needed <= max_cache_bytes:
        return
    suggested = math.ceil(needed / 100_000_000) * 100_000_000
    warnings.warn(
        f"Field {name!r}: two time chunks need {needed / 1e6:.0f} MB, but the chunk cache holds "
        f"{max_cache_bytes / 1e6:.0f} MB, so chunks may be downloaded repeatedly. Use "
        f"`to_chunk_cached_arrays(max_cache_bytes={suggested})` or smaller time chunks.",
        FieldSetWarning,
        stacklevel=_STACKLEVEL,
    )


def _shared_source_reads(arr) -> tuple[dict, int]:
    """Find the source reads that more than one output chunk depends on.

    A source read is a task that loads data from storage: all of its inputs are leaves of the graph.

    Returns
    -------
    shared : dict
        Each shared source read, mapped to the set of output chunk indices that need it.
    n_reads : int
        The total number of source reads.
    """
    dsk = dict(arr.__dask_graph__())
    deps = {k: get_dependencies(dsk, k) for k in dsk}
    reads_of: dict = {}  # key -> frozenset of the source reads it depends on

    def collect(key):
        stack, order = [key], []
        while stack:  # iterative walk, so deep graphs don't hit python's recursion limit
            k = stack.pop()
            if k not in reads_of:
                order.append(k)
                stack.extend(d for d in deps[k] if d not in reads_of)
        for k in reversed(order):  # dependencies before the tasks that use them
            if k in reads_of:
                continue
            if not deps[k]:
                reads_of[k] = frozenset()  # a leaf: data, not a read
            elif all(not deps[d] for d in deps[k]):
                reads_of[k] = frozenset({k})  # a source read
            else:
                reads_of[k] = frozenset().union(*(reads_of[d] for d in deps[k]))
        return reads_of[key]

    users = defaultdict(set)
    for key in dsk:
        if isinstance(key, tuple) and key[0] == arr.name:  # an output chunk of this array
            for read in collect(key):
                users[read].add(key[1:])
    return {read: chunks for read, chunks in users.items() if len(chunks) > 1}, len(users)


def warn_if_time_chunks_misaligned(name: Hashable, arr, dims: tuple[Hashable, ...]) -> None:
    if "time" not in dims:
        return
    t = dims.index("time")
    shared, n_reads = _shared_source_reads(arr)
    shared_in_time = [chunks for chunks in shared.values() if len({c[t] for c in chunks}) > 1]
    if not shared_in_time:
        return  # nothing shared, or only along longitude
    factor = 1 + sum(len(c) - 1 for c in shared_in_time) / n_reads
    warnings.warn(
        f"The time chunks of Field {name!r} don't line up with the source's chunks, so the data may be "
        f"downloaded multiple times (up to {factor:.1f}x). To avoid this, start the time range on a chunk boundary; with copernicusmarine, "
        "leave out `start_datetime` (see the tutorial at https://docs.parcels-code.org/en/latest/user_guide/convert_copernicusmarine.html).",
        FileWarning,
        stacklevel=_STACKLEVEL,
    )
