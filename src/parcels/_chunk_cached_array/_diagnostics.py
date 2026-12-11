"""Setup time checks that warn then chunk caching is likely to be slow"""

from __future__ import annotations

import math
import warnings
from collections import defaultdict

from dask.core import get_dependencies

from parcels._core.warnings import FieldSetWarning, FileWarning

_STACKLEVEL = 5

def required_cache_bytes(arr, time_axis: int | None) -> int:
    """Bytes for two consecutive time chunks across the whole domain (a step interpolates between two times)"""
    if time_axis is None:
        return arr.nbytes
    rest = math.prod(n for d, n in enumerate(arr.shape) if d != time_axis)
    return 2 * max(arr.chunks[time_axis]) * rest * arr.dtype.itemsize

def warn_if_cache_too_small(name: str, arr, max_cache_bytes: int, time_axis: int | None) -> None:
    needed = required_cache_bytes(arr, time_axis)
    if needed <= max_cache_bytes:
        return
    suggested = math.ceil(needed / 100_000_000) * 100_000_000
    warnings.warn(
        f"Variable {name!r}: a simulation step may need up to {needed / 1e6:.0f} MB of its chunks (two time "
        f"chunks across the whole domain), but its chunk cache holds {max_cache_bytes / 1e6:.0f} MB. Chunks may "
        "then be downloaded again and again, which makes the simulation very slow. Raise the cache with "
        f"`fieldset.to_chunk_cached_arrays(max_cache_bytes={suggested})`, or use smaller time chunks "
        "(e.g. `copernicusmarine.open_dataset(..., chunk_size_limit=5)`).",
        FieldSetWarning,
        stacklevel=_STACKLEVEL,
    )