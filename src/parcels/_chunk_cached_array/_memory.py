"""Free memory back to the OS (only required on linux due to quirks with glibc)"""

from __future__ import annotations

import ctypes
import ctypes.util

def _load_malloc_trim():
    try:
        path = ctypes.util.find_library("c")
        return None if path is None else ctypes.CDLL(path).malloc_trim
    except (OSError, AttributeError): # No C library found
        return None
    
_MALLOC_TRIM = _load_malloc_trim()


def release_freed_memory() -> None:
    """Ask glibc to return memory that was freed, but kept in pools.
    
    Threads that download and free large arrays make glibc keep growing it's per-thread memory pools,
    which the OS counts as "in-use".
    """
    if _MALLOC_TRIM is not None:
        _MALLOC_TRIM(0)