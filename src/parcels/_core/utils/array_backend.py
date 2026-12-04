"""Helpers for code that runs on NumPy arrays and on arrays of other libraries, such as CuPy.

NumPy functions hand themselves over to the library of their array arguments (NEP 18), so most of Parcels runs on
CuPy arrays as written. Code that creates arrays next to particle data asks ``array_namespace`` for the namespace of
that data, the Array API compatible namespace that ``array_api_compat`` provides for its library
(``array_api_compat.numpy`` or ``array_api_compat.cupy``), and creates them with its functions (``xp.zeros``,
``xp.full``, ``xp.asarray``, ...).

Parcels never asks which device an array is on. Its own host-side arrays that meet particle arrays (grid coordinates,
mesh connectivity, the spatial hash table, the time axis) are held in ``ComputeArrays``, which ``FieldSet`` puts in the
library of the field data. The only conversion back to NumPy is ``to_numpy``, for writing output.

Dask arrays implement NumPy's dispatch as well, but Parcels uses dask only to load field data, so they are not
treated as an array library here.
"""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

import array_api_compat
import array_api_compat.numpy
import numpy as np
from dask import is_dask_collection


def is_numpy_array(value: Any) -> bool:
    return isinstance(value, np.ndarray)


def is_array(value: Any) -> bool:
    """Whether ``value`` is a NumPy array or an array of a library that implements NumPy's dispatch (NEP 18)."""
    if isinstance(value, np.ndarray):
        return True
    return hasattr(type(value), "__array_function__") and hasattr(value, "shape") and not is_dask_collection(value)


def array_namespace(*values: Any) -> ModuleType:
    """The Array API compatible namespace of the arrays among ``values``, from ``array_api_compat``.

    That is ``array_api_compat.numpy`` when none of ``values`` is an array of a library other than NumPy, and otherwise
    the namespace of that library, such as ``array_api_compat.cupy``. Values that are not arrays (Python and NumPy
    scalars, ``None``, dask arrays) are ignored, and so are NumPy arrays next to arrays of another library. Arrays of
    two different libraries other than NumPy raise ``TypeError``.
    """
    other_arrays = [value for value in values if is_array(value) and not is_numpy_array(value)]
    if not other_arrays:
        return array_api_compat.numpy
    return array_api_compat.array_namespace(*other_arrays)


def asarray_like(values: Any, like: Any) -> Any:
    """``values`` as an array of the library of the array ``like``; NumPy values stay as they are next to NumPy arrays."""
    return array_namespace(like).asarray(values)


class ComputeArrays:
    """Parcels' own arrays that computations on particle data use, held in the array library of the field data.

    These are host-side arrays such as grid coordinates, mesh connectivity, the spatial hash table and the time axis.
    Each is read in NumPy by name on first use, and kept as an array of the library set with ``hold_in_library_of``
    (NumPy until then). ``FieldSet`` sets that library for the arrays of each of its models from the model's field
    data, so this is the one place where Parcels copies its own arrays into another array library.
    """

    def __init__(self, read_numpy_values: Callable[[str], np.ndarray]) -> None:
        self._read_numpy_values = read_numpy_values
        self._added_numpy_values: dict[str, np.ndarray] = {}
        self._xp: ModuleType = array_api_compat.numpy
        self._arrays: dict[str, Any] = {}

    def add(self, name: str, numpy_values: np.ndarray) -> None:
        """Add an array built in NumPy under ``name``, replacing an earlier array of that name."""
        self._added_numpy_values[name] = numpy_values
        self._arrays.pop(name, None)

    def hold_in_library_of(self, like: Any) -> None:
        """Hold the arrays in the library of the array ``like`` from now on, or in NumPy when ``like`` is ``None``."""
        self._xp = array_namespace(like)
        self._arrays.clear()

    def __getitem__(self, name: str) -> Any:
        if name not in self._arrays:
            if name in self._added_numpy_values:
                numpy_values = self._added_numpy_values[name]
            else:
                numpy_values = self._read_numpy_values(name)
            self._arrays[name] = self._xp.asarray(numpy_values)
        return self._arrays[name]


def to_numpy(array: Any) -> np.ndarray:
    """``array`` as a NumPy array, for writing output. Arrays of other libraries are copied to the host through DLPack."""
    if array_namespace(array) is array_api_compat.numpy:
        return np.asarray(array)
    return np.from_dlpack(array, device="cpu")
