"""Helpers to support code written to run on both NumPy and CuPy arrays.

In order to get support from multiple libraries, we use NumPy dispatch, this way ``np.`` can be used throughout the
Parcels' core. However, for code that creates arrays this doesn't work since ``np.zeros``, ``np.full``, ``np.asarray``,
etc. all return Numpy arrays. We solve this problem by providing an ``array_namespace`` function, which allows array
creation functions and methods to query which array namespace nearby data is in. This will then return either ``array_api_compat.numpy``
or ``array_api_compat.cupy`` modules, whose functions can then be used to create arrays.

This framework means that Parcels does not manage whether data is on the host vs device. However, when creating
internal arrays, we must ensure that they are within the same library as particle data (since grid coordinates,
mesh connectivity, the spatial hash table, etc. should all match the libarry of the particles and fields).
"""

from __future__ import annotations

from types import ModuleType
from typing import Any

from xarray.core.indexing import ExplicitlyIndexed

import array_api_compat
import array_api_compat.numpy
import numpy as np


def is_array(value: Any) -> bool:
    """Determine whether ``value`` implements numpy dispatch, or is itself a NumPy array."""
    if isinstance(value, np.ndarray):
        return True
    return hasattr(type(value), "__array_function__") and hasattr(value, "shape")


def array_namespace(*values: Any) -> ModuleType:
    """Determines the Array API compatible namespace of the arrays among ``values``, from ``array_api_compat``.

    - ``array_api_compat.numpy`` for NumPy arrays
    - ``array_api_compat.cupy`` for CuPy arrays
    - ``array_api_compat.dask.array`` for dask arrays.

    Raises
    ------
    TypeError
        If an array is of a library other than NumPy, CuPy or Dask; or if the arrays are of more than one library.
    """
    namespace: ModuleType | None = None
    for value in values:
        value_namespace = _supported_array_namespace(value)
        if namespace is None:
            namespace = value_namespace
        elif value_namespace is not namespace:
            raise TypeError(
                f"array_namespace got arrays of more than one library: {namespace.__name__} and "
                f"{value_namespace.__name__}."
            )
    if namespace is None:
        raise ValueError(
            f"Could not determine array namespace from {values}. Please ensure {values} includes at least"
            f"one Parcels compatible array."
        )
    return namespace


def _supported_array_namespace(array: Any) -> ModuleType:
    """The namespace of ``array``, from ``array_api_compat``.

    Arrays of libraries other than NumPy, CuPy and dask raise ``TypeError``.
    """

    if isinstance(array, ExplicitlyIndexed):
        # Field data read lazily from files is held in xarray's lazily indexed arrays (or Parcels'
        # ChunkCachedArray), which read it into NumPy
        return array_api_compat.numpy

    is_supported_array = (
        array_api_compat.is_numpy_array(array)
        or array_api_compat.is_cupy_array(array)
        or array_api_compat.is_dask_array(array)
    )
    if not is_supported_array:
        array_type = type(array)
        raise TypeError(
            f"array_namespace takes NumPy, CuPy and Dask arrays, but got an array of type "
            f"{array_type.__module__}.{array_type.__qualname__}. Hold the field data of the dataset in NumPy or CuPy "
            "arrays."
        )
    return array_api_compat.array_namespace(array)


def asarray_like(values: Any, like: Any) -> Any:
    """``values`` as an array of the library of the array ``like``"""
    return array_namespace(like).asarray(values)


def to_numpy(array: Any) -> np.ndarray:
    """``array`` as a NumPy array, for writing output.

    Dask arrays are computed first. Arrays of libraries other than NumPy are then copied to the host through DLPack.
    """
    if array_api_compat.is_dask_array(array):
        array = array.compute()
    if array_namespace(array) is array_api_compat.numpy:
        return np.asarray(array)
    elif array_namespace(array) is array_api_compat.cupy:
        return np.from_dlpack(array, device="cpu")
    else:
        raise TypeError(
                f"array must be either a NumPy, CuPy, or Dask array, got {type(array)}"
                )
