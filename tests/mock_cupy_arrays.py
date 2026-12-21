"""A mock array library that behaves similarly to CuPy. ``MockCuPyArray`` wraps a NumPy array and implements NumPy's dispatch protocols (``__array_function__`` and ``__array_ufunc__``), computing with NumPy underneath. Like a CuPy array it refuses to be converted to NumPy implicitly and refuses to be combined with NumPy arrays, so Parcels fails on it wherever it would convert particle or field data to NumPy, or mix in a NumPy array that it should have created in the library of the particle data. Indexing it with NumPy index arrays and combining it with NumPy scalars are allowed, as CuPy allows them. Like CuPy's arithmetic ufuncs, its arithmetic ufuncs also refuse 0-d NumPy arrays; its comparisons and other functions accept them.

``accept_mock_cupy_arrays`` patches ``array_namespace`` to allow ``mock_cupy_namespace`` for MockCuPyArrays.
"""

from __future__ import annotations

import types
from typing import Any

import array_api_compat.numpy
import numpy as np
import pytest
from numpy.lib.mixins import NDArrayOperatorsMixin

import parcels._core.utils.array_backend as array_backend


def _unwrap(value: Any) -> Any:
    """Recursively unwraps MockCuPyArray in any data structure into their underlying NumPy arrays"""
    if isinstance(value, MockCuPyArray):
        return value.array
    if isinstance(value, list):
        return [_unwrap(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_unwrap(item) for item in value)
    if isinstance(value, dict):
        return {key: _unwrap(item) for key, item in value.items()}
    return value


def _numpy_array_with_elements_in(value: Any, min_ndim: int = 1) -> np.ndarray | None:
    """Recursively searches any data structure for a NumPy array of at least ``min_ndim`` dimensions, and returns the first one found (or None)"""
    if isinstance(value, np.ndarray) and value.ndim >= min_ndim:
        return value
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, dict):
        items = list(value.values())
    else:
        return None
    for item in items:
        found = _numpy_array_with_elements_in(item, min_ndim)
        if found is not None:
            return found
    return None


def _refuse_numpy_operands(name: str, operands: Any, min_ndim: int = 1) -> None:
    found = _numpy_array_with_elements_in(operands, min_ndim)
    if found is not None:
        raise TypeError(f"{name}: a MockCuPyArray cannot be combined with a NumPy array (shape {found.shape}).")


def _wrap(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return MockCuPyArray(value)
    if isinstance(value, tuple):
        return tuple(_wrap(item) for item in value)
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


_COMPARISON_UFUNCS = {np.equal, np.not_equal, np.less, np.less_equal, np.greater, np.greater_equal}


class MockCuPyArray(NDArrayOperatorsMixin):
    def __init__(self, array: Any) -> None:
        self.array = np.asarray(array)

    # --- dispatch ---

    def __array_function__(self, func, types, args, kwargs):
        # NumPy arrays are refused only as array operands (``types`` lists the types of those), not as other arguments
        # such as axes
        if np.ndarray in types:
            _refuse_numpy_operands(func.__name__, (args, kwargs))
        return _wrap(func(*_unwrap(args), **_unwrap(kwargs)))

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # CuPy's arithmetic ufuncs also refuse 0-d NumPy arrays, but its comparisons accept them (NumPy scalars such as
        # np.float64 are fine everywhere)
        _refuse_numpy_operands(ufunc.__name__, inputs, min_ndim=1 if ufunc in _COMPARISON_UFUNCS else 0)
        out = kwargs.get("out")
        result = getattr(ufunc, method)(*_unwrap(inputs), **_unwrap(kwargs))
        if out is not None:
            return out[0] if len(out) == 1 else out
        return _wrap(result)

    def __array__(self, dtype=None, copy=None):
        raise TypeError("A MockCuPyArray cannot be converted to a NumPy array implicitly; use np.from_dlpack.")

    def __dlpack__(self, **kwargs):
        return self.array.__dlpack__(**kwargs)

    def __dlpack_device__(self):
        return self.array.__dlpack_device__()

    # --- array attributes and methods ---

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape

    @property
    def dtype(self) -> np.dtype:
        return self.array.dtype

    @property
    def ndim(self) -> int:
        return self.array.ndim

    @property
    def size(self) -> int:
        return self.array.size

    # xarray recognises duck arrays through a runtime protocol, which looks attributes up statically, so these cannot
    # come from __getattr__
    @property
    def real(self) -> MockCuPyArray:
        return MockCuPyArray(self.array.real)

    @property
    def imag(self) -> MockCuPyArray:
        return MockCuPyArray(self.array.imag)

    def __getattr__(self, name: str) -> Any:
        # The protocols of the wrapped NumPy array (``__array_namespace__``, ...) are not this array's protocols
        if name.startswith("__"):
            raise AttributeError(name)
        attribute = getattr(self.array, name)
        if callable(attribute):
            return lambda *args, **kwargs: _wrap(attribute(*_unwrap(args), **_unwrap(kwargs)))
        return _wrap(attribute)

    def __getitem__(self, key):
        return _wrap(self.array[_unwrap(key)])

    def __setitem__(self, key, value) -> None:
        self.array[_unwrap(key)] = _unwrap(value)

    def __len__(self) -> int:
        return len(self.array)

    def __iter__(self):
        return (_wrap(item) for item in self.array)

    def __bool__(self) -> bool:
        return bool(self.array)

    def __int__(self) -> int:
        return int(self.array)

    def __float__(self) -> float:
        return float(self.array)

    def __index__(self) -> int:
        return self.array.__index__()

    def __repr__(self) -> str:
        return f"MockCuPyArray({self.array!r})"


def _mock_cupy_function(name: str, numpy_function: Any) -> Any:
    def mock_cupy_function(*args, **kwargs):
        if name != "asarray":
            _refuse_numpy_operands(name, (args, kwargs))
        return _wrap(numpy_function(*_unwrap(args), **_unwrap(kwargs)))

    return mock_cupy_function


mock_cupy_namespace = types.ModuleType("mock_cupy_namespace")
for _name in dir(array_api_compat.numpy):
    if _name.startswith("__"):
        continue
    _attribute = getattr(array_api_compat.numpy, _name)
    _is_function = callable(_attribute) and not isinstance(_attribute, type)
    setattr(mock_cupy_namespace, _name, _mock_cupy_function(_name, _attribute) if _is_function else _attribute)


def accept_mock_cupy_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``array_namespace`` give ``mock_cupy_namespace`` for MockCuPyArrays, for the test ``monkeypatch`` is of."""
    supported_array_namespace = array_backend._supported_array_namespace

    def supported_array_namespace_or_mock_cupy_namespace(array: Any) -> types.ModuleType:
        if isinstance(array, MockCuPyArray):
            return mock_cupy_namespace
        return supported_array_namespace(array)

    monkeypatch.setattr(array_backend, "_supported_array_namespace", supported_array_namespace_or_mock_cupy_namespace)


def with_field_data_as_mock_cupy_arrays(ds, field_names):
    """``ds`` with the data of the variables ``field_names`` held in MockCuPyArrays."""
    for name in field_names:
        ds[name] = ds[name].copy(data=MockCuPyArray(ds[name].values))
    return ds
