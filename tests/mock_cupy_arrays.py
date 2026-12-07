"""CuPy, or a mock of it without a GPU, for testing that Parcels computes in the array library of the field data.

``MockCuPyArray`` wraps a NumPy array and implements NumPy's dispatch protocols (``__array_function__`` and
``__array_ufunc__``), computing with NumPy underneath. Like a CuPy array it refuses to be converted to NumPy implicitly
and refuses to be combined with NumPy arrays, so Parcels fails on it wherever it would convert particle or field data
to NumPy, or mix in a NumPy array that it should have created in the library of the particle data. Indexing it with
NumPy index arrays and combining it with NumPy scalars and 0-d arrays are allowed, as CuPy allows them.

``accept_mock_cupy_arrays`` patches ``array_namespace`` to give ``mock_cupy_namespace`` for MockCuPyArrays. That is
``array_api_compat.numpy`` with MockCuPyArrays in and out, which, like CuPy's namespace, refuses NumPy array arguments
everywhere but in ``asarray``, the function that copies host values into the library.

On a machine with a GPU, the tests use the real CuPy instead: ``as_cupy_array`` creates CuPy arrays, and
``accept_mock_cupy_arrays`` leaves ``array_namespace`` as it is.
"""

from __future__ import annotations

import types
from functools import cache
from typing import Any

import array_api_compat.numpy
import numpy as np
import pytest
from numpy.lib.mixins import NDArrayOperatorsMixin

import parcels._core.utils.array_backend as array_backend


def _unwrap(value: Any) -> Any:
    if isinstance(value, MockCuPyArray):
        return value.array
    if isinstance(value, list):
        return [_unwrap(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_unwrap(item) for item in value)
    if isinstance(value, dict):
        return {key: _unwrap(item) for key, item in value.items()}
    return value


def _numpy_array_with_elements_in(value: Any) -> np.ndarray | None:
    if isinstance(value, np.ndarray) and value.ndim > 0:
        return value
    if isinstance(value, (list, tuple)):
        items = value
    elif isinstance(value, dict):
        items = list(value.values())
    else:
        return None
    for item in items:
        found = _numpy_array_with_elements_in(item)
        if found is not None:
            return found
    return None


def _refuse_numpy_operands(name: str, operands: Any) -> None:
    found = _numpy_array_with_elements_in(operands)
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
        _refuse_numpy_operands(ufunc.__name__, inputs)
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


@cache
def cupy_on_a_gpu() -> types.ModuleType | None:
    """The ``cupy`` module when CuPy is installed and can create arrays on a GPU of this machine, otherwise ``None``."""
    try:
        import cupy
    except ImportError:
        return None
    try:
        has_gpu = cupy.cuda.runtime.getDeviceCount() > 0
    except cupy.cuda.runtime.CUDARuntimeError:
        has_gpu = False
    return cupy if has_gpu else None


def cupy_array_type() -> type:
    """``cupy.ndarray`` on a machine with a GPU, ``MockCuPyArray`` otherwise."""
    cupy = cupy_on_a_gpu()
    return MockCuPyArray if cupy is None else cupy.ndarray


def as_cupy_array(values: Any) -> Any:
    """``values`` as a CuPy array on a machine with a GPU, as a MockCuPyArray otherwise."""
    cupy = cupy_on_a_gpu()
    return MockCuPyArray(values) if cupy is None else cupy.asarray(values)


def accept_mock_cupy_arrays(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make ``array_namespace`` give ``mock_cupy_namespace`` for MockCuPyArrays, for the test ``monkeypatch`` is of.

    On a machine with a GPU the tests use the real CuPy, and ``array_namespace`` is left as it is.
    """
    if cupy_on_a_gpu() is not None:
        return
    supported_array_namespace = array_backend._supported_array_namespace

    def supported_array_namespace_or_mock_cupy_namespace(array: Any) -> types.ModuleType:
        if isinstance(array, MockCuPyArray):
            return mock_cupy_namespace
        return supported_array_namespace(array)

    monkeypatch.setattr(array_backend, "_supported_array_namespace", supported_array_namespace_or_mock_cupy_namespace)


def with_field_data_as_cupy_arrays(ds, field_names):
    """``ds`` with the data of the variables ``field_names`` held in CuPy arrays, or MockCuPyArrays without a GPU."""
    for name in field_names:
        ds[name] = ds[name].copy(data=as_cupy_array(ds[name].values))
    return ds
