import array_api_compat.numpy
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st
from xarray.core.indexing import NumpyIndexingAdapter, VectorizedIndexer

import parcels._strategies.chunk_cached_array as ccast
from parcels._chunk_cached_array import ChunkCachedArray, wrap_dataset
from parcels._core.utils.array_backend import to_numpy

from .mock_cupy_arrays import MockCuPyArray, accept_mock_cupy_arrays, mock_cupy_namespace


def _expected_vindex(cca: ChunkCachedArray, indexer: VectorizedIndexer) -> np.ndarray:
    """Reference result for vectorized indexing, using xarray's numpy backend."""
    return NumpyIndexingAdapter(cca.array.compute()).vindex[indexer]


@st.composite
def cca_and_vectorized_indexer(draw, **kwargs) -> tuple[ChunkCachedArray, VectorizedIndexer]:
    cca = draw(ccast.chunk_cached_array())
    indexer = draw(ccast.vectorized_indexer(cca.shape, **kwargs))
    return cca, indexer


@pytest.fixture(autouse=True)
def _array_namespace_accepts_mock_cupy_arrays(monkeypatch):
    accept_mock_cupy_arrays(monkeypatch)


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


@given(st.data())
@no_deadline
def test_vindex_returns_arrays_of_array_module(data):
    arr = data.draw(ccast.numpy_array())
    cca = data.draw(ccast.chunk_cached_array(arr, array_module=mock_cupy_namespace))
    indexer = data.draw(ccast.vectorized_indexer(arr.shape))
    result = cca.vindex[indexer]
    assert isinstance(result, MockCuPyArray)
    assert result.dtype == arr.dtype
    np.testing.assert_array_equal(result.array, NumpyIndexingAdapter(arr).vindex[indexer])


@pytest.mark.parametrize(
    "array_module, array_type",
    [(array_api_compat.numpy, np.ndarray), (mock_cupy_namespace, MockCuPyArray)],
    ids=["numpy", "mock_cupy"],
)
def test_vindex_with_index_arrays_of_array_module(array_module, array_type):
    arr = np.arange(60, dtype=np.float32).reshape(6, 10)
    rows, cols = np.array([0, 5, -1, 2]), np.array([1, 7, -10, 4])
    cca = ChunkCachedArray(da.from_array(arr, chunks=(2, 5)), 10**6, array_module)
    indexer = VectorizedIndexer((array_module.asarray(rows), array_module.asarray(cols)))
    result = cca.vindex[indexer]
    assert isinstance(result, array_type)
    np.testing.assert_array_equal(to_numpy(result), arr[rows, cols])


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


# --- Wrapping datasets with an array module ---


def _dataset_with_numpy_data() -> xr.Dataset:
    """A field ``U``, and a 0-d ``grid`` variable like the one that holds SGRID metadata."""
    return xr.Dataset({"U": (("y", "x"), np.arange(60, dtype=np.float32).reshape(6, 10)), "grid": 0})


def test_wrap_dataset_raises_for_data_in_another_library():
    ds = _dataset_with_numpy_data()
    with pytest.raises(TypeError, match="Variable U is held in a ndarray"):
        wrap_dataset(ds, 10**6, mock_cupy_namespace)

    wrapped = wrap_dataset(ds, 10**6, array_api_compat.numpy)
    assert wrapped["U"].variable._data is ds["U"].variable._data


def test_wrap_dataset_switches_array_module():
    ds = _dataset_with_numpy_data()
    points = {"y": xr.Variable("points", [0, 5, 2]), "x": xr.Variable("points", [1, 7, 4])}
    wrapped = wrap_dataset(ds.chunk(y=2, x=5), 10**6, array_api_compat.numpy)
    rewrapped = wrap_dataset(wrapped, 10**6, mock_cupy_namespace)
    result = rewrapped["U"].variable.isel(points).data
    assert isinstance(result, MockCuPyArray)
    np.testing.assert_array_equal(to_numpy(result), ds["U"].variable.isel(points).data)


def test_wrap_dataset_twice_keeps_the_cache():
    wrapped = wrap_dataset(_dataset_with_numpy_data().chunk(y=2, x=5), 10**6, mock_cupy_namespace)
    rewrapped = wrap_dataset(wrapped, 10**6, mock_cupy_namespace)
    assert isinstance(wrapped["U"].variable._data, ChunkCachedArray)
    assert rewrapped["U"].variable._data is wrapped["U"].variable._data


def test_wrap_dataset_leaves_source_dataset_unchanged():
    ds = _dataset_with_numpy_data().chunk(y=2, x=5)
    dask_array = ds["U"].variable._data
    wrap_dataset(ds, 10**6, mock_cupy_namespace)
    assert ds["U"].variable._data is dask_array
    assert isinstance(ds["U"].values, np.ndarray)
