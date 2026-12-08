import array_api_compat.dask.array
import array_api_compat.numpy
import dask.array as da
import numpy as np
import pytest

from parcels._core.utils.array_backend import array_namespace, asarray_like, is_array, to_numpy


@pytest.mark.parametrize(
    "value, expected",
    [(np.zeros(2), True), (da.zeros(2), True), (np.float64(1.0), False), (1.0, False), ([1.0], False)],
)
def test_is_array(value, expected):
    assert is_array(value) is expected


@pytest.mark.parametrize(
    "array, expected_namespace",
    [(np.zeros(2), array_api_compat.numpy), (da.zeros(2), array_api_compat.dask.array)],
    ids=["numpy", "dask"],
)
def test_array_namespace_and_asarray_like_follow_the_library_of_the_arrays(array, expected_namespace):
    assert array_namespace(array, array) is expected_namespace
    assert type(asarray_like([3.0], array)) is type(array)


@pytest.mark.parametrize("array", [np.asarray([1.0, 2.0]), da.asarray([1.0, 2.0])], ids=["numpy", "dask"])
def test_to_numpy(array):
    values = to_numpy(array)
    assert type(values) is np.ndarray
    np.testing.assert_array_equal(values, [1.0, 2.0])


def test_array_namespace_refuses_arrays_of_more_than_one_library():
    with pytest.raises(TypeError, match="more than one library"):
        array_namespace(np.zeros(2), da.zeros(2))


@pytest.mark.parametrize("value", [1.0, [1.0], None])
def test_array_namespace_refuses_values_that_are_not_numpy_cupy_or_dask_arrays(value):
    with pytest.raises(TypeError, match="takes NumPy, CuPy and dask arrays"):
        array_namespace(np.zeros(2), value)


def test_array_namespace_without_values_raises():
    with pytest.raises(ValueError, match="Could not determine array namespace"):
        array_namespace()
