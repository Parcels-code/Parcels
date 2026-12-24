import itertools
from collections import namedtuple

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose
from re_assert import Matches

from parcels import FieldSet
from parcels._chunk_cached_array import ChunkCachedArray
from parcels._core.index_search import (
    LEFT_OUT_OF_BOUNDS,
    RIGHT_OUT_OF_BOUNDS,
    _search_1d_array,
    _search_1d_columns,
)
from parcels._core.mesh import FlatMesh, SphericalMesh
from parcels._core.utils.time import timedelta_to_float
from parcels._core.xgrid import (
    XGrid,
    _transpose_xfield_data_to_tzyx,
)
from parcels._datasets.structured.generated import simple_UV_dataset, simple_UV_sigma_dataset
from parcels._datasets.structured.generic import X, Y, Z, datasets, datasets_sgrid
from parcels._sgrid.accessor import SGridDatasetInconsistency
from tests import utils

GridTestCase = namedtuple("GridTestCase", ["ds", "attr", "expected"])

test_cases = [
    GridTestCase(datasets["ds_2d_left"], "lon", datasets["ds_2d_left"].XG.values),
    GridTestCase(datasets["ds_2d_left"], "lat", datasets["ds_2d_left"].YG.values),
    GridTestCase(datasets["ds_2d_left"], "z", datasets["ds_2d_left"].ZG.values),
    GridTestCase(
        datasets["ds_2d_left"],
        "time",
        datasets["ds_2d_left"].time.values.astype(np.float64) / 1e9,
    ),
    GridTestCase(datasets["ds_2d_left"], "xdim", X - 1),
    GridTestCase(datasets["ds_2d_left"], "ydim", Y - 1),
    GridTestCase(datasets["ds_2d_left"], "zdim", Z - 1),
]


def assert_equal(actual, expected):
    if expected is None:
        assert actual is None
    elif isinstance(expected, np.ndarray):
        assert actual.shape == expected.shape
        assert_allclose(actual, expected)
    else:
        assert_allclose(actual, expected)


@pytest.mark.parametrize("ds", [datasets["ds_2d_left"]])
def test_grid_init_param_types(ds):
    with pytest.raises(TypeError, match="mesh must be a FlatMesh or SphericalMesh object. Got mesh.*"):
        FieldSet.from_sgrid_conventions(ds, mesh="invalid")


def test_xgrid_repr(fieldset):
    grid_repr = repr(fieldset.U.grid)
    Matches(r"<XGrid>").assert_matches(grid_repr)
    assert "SGRID Metadata:" in grid_repr
    assert "Grid2DMetadata" in grid_repr
    assert "Axis padding:" in grid_repr
    assert "time-varying z        : False" in grid_repr


@pytest.mark.parametrize(
    ("dataset_factory", "expected"),
    [
        (simple_UV_dataset, False),
        (simple_UV_sigma_dataset, True),
    ],
)
def test_xgrid_repr_timevarying_z(dataset_factory, expected):
    ds = dataset_factory(n_times=2, nz=3, ny=4, nx=4)
    grid = FieldSet.from_sgrid_conventions(ds).U.grid

    assert f"time-varying z        : {expected}" in repr(grid)


@pytest.mark.parametrize("ds, attr, expected", test_cases)
def test_xgrid_properties_ground_truth(ds, attr, expected):
    grid = FieldSet.from_sgrid_conventions(ds).data_g.grid
    actual = getattr(grid, attr)
    assert_equal(actual, expected)


def test_xgrid_axes(fieldset):
    assert fieldset.U.grid.axes == ["Z", "Y", "X"]


@pytest.mark.parametrize("time_varying", [False, True])
def test_xgrid_depth_positive_direction(time_varying):
    if time_varying:
        ds = simple_UV_sigma_dataset(n_times=2, nz=3, ny=4, nx=4)
    else:
        ds = simple_UV_dataset(n_times=2, nz=3, ny=4, nx=4)
    grid = FieldSet.from_sgrid_conventions(ds).U.grid

    assert grid.depth_positive_direction == "down"
    grid.z.attrs["positive"] = "up"
    assert grid.depth_positive_direction == "up"


def test_xgrid_depth_positive_direction_without_vertical_axis():
    ds = simple_UV_dataset(n_times=2, nz=3, ny=4, nx=4).isel(ZG=0, drop=True)
    grid = FieldSet.from_sgrid_conventions(ds).U.grid

    assert "Z" not in grid.axes
    assert grid.depth_positive_direction == "up"


def test_model_has_invalid_vertical_coordinate():
    ds = simple_UV_sigma_dataset(n_times=2, nz=3, ny=3, nx=3)
    ds = ds.rename({"ZG": "invalid"})
    ds["grid"].attrs["vertical_dimensions"] = "ZC:invalid (padding:both)"

    with pytest.raises(
        ValueError, match="No vertical coordinate found in the dataset. Expected 'vertical_dimensions_dim1' or 'ZG'."
    ):
        FieldSet.from_sgrid_conventions(ds)


@pytest.mark.parametrize(
    "ds",
    [datasets["ds_2d_left"], datasets["2d_left_rotated"]],
    ids=["rectilinear", "curvilinear"],
)
def test_xgrid_uses_sgrid_node_coordinate_names(ds):
    reference_grid = FieldSet.from_sgrid_conventions(ds).data_g.grid
    ds = ds.sgrid.rename({"lon": "dim1", "lat": "dim2"})
    grid = FieldSet.from_sgrid_conventions(ds).data_g.grid

    np.testing.assert_array_equal(grid.lon, ds["dim1"].values)
    np.testing.assert_array_equal(grid.lat, ds["dim2"].values)

    if grid.lon.ndim == 1:
        y = np.array([(grid.lat[1] + grid.lat[2]) / 2])
        x = np.array([(grid.lon[1] + grid.lon[2]) / 2])
    else:
        y = np.array([grid.lat[1, 1]])
        x = np.array([grid.lon[1, 1]])
    result = grid.search(np.array([0.0]), y, x)
    reference_result = reference_grid.search(np.array([0.0]), y, x)
    for axis in ("X", "Y"):
        np.testing.assert_array_equal(result[axis]["index"], reference_result[axis]["index"])
        np.testing.assert_allclose(result[axis]["bcoord"], reference_result[axis]["bcoord"])


@pytest.mark.parametrize("ds", [datasets["ds_2d_left"]])
@pytest.mark.parametrize("mesh", [FlatMesh, SphericalMesh])
def test_xgrid_mesh_inferred_from_units(ds, mesh):
    ds = ds.copy(deep=True)
    if mesh is SphericalMesh:
        ds["lon"].attrs["units"] = "degrees_east"
        ds["lat"].attrs["units"] = "degrees_north"
    grid = FieldSet.from_sgrid_conventions(ds).data_g.grid
    assert isinstance(grid.mesh, mesh)


@pytest.mark.parametrize("ds", [datasets["ds_2d_left"]])
def test_transpose_xfield_data_to_tzyx(ds):
    da = ds["data_g"]
    grid = FieldSet.from_sgrid_conventions(ds).data_g.grid

    all_combinations = (itertools.combinations(da.dims, n) for n in range(len(da.dims)))
    all_combinations = itertools.chain(*all_combinations)
    for subset_dims in all_combinations:
        isel = {dim: 0 for dim in subset_dims}
        da_subset = da.isel(isel, drop=True)
        da_test = _transpose_xfield_data_to_tzyx(da_subset, grid.sgrid_metadata)
        utils.assert_valid_field_data(da_test, grid)


def test_xgrid_time_varying_depth_in_any_dim_order():
    ny, nx = 5, 6
    rng = np.random.default_rng(0)
    ds = simple_UV_sigma_dataset(
        n_times=3, nz=4, ny=ny, nx=nx, bottom_depth=rng.uniform(10.0, 50.0, (ny, nx)), eta=rng.random((3, ny, nx))
    )
    canonical_depth = ds["ZG"]
    ds = ds.assign_coords(ZG=canonical_depth.transpose("XC", "ZG", "time", "YC"))

    grid = FieldSet.from_sgrid_conventions(ds).U.grid

    assert grid.z.dims == canonical_depth.dims
    np.testing.assert_array_equal(grid.z.values, canonical_depth.values)


def test_xgrid_dask_time_varying_depth_is_chunk_cached():
    ds = simple_UV_sigma_dataset(n_times=3, nz=4, ny=5, nx=6).chunk({"time": 1})

    grid = FieldSet.from_sgrid_conventions(ds).U.grid

    assert isinstance(grid.z.variable._data, ChunkCachedArray)


def test_xgrid_get_axis_dim(fieldset):
    grid = fieldset.U.grid
    assert grid.get_axis_dim("Z") == Z - 1
    assert grid.get_axis_dim("Y") == Y - 1
    assert grid.get_axis_dim("X") == X - 1


def test_invalid_lon_lat():
    """Stress test the grid initialiser by creating incompatible datasets that test the edge cases"""
    ds = datasets["ds_2d_left"].copy()
    ds["lon"], ds["lat"] = xr.broadcast(ds["YC"], ds["XC"])
    ds["lon"].attrs["units"] = "meters"
    ds["lat"].attrs["units"] = "meters"

    with pytest.raises(
        SGridDatasetInconsistency,
        match=r"Node coordinate .* has dims .*, but node coordinates can only be defined on the node_dimensions=.*",
    ):
        FieldSet.from_sgrid_conventions(ds)

    ds = datasets["ds_2d_left"].copy()
    ds["lon"], _ = xr.broadcast(ds["YG"], ds["XG"])
    ds["lon"].attrs["units"] = "meters"
    with pytest.raises(
        ValueError,
        match=r".*have different dimensionalities\.",
    ):
        FieldSet.from_sgrid_conventions(ds)

    ds = datasets["ds_2d_left"].copy()
    ds["lon"], ds["lat"] = xr.broadcast(ds["YG"], ds["XG"])
    ds["lon"], ds["lat"] = ds["lon"].transpose(), ds["lat"].transpose()
    ds["lon"].attrs["units"] = "meters"
    ds["lat"].attrs["units"] = "meters"

    with pytest.raises(
        ValueError,
        match=r".*must be defined on the X and Y axes and transposed to have dimensions in order of Y, X\.",
    ):
        FieldSet.from_sgrid_conventions(ds)


def test_invalid_depth():
    ds = datasets["ds_2d_left"].copy()
    ds = ds.reindex({"ZG": ds.ZG[::-1]})

    with pytest.raises(ValueError, match="ZG DataArray .* must be strictly increasing*"):
        FieldSet.from_sgrid_conventions(ds)


def test_dim_with_duplicate_axis():
    ds = datasets_sgrid["ds_2d_padded_low"].copy()

    # Add an extra Z axis
    ds = ds[["data_g", "grid"]]
    ds["data_g"] = ds["data_g"].expand_dims({"vertical_dimensions_dim2": 90})

    z = ds["vertical_dimensions_dim2"]
    z.attrs.update({"axis": "Z"})
    ds["vertical_dimensions_dim2"] = z

    with pytest.raises(ValueError, match="Two dimensions .*provide values in the axis direction 'Z'."):
        FieldSet.from_sgrid_conventions(ds)


@pytest.mark.parametrize("ds", [datasets["ds_2d_left"]])
def test_vertical1D_field(ds):
    ds = ds.drop_vars(set(ds.data_vars) - {"grid"})
    ds["ZG"] = (["ZG"], np.linspace(0, 1, ds["ZG"].size), {"axis": "Z", "positive": "down"})
    ds["z1d"] = xr.DataArray(np.linspace(0, 10, ds["ZG"].size), dims=("ZG",))
    ds = ds.reset_coords("z1d")

    fieldset = FieldSet.from_sgrid_conventions(ds)
    field = fieldset.z1d

    np.testing.assert_almost_equal(
        field.eval(
            np.array([np.timedelta64(0, "s")]),
            np.array([0.45]),
            np.array([0]),
            np.array([0]),
        ),
        np.array([4.5]),
    )


def test_time1D_field():
    ds = datasets["ds_2d_left"].sgrid.isel(XC=0, YC=0, ZC=0)[["data_g", "grid"]]
    ds["data_g"] = (["time"], np.arange(0, ds["time"].size))
    ds["time"] = xr.date_range("2000-01-01", "2000-01-13")

    field = FieldSet.from_sgrid_conventions(ds).data_g
    time = timedelta_to_float(np.datetime64("2000-01-10T12:00:00") - field.time_interval.left)
    assert (
        field.eval(
            np.array([time]),
            np.array([-20]),
            np.array([5]),
            np.array([6]),
        )
        == 9.5
    )


@pytest.mark.parametrize(
    "ds",
    [
        pytest.param(datasets["ds_2d_left"], id="1D lon/lat"),
        pytest.param(datasets["2d_left_rotated"], id="2D lon/lat"),
    ],
)  # for key, ds in datasets.items()])
def test_xgrid_search_cpoints(ds):
    fieldset = FieldSet.from_sgrid_conventions(ds)
    grid = fieldset.U_A_grid.grid
    lat_array, lon_array = get_2d_fpoint_mesh(grid)
    lat_array, lon_array = corner_to_cell_center_points(lat_array, lon_array)

    for xi in range(grid.xdim - 1):
        for yi in range(grid.ydim - 1):
            axis_indices = {"Z": 0, "Y": yi, "X": xi}

            lat, lon = lat_array[yi, xi], lon_array[yi, xi]
            axis_indices_bcoords = grid.search(
                np.array([0.0]),
                np.atleast_1d(lat),
                np.atleast_1d(lon),
                ei=None,
            )
            axis_indices_test = {k: v["index"] for k, v in axis_indices_bcoords.items() if k in axis_indices}
            assert axis_indices == axis_indices_test

            # assert np.isclose(bcoords[0], 0.5) #? Should this not be the case with the cell center points?
            # assert np.isclose(bcoords[1], 0.5)


def get_2d_fpoint_mesh(grid: XGrid):
    lat, lon = grid.lat, grid.lon
    if lon.ndim == 1:
        lat, lon = np.meshgrid(lat, lon, indexing="ij")
    return lat, lon


def corner_to_cell_center_points(lat, lon):
    """Convert F points to C points."""
    lon_c = (lon[:-1, :-1] + lon[:-1, 1:]) / 2
    lat_c = (lat[:-1, :-1] + lat[1:, :-1]) / 2
    return lat_c, lon_c


def _search_shared_column(array, x):
    """Run ``_search_1d_columns`` with every query point searching the same column ``array``."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    return _search_1d_columns(np.broadcast_to(array, (x.size, array.size)), x)


SEARCH_1D_FUNCTIONS = [
    pytest.param(_search_1d_array, id="search_1d_array"),
    pytest.param(_search_shared_column, id="search_1d_columns"),
]


@pytest.mark.parametrize("search_1d", SEARCH_1D_FUNCTIONS)
@pytest.mark.parametrize(
    "array, x, expected_xi, expected_xsi",
    [
        (np.array([1, 2, 3, 4, 5]), np.array([1.1, 2.1]), np.array([0, 1]), np.array([0.1, 0.1])),
        (np.array([1, 2, 3, 4, 5]), np.array([2.1]), np.array([1]), np.array([0.1])),
        (np.array([1, 2, 3, 4, 5]), np.array([3.1]), np.array([2]), np.array([0.1])),
        (np.array([1, 2, 3, 4, 5]), np.array([4.5]), np.array([3]), np.array([0.5])),
    ],
)
def test_search_1d_array(search_1d, array, x, expected_xi, expected_xsi):
    position = search_1d(array, np.atleast_1d(x))
    np.testing.assert_array_equal(position["index"], expected_xi)
    np.testing.assert_allclose(position["bcoord"], expected_xsi)


@pytest.mark.parametrize("search_1d", SEARCH_1D_FUNCTIONS)
@pytest.mark.parametrize(
    "array, x, expected_xi",
    [
        (np.array([1, 2, 3, 4, 5]), np.array([-0.1]), LEFT_OUT_OF_BOUNDS),
        (np.array([1, 2, 3, 4, 5]), np.array([6.5]), RIGHT_OUT_OF_BOUNDS),
    ],
)
def test_search_1d_array_out_of_bounds(search_1d, array, x, expected_xi):
    position = search_1d(array, np.atleast_1d(x))
    assert position["index"] == expected_xi


@pytest.mark.parametrize("search_1d", SEARCH_1D_FUNCTIONS)
@pytest.mark.parametrize(
    "array, x, expected_xi",
    [
        (np.array([1, 2, 3, 4, 5]), np.array([-0.1, 2.5]), (LEFT_OUT_OF_BOUNDS, 1)),
        (np.array([1, 2, 3, 4, 5]), np.array([6.5, 1]), (RIGHT_OUT_OF_BOUNDS, 0)),
    ],
)
def test_search_1d_array_some_out_of_bounds(search_1d, array, x, expected_xi):
    position = search_1d(array, np.atleast_1d(x))
    np.testing.assert_array_equal(position["index"], expected_xi)


@pytest.mark.parametrize(
    "ds, da_name, expected",
    [
        pytest.param(
            datasets["ds_2d_left"],
            "U_C_grid",
            {
                "XG": (np.int64(0), np.float64(0.0)),
                "YC": (np.int64(-1), np.float64(0.5)),
                "ZG": (np.int64(0), np.float64(0.0)),
            },
            id="MITgcm indexing style U_C_grid",
        ),
        pytest.param(
            datasets["ds_2d_left"],
            "V_C_grid",
            {
                "XC": (np.int64(-1), np.float64(0.5)),
                "YG": (np.int64(0), np.float64(0.0)),
                "ZG": (np.int64(0), np.float64(0.0)),
            },
            id="MITgcm indexing style V_C_grid",
        ),
        pytest.param(
            datasets["ds_2d_right"],
            "U_C_grid",
            {
                "XG": (np.int64(0), np.float64(0.0)),
                "YC": (np.int64(0), np.float64(0.5)),
                "ZG": (np.int64(0), np.float64(0.0)),
            },
            id="NEMO indexing style U_C_grid",
        ),
        pytest.param(
            datasets["ds_2d_right"],
            "V_C_grid",
            {
                "XC": (np.int64(0), np.float64(0.5)),
                "YG": (np.int64(0), np.float64(0.0)),
                "ZG": (np.int64(0), np.float64(0.0)),
            },
            id="NEMO indexing style V_C_grid",
        ),
    ],
)
def test_xgrid_localise_zero_position(ds, da_name, expected):
    """Test localise function using left and right datasets."""
    fieldset = FieldSet.from_sgrid_conventions(ds)
    grid = fieldset.models[0].grid

    da = ds[da_name]
    position = grid.search(np.array([0.0]), np.array([0.0]), np.array([0.0]))

    local_position = grid.localise(position, da.dims)
    assert local_position.keys() == expected.keys()
    for dim, (index, bcoord) in expected.items():
        np.testing.assert_array_equal(local_position[dim]["index"], [index])
        np.testing.assert_allclose(local_position[dim]["bcoord"], [bcoord])
