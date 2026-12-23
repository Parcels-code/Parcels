import numpy as np
import pytest
import xarray as xr

import parcels._sgrid as sgrid
import parcels.convert
import parcels.tutorial
from parcels import (
    FieldSet,
    Particle,
    ParticleFile,
    ParticleSet,
    StatusCode,
    Variable,
    VectorField,
    XGrid,
    particlefile_to_v3_zarr,
)
from parcels._core.index_search import _search_time_index
from parcels._core.mesh import FlatMesh, SphericalMesh
from parcels._datasets.structured.circulation_models import datasets as datasets_circulation_models
from parcels._datasets.structured.generated import simple_UV_dataset
from parcels._sgrid.core import Padding
from parcels.convert import mom5_to_sgrid
from parcels.interpolators import (
    CGrid_Tracer,
    CGrid_Velocity,
    VectorInterpolator,
    XFreeslip,
    XLinear,
    XLinearInvdistLandTracer,
    XNearest,
    XPartialslip,
)
from parcels.interpolators._xinterpolators import _get_corner_data_Agrid, _get_offsets_dictionary
from parcels.kernels import AdvectionRK4_3D
from tests.utils import TEST_DATA


@pytest.fixture
def field():
    """Reference data used for testing interpolation."""
    z0 = np.array(  # each x is +1 from the previous, each y is +2 from the previous
        [
            [0.0, 1.0, 2.0, 3.0],
            [2.0, 3.0, 4.0, 5.0],
            [4.0, 5.0, 6.0, 7.0],
            [6.0, 7.0, 8.0, 9.0],
        ]
    )
    spatial_data = np.array([z0, z0 + 3, z0 + 6, z0 + 9])  # each z is +3 from the previous
    temporal_data = np.array([spatial_data, spatial_data + 10, spatial_data + 20])  # each t is +10 from the previous

    ds = xr.Dataset(
        {"P": (["time", "ZG", "lat", "lon"], temporal_data)},
        coords={
            "time": (["time"], [np.timedelta64(t, "s") for t in [0, 2, 4]], {"axis": "T"}),
            "ZG": (["ZG"], [0, 1, 2, 3], {"axis": "Z", "units": "m", "positive": "down"}),
            "lat": (["lat"], [0, 1, 2, 3], {"axis": "Y", "units": "m"}),
            "lon": (["lon"], [0, 1, 2, 3], {"axis": "X", "units": "m"}),
            "x": (["x"], [0.5, 1.5, 2.5, 3.5], {"axis": "X", "units": "m"}),
            "y": (["y"], [0.5, 1.5, 2.5, 3.5], {"axis": "Y", "units": "m"}),
        },
    ).pipe(
        sgrid._attach_sgrid_metadata,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("lon", "lat"),
            face_dimensions=(
                sgrid.FaceNodePadding("x", "lon", sgrid.Padding.LOW),
                sgrid.FaceNodePadding("y", "lat", sgrid.Padding.LOW),
            ),
            node_coordinates=("lon", "lat"),
            vertical_dimensions=(sgrid.FaceNodePadding("ZC", "ZG", sgrid.Padding.HIGH),),
        ),
    )
    field = FieldSet.from_sgrid_conventions(ds).P
    assert isinstance(field.interp_method, XLinear)

    return field


def test_cgrid_velocity_with_unequal_staggered_dimensions():
    x, y = np.meshgrid(np.arange(5.0), np.arange(4.0))
    coords = xr.Dataset(
        {
            "x_rho": (("eta_rho", "xi_rho"), x, {"units": "m"}),
            "y_rho": (("eta_rho", "xi_rho"), y, {"units": "m"}),
            "s_w": 0.0,
            "time": (("time",), [np.timedelta64(0, "s")], {"axis": "T"}),
        }
    )
    fields = {
        "U": xr.DataArray(np.full((1, 4, 4), 2.0), dims=("time", "eta_rho", "xi_u")),
        "V": xr.DataArray(np.broadcast_to(np.arange(5.0) + 3.0, (1, 3, 5)), dims=("time", "eta_v", "xi_rho")),
    }
    ds = parcels.convert.croco_to_sgrid(fields=fields, coords=coords.set_coords(["x_rho", "y_rho", "s_w"]))
    fieldset = FieldSet.from_sgrid_conventions(ds)

    u, v = fieldset.UV[[0, 0], [0, 0], [0.5, 2.5], [3.5, 0.5]]
    np.testing.assert_allclose(u, [2.0, 2.0])
    np.testing.assert_allclose(v, [6.0, 3.0])


@pytest.mark.parametrize(
    "interpolator, t, z, y, x, expected",
    [
        pytest.param(
            XLinear(),
            [0, 1],
            [0, 0],
            [0.49, 0.49],
            [0.51, 0.51],
            [1.49, 6.49],
            id="Linear-1",
        ),
        pytest.param(XLinear(), 1, 2.5, 0.49, 0.51, 13.99, id="Linear-2"),
        pytest.param(
            XLinear(),
            [0, 1, 1],
            [0, 0, 2.5],
            [0.49, 0.49, 0.49],
            [0.51, 0.51, 0.51],
            [1.49, 6.49, 13.99],
            id="Linear-3",
        ),
        pytest.param(XLinearInvdistLandTracer(), 1, 2.5, 0.49, 0.51, 13.99, id="LinearInvDistLand"),
        pytest.param(
            XNearest(),
            [0, 3],
            [0.2, 0.2],
            [0.2, 0.2],
            [0.51, 0.51],
            [1.0, 16.0],
            id="Nearest",
        ),
    ],
)
def test_raw_2d_interpolation(field, interpolator, t, z, y, x, expected):
    """Test the interpolation functions on the Field."""
    t, z, y, x = (np.atleast_1d(position) for position in (t, z, y, x))
    particle_positions = {"time": t, "z": z, "lat": y, "lon": x}
    grid_positions = field.grid.search(
        np.atleast_1d(z),
        np.atleast_1d(y),
        np.atleast_1d(x),
    )
    grid_positions.update(_search_time_index(field, np.atleast_1d(t)))

    value = interpolator.interp(particle_positions, grid_positions, field)
    np.testing.assert_equal(value, expected)


def test_xlinear_interp_with_optional_corner_data(field, monkeypatch):
    """XLinear should accept precomputed corner data or gather it internally."""
    t = np.atleast_1d(1.0)
    z = np.atleast_1d(2.5)
    y = np.atleast_1d(0.49)
    x = np.atleast_1d(0.51)
    particle_positions = {"time": t, "z": z, "lat": y, "lon": x}
    grid_positions = field.grid.search(z, y, x)
    grid_positions.update(_search_time_index(field, t))

    interpolator = XLinear()
    without_corner_data = interpolator.interp(particle_positions, grid_positions, field)

    axis_dim = field.grid.get_axis_dim_mapping(field.data.dims)
    ti = grid_positions["T"]["index"]
    zi = grid_positions["Z"]["index"]
    yi = grid_positions["Y"]["index"]
    xi = grid_positions["X"]["index"]
    tau = grid_positions["T"]["bcoord"]
    zeta = grid_positions["Z"]["bcoord"]
    lenT = 2 if np.any(tau > 0) else 1
    lenZ = 2 if np.any(zeta > 0) else 1
    corner_data = _get_corner_data_Agrid(field.data, ti, zi, yi, xi, lenT, lenZ, len(x), axis_dim)

    def fail_if_corner_data_is_gathered(*args, **kwargs):
        pytest.fail("_get_corner_data_Agrid should not run when corner_data is supplied")

    monkeypatch.setattr(
        "parcels.interpolators._xinterpolators._get_corner_data_Agrid",
        fail_if_corner_data_is_gathered,
    )
    with_corner_data = interpolator.interp(particle_positions, grid_positions, field, corner_data)

    np.testing.assert_equal(without_corner_data, 13.99)
    np.testing.assert_equal(with_corner_data, without_corner_data)


@pytest.mark.parametrize("mesh", [FlatMesh(), SphericalMesh()])
@pytest.mark.parametrize(
    "func, t, z, y, x, expected",
    [
        (XPartialslip(), 1, 0, 0, 0.0, [[1.0], [1.0]]),
        (XFreeslip(), 1, 0, 0.5, 1.5, [[1.0], [0.5]]),
        (XPartialslip(), 1, 0, 2.5, 1.5, [[0.75], [0.5]]),
        (XFreeslip(), 1, 0, 2.5, 1.5, [[1.0], [0.5]]),
        (XPartialslip(), 1, 0, 1.5, 0.5, [[0.5], [0.75]]),
        (XFreeslip(), 1, 0, 1.5, 0.5, [[0.5], [1.0]]),
        (
            XFreeslip(),
            [1, 0],
            [0, 2],
            [1.5, 1.5],
            [2.5, 0.5],
            [[0.5, 0.5], [1.0, 1.0]],
        ),
    ],
)
def test_spatial_slip_interpolation(field, func, t, z, y, x, expected, mesh):
    field.grid.mesh = mesh
    field.data[:] = 1.0
    field.data[:, :, 1:3, 1:3] = 0.0  # Set zero land value to test spatial slip
    U = field
    V = field
    UV = VectorField("UV", U, V, interp_method=func)

    velocities = UV[t, z, y, x]
    expected = np.array(expected)
    if mesh.is_spherical():
        expected[0] = expected[0] / (mesh.deg2m * np.cos(np.radians(y)))
        expected[1] = expected[1] / mesh.deg2m
    np.testing.assert_array_almost_equal(velocities, expected)


@pytest.mark.parametrize("radius", [3_389_500.0, 71_492_000.0])
def test_freeslip_spherical_custom_radius(field, radius):
    """Freeslip conversion uses the configured spherical radius, not the Earth's radius."""
    mesh = SphericalMesh(radius=radius)
    field.grid.mesh = mesh
    field.data[:] = 1.0
    field.data[:, :, 1:3, 1:3] = 0.0

    UV = VectorField("UV", field, field, interp_method=XFreeslip())
    y = 0.5
    u, v = UV[1, 0, y, 1.5]

    np.testing.assert_allclose(u, 1.0 / (mesh.deg2m * np.cos(np.radians(y))))
    np.testing.assert_allclose(v, 0.5 / mesh.deg2m)


@pytest.mark.parametrize("mesh", [FlatMesh(), SphericalMesh()])
@pytest.mark.parametrize(
    "func, expected",
    [
        (XPartialslip(), [[0.75], [0.75], [0.5]]),
        (XFreeslip(), [[1.0], [1.0], [0.5]]),
    ],
)
def test_spatial_slip_interpolation_z_face(field, func, expected, mesh):
    field.grid.mesh = mesh
    field.data[:] = 1.0
    field.data[:, 1, 1:3, 1:3] = 0.0  # Set zero land value on the lower Z face

    U = field
    V = field
    W = field
    UVW = VectorField("UVW", U, V, W, interp_method=func)

    y = 1.5
    velocities = UVW[1, 0.5, y, 1.5]

    expected = np.array(expected)
    if mesh.is_spherical():
        expected[0] = expected[0] / (mesh.deg2m * np.cos(np.radians(y)))
        expected[1] = expected[1] / mesh.deg2m

    np.testing.assert_array_almost_equal(velocities, expected)


@pytest.mark.parametrize(
    "interpolator, t, z, y, x, expected",
    [
        (XLinearInvdistLandTracer(), 1, 0, 0.5, 0.5, 1.0),
        (XLinearInvdistLandTracer(), 1, 0, 1.5, 1.5, 0.0),
        (
            XLinearInvdistLandTracer(),
            [0, 1],
            [0, 2],
            [0.5, 0.5],
            [0.5, 0.5],
            1.0,
        ),
        (
            XLinearInvdistLandTracer(),
            [0, 1],
            [0, 2],
            [0.5, 1.5],
            [0.5, 1.5],
            [1.0, 0.0],
        ),
    ],
)
def test_invdistland_interpolation(field, interpolator, t, z, y, x, expected):
    field.data[:] = 1.0
    field.data[:, :, 1:3, 1:3] = 0  # Set NaN land value to test inv_dist
    field.interp_method = interpolator

    value = field[t, z, y, x]
    np.testing.assert_array_almost_equal(value, expected)


def test_invdistland_interpolation_exact_corner_without_zero_division_warning(field):
    field.data[:] = 1.0
    field.data[:, :, 1:3, 1:3] = 0
    field.data[:, :, 0, 0] = 7.0
    field.interp_method = XLinearInvdistLandTracer()

    with np.errstate(divide="raise", invalid="raise"):
        value = field[0, 0, 0.0, 0.0]

    np.testing.assert_array_almost_equal(value, 7.0)


@pytest.mark.parametrize("mesh", [SphericalMesh(), FlatMesh()])
def test_interpolation_mesh_type(mesh, npart=10):
    mesh_str = "spherical" if mesh.is_spherical() else "flat"
    ds = simple_UV_dataset(mesh_str=mesh_str)
    ds["U"].data[:] = 1.0
    fieldset = FieldSet.from_sgrid_conventions(ds, mesh=mesh)

    lat = 30.0
    time = 0.0
    u_expected = 1.0 / (1852 * 60 * np.cos(np.radians(lat))) if mesh.is_spherical() else 1.0

    with pytest.warns(RuntimeWarning, match="Sampling of velocities should normally be done"):
        assert fieldset.U.eval(np.atleast_1d(time), np.array([0]), np.array([lat]), np.array([0])) == 1.0
        assert fieldset.V[time, 0, lat, 0] == 0.0

    u, v = fieldset.UV[time, 0, lat, 0]
    assert np.isclose(u, u_expected, atol=1e-7)
    assert v == 0.0


@pytest.fixture
def corner_gather_data() -> xr.DataArray:
    rng = np.random.default_rng(0)
    return xr.DataArray(rng.random((6, 5, 7, 8)), dims=("time", "ZG", "lat", "lon"))


CORNER_GATHER_AXIS_DIM = {"X": "lon", "Y": "lat", "Z": "ZG"}


def _agrid_corners(data, ti, zi, yi, xi, lenT, lenZ, npart):  # noqa: N803
    return _get_corner_data_Agrid(data, ti, zi, yi, xi, lenT, lenZ, npart, CORNER_GATHER_AXIS_DIM)


@pytest.mark.parametrize("lenT", [1, 2])
@pytest.mark.parametrize("lenZ", [1, 2])
@pytest.mark.parametrize("uniform_clock", [True, False])
def test_corner_gather_batch_matches_single_particle(corner_gather_data, lenT, lenZ, uniform_clock):  # noqa: N803
    """Gathering a batch must give each particle what it would get on its own.

    Interpolation is per-particle, so batching cannot change a result. The index
    arrays and the final reshape must therefore agree on where each particle sits
    in the flat gather.
    """
    rng = np.random.default_rng(1)
    npart = 5
    if uniform_clock:
        ti, zi = np.full(npart, 2), np.full(npart, 1)
    else:
        ti, zi = rng.integers(0, 4, npart), rng.integers(0, 3, npart)
    yi, xi = rng.integers(0, 5, npart), rng.integers(0, 6, npart)

    batch = _agrid_corners(corner_gather_data, ti, zi, yi, xi, lenT, lenZ, npart)

    for p in range(npart):
        single = _agrid_corners(
            corner_gather_data, ti[p : p + 1], zi[p : p + 1], yi[p : p + 1], xi[p : p + 1], lenT, lenZ, 1
        )
        np.testing.assert_array_equal(batch[..., p], single[..., 0])


def test_corner_gather_axes_are_ordered_t_z_y_x(corner_gather_data):
    """The returned axes must be (T, Z, Y, X, particle), as the interpolators assume."""
    rng = np.random.default_rng(2)
    npart = 4
    ti, zi = rng.integers(0, 4, npart), rng.integers(0, 3, npart)
    yi, xi = rng.integers(0, 5, npart), rng.integers(0, 6, npart)

    out = _agrid_corners(corner_gather_data, ti, zi, yi, xi, 2, 2, npart)
    raw = corner_gather_data.values

    assert out.shape == (2, 2, 2, 2, npart)
    for p in range(npart):
        for it, iz, iy, ix in np.ndindex(2, 2, 2, 2):
            assert out[it, iz, iy, ix, p] == raw[ti[p] + it, zi[p] + iz, yi[p] + iy, xi[p] + ix]


def test_corner_gather_keeps_axes_missing_from_the_mapping():
    """An axis absent from ``axis_dim`` is not indexed, but still shapes the result."""
    rng = np.random.default_rng(3)
    data = xr.DataArray(rng.random((6, 1, 7, 8)), dims=("time", "ZG", "lat", "lon"))
    npart = 3
    ti = np.array([0, 2, 3])
    zi = np.zeros(npart, dtype=int)
    yi, xi = rng.integers(0, 5, npart), rng.integers(0, 6, npart)

    out = _get_corner_data_Agrid(data, ti, zi, yi, xi, 2, 1, npart, {"X": "lon", "Y": "lat"})

    assert out.shape == (2, 1, 2, 2, npart)
    for p in range(npart):
        assert out[0, 0, 0, 0, p] == data.values[ti[p], 0, yi[p], xi[p]]


def test_get_offsets_dictionary():
    ds = simple_UV_dataset()
    xgrid = XGrid(ds, mesh=FlatMesh())

    # verify simple_UV_dataset padding
    assert xgrid.sgrid_metadata.face_dimensions[0].padding == Padding.LOW
    assert xgrid.sgrid_metadata.vertical_dimensions[0].padding == Padding.BOTH

    offsets = _get_offsets_dictionary(xgrid)

    assert offsets["X"] == 1
    assert offsets["Z"] == 1

    xgrid.sgrid_metadata.face_dimensions[0].padding = Padding.HIGH
    xgrid.sgrid_metadata.face_dimensions[1].padding = Padding.HIGH
    xgrid.sgrid_metadata.vertical_dimensions[0].padding = Padding.NONE

    offsets = _get_offsets_dictionary(xgrid)

    assert offsets["X"] == 0
    assert offsets["Z"] == 0


@pytest.mark.parametrize("ti", [5, 20])
@pytest.mark.parametrize("xi", [0, 10, 70])
def test_interp3Dfields_swash(ti, xi):
    files = parcels.tutorial.get_dataset_files("SWASH_data/data")
    names = ["coord", "U", "V", "W", "WATLEV", "ZK"]
    file_dict = {name: file for name, file in zip(names, files, strict=True)}
    with pytest.warns(UserWarning, match="The swash_to_sgrid function is experimental"):
        ds_fset = parcels.convert.swash_to_sgrid(field_files=file_dict)
    fieldset = FieldSet.from_sgrid_conventions(ds_fset)

    yi = 0
    t = fieldset.watlev.grid.time[ti]
    yc = (fieldset.watlev.grid.lat[yi, 0] + fieldset.watlev.grid.lat[yi + 1, 0]) / 2
    xc = (fieldset.watlev.grid.lon[yi, xi] + fieldset.watlev.grid.lon[yi, xi + 1]) / 2

    interp = fieldset.watlev.eval(np.asarray(t), np.asarray(0.0), np.asarray(yc), np.asarray(xc))
    raw = fieldset.watlev.data[0, 0, yi, xi].values
    np.testing.assert_allclose(interp, raw, atol=1e-5)


class XNearest_Velocity(VectorInterpolator):  # noqa:  N801
    """Nearest-Neighbour interpolation on a regular grid for VectorFields of velocity."""

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions,
        vectorfield: VectorField,
    ):
        """Nearest-Neighbour interpolation on a regular grid for VectorFields of velocity."""
        _xnearest = XNearest()
        u = _xnearest.interp(particle_positions, grid_positions, vectorfield.U)
        v = _xnearest.interp(particle_positions, grid_positions, vectorfield.V)
        w = _xnearest.interp(particle_positions, grid_positions, vectorfield.W)
        return u, v, w


@pytest.mark.parametrize(
    ("interp_name", "interp_method"),
    [
        ("linear", XLinear),
        ("freeslip", XFreeslip),
        ("nearest", XNearest_Velocity),
        ("cgrid_velocity", CGrid_Velocity),
    ],
)
def test_interp_regression_v3(interp_name, interp_method, tmp_zarr, tmp_parquet):
    """Test that the v4 versions of the interpolation are the same as the v3 versions."""
    ds_input = xr.open_dataset(str(TEST_DATA / f"test_interpolation_data_random_{interp_name}.nc"))
    ydim = ds_input["U"].shape[2]
    xdim = ds_input["U"].shape[3]
    time = [np.timedelta64(int(t), "s") for t in ds_input["time"].values]

    # Convert the coordinates to float32 to match v3 behavior. This makes a difference for Cgrid velocity interpolation
    for dim in ["lon", "lat", "depth"]:
        ds_input[dim] = ds_input[dim].astype(np.float32)

    ds = xr.Dataset(
        {
            "U": (["time", "ZG", "YG", "XG"], ds_input["U"].values),
            "V": (["time", "ZG", "YG", "XG"], ds_input["V"].values),
            "W": (["time", "ZG", "YG", "XG"], ds_input["W"].values),
        },
        coords={
            "time": (["time"], time, {"axis": "T"}),
            "ZG": (["ZG"], ds_input["depth"].values, {"axis": "Z", "units": "m", "positive": "down"}),
            "YC": (["YC"], np.arange(ydim) + 0.5, {"axis": "Y", "units": "m"}),
            "YG": (["YG"], np.arange(ydim), {"axis": "Y", "units": "m"}),
            "XC": (["XC"], np.arange(xdim) + 0.5, {"axis": "X", "units": "m"}),
            "XG": (["XG"], np.arange(xdim), {"axis": "X", "units": "m"}),
            "lat": (["YG"], ds_input["lat"].values, {"axis": "Y", "units": "m"}),
            "lon": (["XG"], ds_input["lon"].values, {"axis": "X", "units": "m"}),
        },
    ).pipe(
        sgrid._attach_sgrid_metadata,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("XG", "YG"),
            face_dimensions=(
                sgrid.FaceNodePadding("XC", "XG", sgrid.Padding.LOW),
                sgrid.FaceNodePadding("YC", "YG", sgrid.Padding.LOW),
            ),
            node_coordinates=("lon", "lat"),
            vertical_dimensions=(sgrid.FaceNodePadding("ZC", "ZG", sgrid.Padding.HIGH),),
        ),
    )

    fieldset = FieldSet.from_sgrid_conventions(ds)
    if interp_name in ["cgrid_velocity", "freeslip", "nearest"]:
        fieldset.UVW.interp_method = interp_method()

    x, y, z = np.meshgrid(np.linspace(0, 1, 7), np.linspace(0, 1, 13), np.linspace(0, 1, 5))

    TestP = Particle.add_variable(Variable("pid", dtype=np.int32, initial=0))
    pset = ParticleSet(fieldset, pclass=TestP, x=x, y=y, z=z, pid=np.arange(x.size))

    def DeleteParticle(particles, fieldset):
        any_error = particles.state >= 50  # This captures all Errors
        particles[any_error].state = StatusCode.Delete

    outfile = ParticleFile(tmp_parquet, outputdt=np.timedelta64(1, "s"))
    pset.execute(
        [AdvectionRK4_3D, DeleteParticle],
        runtime=np.timedelta64(4, "s"),
        dt=np.timedelta64(1, "s"),
        output_file=outfile,
    )
    particlefile_to_v3_zarr(tmp_parquet, tmp_zarr)
    ds_v4 = xr.open_zarr(tmp_zarr)

    ds_v3 = xr.open_zarr(str(TEST_DATA / f"test_interpolation_jit_{interp_name}.zarr"))
    # v3 zarr is not sorted by particle_id, so we sort it here to match the v4 output
    ds_v3 = ds_v3.sortby("trajectory")

    # v4 also writes last timestep, so has one more observation than v3. We ignore the last timestep to match v3.
    np.testing.assert_allclose(ds_v3["lon"].values, ds_v4["lon"].values[:, :-1], atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(ds_v3["lat"].values, ds_v4["lat"].values[:, :-1], atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(ds_v3["z"].values, ds_v4["z"].values[:, :-1], atol=1e-6, equal_nan=True)


@pytest.mark.parametrize(
    "x, y, z",
    [
        (-98.2, -62.3, 7.0),  # in the first vertical cell, between the surface and sw_ocean[0]
        (-96.4, -61.1, 25.0),
        (-99.9, -64.6, 59.0),
    ],
)
def test_bgrid_velocity_interpolation(x, y, z):
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    u, v, wt = ds_mom5["u"], ds_mom5["v"], ds_mom5["wt"]
    ds = mom5_to_sgrid(fields={"U": u, "V": v, "W": wt})
    fieldset = FieldSet.from_sgrid_conventions(ds)

    xu = u["xu_ocean"].values
    i = np.searchsorted(xu, x) - 1  # corner to the west of the particle
    xsi = (x - xu[i]) / (xu[i + 1] - xu[i])
    nodes = np.array([0.0, 10.0, 30.0, 60.0])
    k = np.searchsorted(nodes, z) - 1  # vertical cell of the particle
    zeta = (z - nodes[k]) / (nodes[k + 1] - nodes[k])

    # U and V: bilinear between the corners (here they only change along X), using the values of the cell's level
    u_expected = 0.1 + 0.01 * (i + xsi) + 0.1 * k
    v_expected = 0.05 - 0.01 * (i + xsi) + 0.1 * k
    # W: linear between the top and the bottom of the cell, using the values of the tracer cell (i + 1) the particle
    # is in. W is zero at the surface, and is -wt (positive downward) below
    wt_nodes = np.concatenate([[0.0], 1e-4 * (np.arange(3) + 1) + 1e-5 * (i + 1)])
    w_expected = -((1 - zeta) * wt_nodes[k] + zeta * wt_nodes[k + 1])

    deg2m = 1852 * 60.0
    uvw = fieldset.UVW[0.0, z, y, x]
    np.testing.assert_allclose(uvw[0], u_expected / (deg2m * np.cos(np.radians(y))), rtol=1e-6)
    np.testing.assert_allclose(uvw[1], v_expected / deg2m, rtol=1e-6)
    np.testing.assert_allclose(uvw[2], w_expected, rtol=1e-6)


def test_mom5_tracer_is_constant_in_cell():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    u, v, wt, temp = ds_mom5["u"], ds_mom5["v"], ds_mom5["wt"], ds_mom5["temp"]
    ds = mom5_to_sgrid(fields={"U": u, "V": v, "W": wt, "T": temp})
    fieldset = FieldSet.from_sgrid_conventions(ds)
    fieldset.T.interp_method = CGrid_Tracer()

    # temp is 10 - k in vertical cell k, which is between the vertical nodes [0, 10, 30, 60]
    np.testing.assert_array_equal(fieldset.T[0.0, [5.0, 15.0, 40.0], [-62.0] * 3, [-98.0] * 3], [10.0, 9.0, 8.0])
