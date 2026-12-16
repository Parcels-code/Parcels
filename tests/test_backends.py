import io
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import parcels
import parcels._core.model
import parcels.tutorial
from parcels._core.mesh import FlatMesh, SphericalMesh
from parcels._core.utils.array_backend import to_numpy
from parcels._datasets.structured.generated import simple_UV_dataset
from parcels._datasets.unstructured.generated import simple_small_delaunay
from parcels._datasets.unstructured.generic import _ux_constant_flow_face_centered_2D
from parcels.kernels import AdvectionRK2, AdvectionRK4
from tests.mock_cupy_arrays import MockCuPyArray, accept_mock_cupy_arrays, mock_cupy_namespace

BackendT = Literal["Dask", "NumPy", "ChunkCachedArray"]
BACKENDS: set[BackendT] = {"Dask", "NumPy", "ChunkCachedArray"}


@pytest.fixture(scope="module")
def nemo_dataset() -> xr.Dataset:
    ds_u = parcels.tutorial.open_dataset("NemoNorthSeaORCA025-N006_data/U")
    ds_v = parcels.tutorial.open_dataset("NemoNorthSeaORCA025-N006_data/V")
    ds_w = parcels.tutorial.open_dataset("NemoNorthSeaORCA025-N006_data/W")
    ds_coords = parcels.tutorial.open_dataset("NemoNorthSeaORCA025-N006_data/mesh_mask")[["glamf", "gphif"]]

    ds_fset = parcels.convert.nemo_to_sgrid(
        fields={"U": ds_u["uo"], "V": ds_v["vo"], "W": ds_w["wo"]},
        coords=ds_coords,
    )
    return ds_fset


@pytest.fixture(scope="module")
def nemo_results(tmp_path_factory, nemo_dataset) -> tuple[xr.Dataset, Path]:
    ref_parquet = tmp_path_factory.mktemp("nemo_ref") / "ref.parquet"
    run_simulation(
        nemo_dataset.copy(), ref_parquet, "NumPy"
    )  # pass in a copy to avoid in-place modifications to the dataset
    return nemo_dataset, ref_parquet


def fieldset_uses_backend(fset: parcels.FieldSet, backend: BackendT):
    # a bit of a hacky way to check for the backend.... probably better for us to change how backends are stored
    buf = io.StringIO()
    fset.describe(buf)
    return backend in buf.getvalue()


def run_simulation(ds: xr.Dataset, output_path: Path, backend: BackendT) -> Path:
    if backend == "NumPy":
        ds.load()

    fset = parcels.FieldSet.from_sgrid_conventions(ds)

    if backend == "ChunkCachedArray":
        fset.to_chunk_cached_arrays()
    elif backend == "Dask":
        fset.to_dask_arrays()

    assert fieldset_uses_backend(fset, backend)

    npart = 1000
    lons = np.linspace(1.9, 3.4, npart)
    lats = np.linspace(51.6, 52.5, npart)
    z = np.ones(npart)
    pset = parcels.ParticleSet(fset, x=lons, y=lats, z=z)

    def delete_particle(particles, fieldset):
        error_states = (
            parcels.StatusCode.ErrorOutOfBounds,
            parcels.StatusCode.ErrorGridSearching,
        )
        for error in error_states:
            particles.state = np.where(
                particles.state == error,
                parcels.StatusCode.Delete,
                particles.state,
            )

    pfile = parcels.ParticleFile(output_path, outputdt=np.timedelta64(6, "h"))
    pset.execute(
        [AdvectionRK4, delete_particle],
        runtime=np.timedelta64(1, "D"),
        dt=np.timedelta64(1, "h"),
        output_file=pfile,
    )

    return output_path


@pytest.mark.parametrize(
    "backend",
    BACKENDS
    - {
        "NumPy",  # reference point
    },
)
def test_nemo_identical_across_backends(nemo_results, tmp_parquet, backend):
    ds = nemo_results[0]
    ref_parquet = nemo_results[1]

    assert str(ref_parquet) != str(tmp_parquet)  # just covering my bases with Pytest fixture usage

    run_simulation(ds, tmp_parquet, backend)

    ref_df = pd.read_parquet(ref_parquet)
    test_df = pd.read_parquet(tmp_parquet)

    ref_df = ref_df.sort_values(["particle_id", "t"]).reset_index(drop=True)
    test_df = test_df.sort_values(["particle_id", "t"]).reset_index(drop=True)

    np.testing.assert_allclose(test_df["x"].values, ref_df["x"].values, atol=1e-5)
    np.testing.assert_allclose(test_df["y"].values, ref_df["y"].values, atol=1e-5)
    np.testing.assert_allclose(test_df["z"].values, ref_df["z"].values, atol=1e-5)


@pytest.mark.parametrize(
    "backend",
    BACKENDS
    - {
        "NumPy",  # reference point
    },
)
def test_field_without_depth_identical_across_backends(backend: BackendT):
    """Fields without a depth dimension get a size-1 ``mockZ`` dimension, which must
    also be indexable by every backend (gh-2897).
    """
    ds = simple_UV_dataset(n_times=10, nz=1, ny=20, nx=20, mesh_str="flat").isel(ZG=0, drop=True)
    ds["U"].data[:] = 1.0 + ds["XG"].values / 20  # spatially varying, so the corners matter
    ds["V"].data[:] = 0.5

    def run(backend: BackendT) -> tuple[np.ndarray, np.ndarray]:
        fset = parcels.FieldSet.from_sgrid_conventions(ds if backend == "NumPy" else ds.chunk())
        assert "mockZ" in fset.U.data.dims
        if backend == "ChunkCachedArray":
            fset.to_chunk_cached_arrays()
        elif backend == "Dask":
            fset.to_dask_arrays()
        assert fieldset_uses_backend(fset, backend)

        pset = parcels.ParticleSet(fset, x=np.linspace(2, 6, 10), y=np.linspace(2, 6, 10))
        pset.execute(AdvectionRK2, runtime=np.timedelta64(2, "s"), dt=np.timedelta64(1, "s"))
        return pset.x, pset.y

    ref_x, ref_y = run("NumPy")
    x, y = run(backend)
    np.testing.assert_allclose(x, ref_x)
    np.testing.assert_allclose(y, ref_y)


@pytest.mark.parametrize(
    "backend",
    BACKENDS
    - {
        "NumPy",  # reference point
    },
)
def test_fieldset_describe_backend(nemo_dataset, backend: BackendT):
    if backend == "NumPy":
        nemo_dataset.load()

    fieldset = parcels.FieldSet.from_sgrid_conventions(nemo_dataset)

    if backend == "ChunkCachedArray":
        fieldset.to_chunk_cached_arrays()
    elif backend == "Dask":
        fieldset.to_dask_arrays()

    assert fieldset_uses_backend(fieldset, backend)

    for other_backend in BACKENDS - {backend}:
        assert not fieldset_uses_backend(fieldset, other_backend)


def test_chunk_cached_arrays_on_unstructured_fieldset():
    ds = simple_small_delaunay().chunk({"time": 1})
    fset = parcels.FieldSet.from_ugrid_conventions(ds)
    fset.to_chunk_cached_arrays()
    assert fieldset_uses_backend(fset, "ChunkCachedArray")


@pytest.mark.parametrize("backend", BACKENDS - {"NumPy"})
@pytest.mark.parametrize("mesh_str", ["flat", "spherical"])
@pytest.mark.parametrize("dt_minutes", [15, -15], ids=["forward", "backward"])
def test_lazy_advection_matches_numpy_on_structured_grids(backend: BackendT, mesh_str, dt_minutes):
    """An identical advection must give identical trajectories whether the field
    is numpy-backed or lazily loaded -- for both forward (dt > 0) and backward
    (dt < 0) integration on structured grids.
    """
    ds = simple_UV_dataset(mesh_str=mesh_str)
    ds["U"].data[:] = 1.0  # steady zonal flow -> in-bounds, deterministic

    def run(backend: BackendT):
        fs = parcels.FieldSet.from_sgrid_conventions(ds if backend == "NumPy" else ds.chunk({"time": 1}))
        if backend == "ChunkCachedArray":
            fs.to_chunk_cached_arrays()
        elif backend == "Dask":
            fs.to_dask_arrays()
        assert fieldset_uses_backend(fs, backend)
        pset = parcels.ParticleSet(fs, x=np.zeros(10), y=np.linspace(-10, 10, 10))
        pset.execute(AdvectionRK2, runtime=7200, dt=np.timedelta64(dt_minutes, "m"))
        return np.array(pset.x), np.array(pset.y)

    x_np, y_np = run("NumPy")
    x, y = run(backend)
    np.testing.assert_allclose(x, x_np, atol=1e-9)
    np.testing.assert_allclose(y, y_np, atol=1e-9)


@pytest.mark.parametrize("backend", BACKENDS - {"NumPy"})
@pytest.mark.parametrize("mesh", [FlatMesh(), SphericalMesh()])
@pytest.mark.parametrize("dt_minutes", [15, -15], ids=["forward", "backward"])
def test_lazy_advection_matches_numpy_on_unstructured_grids(backend: BackendT, mesh, dt_minutes):
    """An identical advection must give identical trajectories whether the field
    is numpy-backed or lazily loaded -- for both forward (dt > 0) and backward
    (dt < 0) integration on unstructured grids.
    """
    ds = _ux_constant_flow_face_centered_2D()

    def run(backend: BackendT):
        fs = parcels.FieldSet.from_ugrid_conventions(ds if backend == "NumPy" else ds.chunk({"time": 1}), mesh=mesh)
        if backend == "ChunkCachedArray":
            fs.to_chunk_cached_arrays()
        elif backend == "Dask":
            fs.to_dask_arrays()
        assert fieldset_uses_backend(fs, backend)
        pset = parcels.ParticleSet(fs, x=10 * np.ones(10), y=np.linspace(5, 15, 10))
        pset.execute(AdvectionRK2, runtime=3600, dt=np.timedelta64(dt_minutes, "m"))
        return np.array(pset.x), np.array(pset.y)

    x_np, y_np = run("NumPy")
    x, y = run(backend)
    np.testing.assert_allclose(x, x_np, atol=1e-9)
    np.testing.assert_allclose(y, y_np, atol=1e-9)


def test_to_windowed_arrays_is_deprecated_alias_for_chunk_cached_arrays():
    ds = simple_UV_dataset(n_times=4, nz=1, ny=10, nx=10, mesh_str="flat").chunk({"time": 1})
    fset = parcels.FieldSet.from_sgrid_conventions(ds)
    with pytest.warns(FutureWarning, match="to_chunk_cached_arrays"):
        assert fset.to_windowed_arrays(max_levels=3) is fset
    assert fieldset_uses_backend(fset, "ChunkCachedArray")


def _flat_constant_flow_case(grid: str):
    """A dataset with a constant flow, a function that creates a FieldSet from it and particle release positions."""
    if grid == "structured":
        ds = simple_UV_dataset(mesh_str="flat")
        ds["U"].data[:] = 1.0  # steady zonal flow -> in-bounds, deterministic
        return ds, parcels.FieldSet.from_sgrid_conventions, np.zeros(10), np.linspace(-10, 10, 10)

    def from_ugrid_conventions(ds):
        return parcels.FieldSet.from_ugrid_conventions(ds, mesh=FlatMesh())

    return _ux_constant_flow_face_centered_2D(), from_ugrid_conventions, 10 * np.ones(10), np.linspace(5, 15, 10)


def _advect(fieldset: parcels.FieldSet, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pset = parcels.ParticleSet(fieldset, x=x, y=y)
    pset.execute(AdvectionRK2, runtime=3600, dt=np.timedelta64(15, "m"))
    return to_numpy(pset.x), to_numpy(pset.y)


@pytest.mark.parametrize("backend", BACKENDS - {"NumPy"})
@pytest.mark.parametrize("grid", ["structured", "unstructured"])
def test_to_numpy_arrays_loads_field_data(backend: BackendT, grid):
    ds, from_conventions, x, y = _flat_constant_flow_case(grid)
    x_ref, y_ref = _advect(from_conventions(ds), x, y)

    fieldset = from_conventions(ds.chunk({"time": 1}))
    if backend == "Dask":
        fieldset.to_dask_arrays()
    assert fieldset_uses_backend(fieldset, backend)

    assert fieldset.to_numpy_arrays() is fieldset
    assert fieldset_uses_backend(fieldset, "NumPy")

    x_out, y_out = _advect(fieldset, x, y)
    np.testing.assert_allclose(x_out, x_ref, atol=1e-9)
    np.testing.assert_allclose(y_out, y_ref, atol=1e-9)


def _cupy_array_type(library: str, monkeypatch) -> type:
    """The array type that ``to_cupy_arrays`` gives for ``library``.

    For "MockCuPy", ``to_cupy_arrays`` is patched to use the mock CuPy library of ``tests.mock_cupy_arrays``, so
    that this runs without a GPU. "CuPy" needs CuPy and a GPU.
    """
    if library == "MockCuPy":
        accept_mock_cupy_arrays(monkeypatch)
        monkeypatch.setattr(parcels._core.model, "_import_cupy", lambda: mock_cupy_namespace)
        return MockCuPyArray
    cupy = pytest.importorskip("cupy")
    try:
        n_devices = cupy.cuda.runtime.getDeviceCount()
    except cupy.cuda.runtime.CUDARuntimeError:
        n_devices = 0
    if n_devices == 0:
        pytest.skip("needs a GPU")
    return cupy.ndarray


@pytest.mark.parametrize("library", ["MockCuPy", "CuPy"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("grid", ["structured", "unstructured"])
def test_to_cupy_arrays_moves_field_data_to_cupy(library, backend: BackendT, grid, monkeypatch, request):
    ds, from_conventions, x, y = _flat_constant_flow_case(grid)
    x_ref, y_ref = _advect(from_conventions(ds), x, y)
    array_type = _cupy_array_type(library, monkeypatch)
    if library == "CuPy" and grid == "unstructured":
        request.applymarker(
            pytest.mark.xfail(
                raises=TypeError,
                strict=True,
                reason="The spatial hash of a flat UxGrid holds its bounds in 0-d NumPy arrays, which CuPy refuses "
                "to combine with CuPy arrays (MockCuPyArray accepts them)",
            )
        )

    fieldset = from_conventions(ds if backend == "NumPy" else ds.chunk({"time": 1}))
    if backend == "Dask":
        fieldset.to_dask_arrays()
    assert fieldset_uses_backend(fieldset, backend)

    assert fieldset.to_cupy_arrays() is fieldset
    for name in ("U", "V"):
        assert isinstance(getattr(fieldset, name).data.variable._data, array_type), name

    x_out, y_out = _advect(fieldset, x, y)
    np.testing.assert_allclose(x_out, x_ref, atol=1e-9)
    np.testing.assert_allclose(y_out, y_ref, atol=1e-9)

    # and back to the CPU
    fieldset.to_numpy_arrays()
    assert fieldset_uses_backend(fieldset, "NumPy")
    x_out, y_out = _advect(fieldset, x, y)
    np.testing.assert_allclose(x_out, x_ref, atol=1e-9)
    np.testing.assert_allclose(y_out, y_ref, atol=1e-9)


def _max_cache_bytes(fieldset: parcels.FieldSet, name: str) -> int:
    return getattr(fieldset, name).data.variable._data.cache._max_bytes


def test_to_chunk_cached_arrays_applies_new_settings():
    ds = simple_UV_dataset(n_times=4, nz=1, ny=10, nx=10, mesh_str="flat").chunk({"time": 1})
    fieldset = parcels.FieldSet.from_sgrid_conventions(ds)
    for name in ("U", "V"):
        assert _max_cache_bytes(fieldset, name) == 600_000_000  # wrapped with the default settings at creation

    assert fieldset.to_chunk_cached_arrays(max_cache_bytes=1_000_000) is fieldset
    for name in ("U", "V"):
        assert _max_cache_bytes(fieldset, name) == 1_000_000

    # A new FieldSet of the same models (as `+` creates) keeps the settings
    combined = parcels.FieldSet(fieldset.models)
    for name in ("U", "V"):
        assert _max_cache_bytes(combined, name) == 1_000_000

    x, y = np.zeros(10), np.linspace(-10, 10, 10)
    x_ref, y_ref = _advect(parcels.FieldSet.from_sgrid_conventions(ds.compute()), x, y)
    x_out, y_out = _advect(fieldset, x, y)
    np.testing.assert_allclose(x_out, x_ref, atol=1e-9)
    np.testing.assert_allclose(y_out, y_ref, atol=1e-9)
