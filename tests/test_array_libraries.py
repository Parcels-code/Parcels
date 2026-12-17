"""Tests that ensure Parcels does not make any implicit conversions between internal NumPy arrays and particle or
field data held in a different type of array that does not support implicit conversion (i.e. CuPy).
"""

import array_api_compat.numpy
import numpy as np
import pytest

import parcels
from parcels._core.mesh import FlatMesh
from parcels._core.utils.array_backend import to_numpy
from parcels._datasets.structured.circulation_models import datasets as datasets_circulation_models
from parcels._datasets.structured.generated import simple_UV_dataset, simple_UV_sigma_dataset
from parcels._datasets.structured.generic import datasets as datasets_structured
from parcels._datasets.unstructured.generated import sigma_coordinate_lattice_dataset
from parcels._datasets.unstructured.generic import datasets as datasets_unstructured
from tests.mock_cupy_arrays import (
    MockCuPyArray,
    accept_mock_cupy_arrays,
    mock_cupy_namespace,
    with_field_data_as_mock_cupy_arrays,
)


@pytest.fixture(autouse=True)
def _array_namespace_accepts_mock_cupy_arrays(monkeypatch):
    accept_mock_cupy_arrays(monkeypatch)


# ------------------------------------------------------------------------------------------------
# FieldSet creation functions that return FieldSets with their field data in MockCuPyArrays
# ------------------------------------------------------------------------------------------------
def _rectilinear_fieldset(hold_field_data=with_field_data_as_mock_cupy_arrays):
    ds = hold_field_data(simple_UV_dataset(mesh_str="flat"), ("U", "V"))
    return parcels.FieldSet.from_sgrid_conventions(ds, mesh=FlatMesh())


def _curvilinear_fieldset(hold_field_data=with_field_data_as_mock_cupy_arrays):
    ds = datasets_structured["2d_left_rotated"].copy()
    ds = ds[["U_A_grid", "V_A_grid", "grid"]].rename({"U_A_grid": "U", "V_A_grid": "V"})
    return parcels.FieldSet.from_sgrid_conventions(hold_field_data(ds, ("U", "V")))


def _bgrid_with_depth_fieldset(hold_field_data=with_field_data_as_mock_cupy_arrays):
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    ds = parcels.convert.mom5_to_sgrid(fields={"U": ds_mom5["u"], "V": ds_mom5["v"], "W": ds_mom5["wt"]})
    return parcels.FieldSet.from_sgrid_conventions(hold_field_data(ds, ("U", "V", "W")))


def _unstructured_fieldset(hold_field_data=with_field_data_as_mock_cupy_arrays):
    ds = datasets_unstructured["stommel_gyre_delaunay"].copy()
    return parcels.FieldSet.from_ugrid_conventions(hold_field_data(ds, ("U", "V", "W", "p")))


FIELDSET_AND_GRID_ARRAY_NAMES = {
    "rectilinear": (_rectilinear_fieldset, ("lon", "lat")),
    "curvilinear": (_curvilinear_fieldset, ("lon", "lat")),
    "bgrid_with_depth": (_bgrid_with_depth_fieldset, ("lon", "lat", "z")),
    "unstructured": (
        _unstructured_fieldset,
        (
            "z",
            "face_node_connectivity",
            "face_edge_connectivity",
            "node_x",
            "node_y",
            "node_z",
            "node_lon",
            "node_lat",
        ),
    ),
}


# ------------------------------------------------------------------------------------------------
# Particle data and Parcels' own arrays follow the field data
# ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("case_name", FIELDSET_AND_GRID_ARRAY_NAMES)
def test_grid_and_time_arrays_follow_field_data(case_name):
    make_fieldset, grid_array_names = FIELDSET_AND_GRID_ARRAY_NAMES[case_name]
    field = make_fieldset().U
    for name in grid_array_names:
        assert isinstance(getattr(field.grid, f"_xp_{name}"), MockCuPyArray), name
    if field.time_interval is not None:
        assert isinstance(field.model._xp_time_since_start_s, MockCuPyArray)


def test_particle_data_and_variables_added_later_follow_field_data():
    pset = parcels.ParticleSet(_rectilinear_fieldset(), x=np.linspace(0.5, 2.0, 5), y=np.linspace(0.5, 9.0, 5))
    pset.add_variable(parcels.Variable("age_s", dtype=np.float32, initial=0.0, to_write=False))
    for name, values in pset._data.items():
        assert isinstance(values, MockCuPyArray), name


def test_values_set_on_a_particle_set_are_held_in_the_library_of_the_particle_data():
    pset = parcels.ParticleSet(_rectilinear_fieldset(), x=np.linspace(0.5, 2.0, 5), y=np.linspace(0.5, 9.0, 5))
    pset.x = np.full(5, 1.5)
    assert isinstance(pset._data["x"], MockCuPyArray)
    np.testing.assert_array_equal(to_numpy(pset._data["x"]), np.full(5, 1.5))


def test_constant_fields_are_held_in_the_library_of_the_field_data():
    fieldset = _rectilinear_fieldset()
    fieldset.add_constant_field("Kh", 1.0)
    assert isinstance(fieldset.constant_model.data["Kh"].data, MockCuPyArray)
    assert fieldset.constant_model._xp is fieldset._xp
    assert fieldset.constant_model.grid._xp is fieldset._xp


# ------------------------------------------------------------------------------------------------
# Field data has to be held in one array library
# ------------------------------------------------------------------------------------------------
def test_model_with_fields_in_different_libraries_raises():
    ds = with_field_data_as_mock_cupy_arrays(simple_UV_dataset(mesh_str="flat"), ("U",))
    with pytest.raises(TypeError, match="fields of a model have to be held in one array library"):
        parcels.FieldSet.from_sgrid_conventions(ds, mesh=FlatMesh())


def test_fieldset_of_models_in_different_libraries_raises():
    model_with_mock_cupy_field_data = _rectilinear_fieldset().models[0]
    numpy_fieldset = parcels.FieldSet.from_sgrid_conventions(simple_UV_dataset(mesh_str="flat"), mesh=FlatMesh())
    with pytest.raises(TypeError, match="models of a FieldSet have to hold their field data in the same array library"):
        parcels.FieldSet([model_with_mock_cupy_field_data, numpy_fieldset.models[0]])


# ------------------------------------------------------------------------------------------------
# Particle simulations run with their field data in MockCuPyArrays
# ------------------------------------------------------------------------------------------------
FIELDSET_AND_RELEASE_POSITIONS = {
    "rectilinear": (_rectilinear_fieldset, {"x": np.linspace(0.5, 2.0, 5), "y": np.linspace(0.5, 9.0, 5)}),
    "curvilinear": (_curvilinear_fieldset, {"x": np.linspace(12.0, 20.0, 5), "y": np.full(5, 28.0)}),
    "bgrid_with_depth": (
        _bgrid_with_depth_fieldset,
        {"x": np.array([-98.0, -97.0]), "y": np.array([-62.0, -61.0]), "z": np.array([15.0, 40.0])},
    ),
    "unstructured": (
        _unstructured_fieldset,
        {"x": np.linspace(10.0, 50.0, 5), "y": np.linspace(10.0, 50.0, 5), "z": np.full(5, 50.0)},
    ),
}


@pytest.mark.parametrize("case_name", FIELDSET_AND_RELEASE_POSITIONS)
def test_pset_execute(case_name, tmp_parquet):
    make_fieldset, release_positions = FIELDSET_AND_RELEASE_POSITIONS[case_name]
    pset = parcels.ParticleSet(make_fieldset(), **release_positions)
    output_file = parcels.ParticleFile(tmp_parquet, outputdt=np.timedelta64(1, "s"))
    pset.execute(
        parcels.kernels.AdvectionRK2,
        runtime=np.timedelta64(5, "s"),
        dt=np.timedelta64(1, "s"),
        output_file=output_file,
        verbose_progress=False,
    )
    for name, values in pset._data.items():
        assert isinstance(values, MockCuPyArray), name


# ------------------------------------------------------------------------------------------------
# Time-varying vertical coordinates are only supported with field data held in NumPy
# ------------------------------------------------------------------------------------------------
def _structured_dataset_with_time_varying_depth():
    return simple_UV_sigma_dataset(n_times=3, nz=4, ny=4, nx=3, eta=np.zeros((3, 4, 3)))


def _unstructured_dataset_with_time_varying_z():
    lattice_width = 5
    return sigma_coordinate_lattice_dataset(
        lattice_width,
        (0.0, 4e3),
        (0.0, 4e3),
        4,
        np.full((lattice_width, lattice_width), 100.0),
        eta=np.zeros((3, lattice_width, lattice_width)),
    )


@pytest.mark.parametrize(
    "make_dataset, build_fieldset",
    [
        (_structured_dataset_with_time_varying_depth, parcels.FieldSet.from_sgrid_conventions),
        (_unstructured_dataset_with_time_varying_z, parcels.FieldSet.from_ugrid_conventions),
    ],
)
def test_time_varying_vertical_coordinate_with_field_data_outside_numpy_raises(make_dataset, build_fieldset):
    with pytest.raises(NotImplementedError, match="Time-varying vertical coordinates"):
        build_fieldset(with_field_data_as_mock_cupy_arrays(make_dataset(), ("U", "V", "W")))


# ------------------------------------------------------------------------------------------------
# Dask-backed field data is loaded into MockCuPyArrays by to_chunk_cached_arrays
# ------------------------------------------------------------------------------------------------
def _with_field_data_as_dask_arrays(ds, field_names):
    for name in field_names:
        ds[name] = ds[name].chunk()
    return ds


@pytest.mark.parametrize("case_name", FIELDSET_AND_RELEASE_POSITIONS)
def test_pset_execute_on_chunk_cached_arrays(case_name):
    make_fieldset, release_positions = FIELDSET_AND_RELEASE_POSITIONS[case_name]
    particle_data = {}
    for array_module in (array_api_compat.numpy, mock_cupy_namespace):
        fieldset = make_fieldset(_with_field_data_as_dask_arrays).to_chunk_cached_arrays(array_module=array_module)
        pset = parcels.ParticleSet(fieldset, **release_positions)
        pset.execute(
            parcels.kernels.AdvectionRK2,
            runtime=np.timedelta64(5, "s"),
            dt=np.timedelta64(1, "s"),
            verbose_progress=False,
        )
        particle_data[array_module] = pset._data
    for name, values in particle_data[mock_cupy_namespace].items():
        assert isinstance(values, MockCuPyArray), name
        np.testing.assert_array_equal(to_numpy(values), particle_data[array_api_compat.numpy][name], err_msg=name)


def test_constant_field_added_before_to_chunk_cached_arrays():
    fieldset = _rectilinear_fieldset(_with_field_data_as_dask_arrays)
    fieldset.add_constant_field("C", 2.0)
    fieldset.to_chunk_cached_arrays(array_module=mock_cupy_namespace)
    constant = fieldset.constant_model.data["C"].data
    assert isinstance(constant, MockCuPyArray)
    np.testing.assert_array_equal(to_numpy(constant), 2.0)
    assert fieldset.constant_model._xp is mock_cupy_namespace
    assert fieldset.constant_model.grid._xp is mock_cupy_namespace


@pytest.mark.parametrize(
    "make_dataset, build_fieldset",
    [
        (_structured_dataset_with_time_varying_depth, parcels.FieldSet.from_sgrid_conventions),
        (_unstructured_dataset_with_time_varying_z, parcels.FieldSet.from_ugrid_conventions),
    ],
)
def test_time_varying_vertical_coordinate_to_chunk_cached_arrays_outside_numpy_raises(make_dataset, build_fieldset):
    fieldset = build_fieldset(_with_field_data_as_dask_arrays(make_dataset(), ("U", "V", "W")))
    with pytest.raises(NotImplementedError, match="Time-varying vertical coordinates"):
        fieldset.to_chunk_cached_arrays(array_module=mock_cupy_namespace)


@pytest.mark.parametrize("case_name", FIELDSET_AND_RELEASE_POSITIONS)
@pytest.mark.parametrize(
    "array_modules",
    [(array_api_compat.numpy, mock_cupy_namespace), (mock_cupy_namespace, array_api_compat.numpy)],
    ids=["numpy_to_mock_cupy", "mock_cupy_to_numpy"],
)
def test_pset_execute_after_switching_array_module(array_modules, case_name):
    make_fieldset, release_positions = FIELDSET_AND_RELEASE_POSITIONS[case_name]
    fieldset = make_fieldset(_with_field_data_as_dask_arrays)
    fieldset.add_constant_field("C", 2.0)
    pset = parcels.ParticleSet(fieldset, **release_positions)
    for array_module in array_modules:
        fieldset.to_chunk_cached_arrays(array_module=array_module)
        pset.execute(
            parcels.kernels.AdvectionRK2,
            runtime=np.timedelta64(5, "s"),
            dt=np.timedelta64(1, "s"),
            verbose_progress=False,
        )
        for name, values in pset._data.items():
            assert isinstance(values, array_module.ndarray), name
