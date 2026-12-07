"""Parcels holds particle data, and its own arrays that meet particle data, in the array library of the field data.

These tests hold field data in CuPy arrays on a machine with a GPU, and otherwise in MockCuPyArrays
(tests/mock_cupy_arrays.py), which compute with NumPy underneath but, like CuPy arrays, refuse implicit conversion
to NumPy.
"""

import numpy as np
import pytest

import parcels
from parcels._core.mesh import FlatMesh
from parcels._core.utils.array_backend import to_numpy
from parcels._datasets.structured.circulation_models import datasets as datasets_circulation_models
from parcels._datasets.structured.generated import simple_UV_dataset
from parcels._datasets.structured.generic import datasets as datasets_structured
from parcels._datasets.unstructured.generic import datasets as datasets_unstructured
from tests.mock_cupy_arrays import accept_mock_cupy_arrays, cupy_array_type, with_field_data_as_cupy_arrays


@pytest.fixture(autouse=True)
def _array_namespace_accepts_mock_cupy_arrays(monkeypatch):
    accept_mock_cupy_arrays(monkeypatch)


# ------------------------------------------------------------------------------------------------
# FieldSets with their field data in CuPy arrays (MockCuPyArrays without a GPU), one per kind of grid
# ------------------------------------------------------------------------------------------------
def _rectilinear_fieldset():
    ds = with_field_data_as_cupy_arrays(simple_UV_dataset(mesh_str="flat"), ("U", "V"))
    return parcels.FieldSet.from_sgrid_conventions(ds, mesh=FlatMesh())


def _curvilinear_fieldset():
    ds = datasets_structured["2d_left_rotated"].copy()
    ds = ds[["U_A_grid", "V_A_grid", "grid"]].rename({"U_A_grid": "U", "V_A_grid": "V"})
    return parcels.FieldSet.from_sgrid_conventions(with_field_data_as_cupy_arrays(ds, ("U", "V")))


def _bgrid_with_depth_fieldset():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    ds = parcels.convert.mom5_to_sgrid(fields={"U": ds_mom5["u"], "V": ds_mom5["v"], "W": ds_mom5["wt"]})
    return parcels.FieldSet.from_sgrid_conventions(with_field_data_as_cupy_arrays(ds, ("U", "V", "W")))


def _unstructured_fieldset():
    ds = datasets_unstructured["stommel_gyre_delaunay"].copy()
    return parcels.FieldSet.from_ugrid_conventions(with_field_data_as_cupy_arrays(ds, ("U", "V", "W", "p")))


FIELDSET_AND_GRID_ARRAY_NAMES = {
    "rectilinear": (_rectilinear_fieldset, ("lon", "lat")),
    "curvilinear": (_curvilinear_fieldset, ("lon", "lat")),
    "bgrid_with_depth": (_bgrid_with_depth_fieldset, ("lon", "lat", "depth")),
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
        assert isinstance(getattr(field.grid, f"_xp_{name}"), cupy_array_type()), name
    if field.time_interval is not None:
        assert isinstance(field.model._xp_time_since_start_s, cupy_array_type())


def test_particle_data_and_variables_added_later_follow_field_data():
    pset = parcels.ParticleSet(_rectilinear_fieldset(), x=np.linspace(0.5, 2.0, 5), y=np.linspace(0.5, 9.0, 5))
    pset.add_variable(parcels.Variable("age_s", dtype=np.float32, initial=0.0, to_write=False))
    for name, values in pset._data.items():
        assert isinstance(values, cupy_array_type()), name


def test_values_set_on_a_particle_set_are_held_in_the_library_of_the_particle_data():
    pset = parcels.ParticleSet(_rectilinear_fieldset(), x=np.linspace(0.5, 2.0, 5), y=np.linspace(0.5, 9.0, 5))
    pset.x = np.full(5, 1.5)
    assert isinstance(pset._data["x"], cupy_array_type())
    np.testing.assert_array_equal(to_numpy(pset._data["x"]), np.full(5, 1.5))


def test_constant_fields_are_held_in_the_library_of_the_field_data():
    fieldset = _rectilinear_fieldset()
    fieldset.add_constant_field("Kh", 1.0)
    assert isinstance(fieldset.constant_model.data["Kh"].data, cupy_array_type())
    assert fieldset.constant_model._xp is fieldset._xp
    assert fieldset.constant_model.grid._xp is fieldset._xp


# ------------------------------------------------------------------------------------------------
# Field data has to be held in one array library
# ------------------------------------------------------------------------------------------------
def test_model_with_fields_in_different_libraries_raises():
    ds = with_field_data_as_cupy_arrays(simple_UV_dataset(mesh_str="flat"), ("U",))
    with pytest.raises(TypeError, match="fields of a model have to be held in one array library"):
        parcels.FieldSet.from_sgrid_conventions(ds, mesh=FlatMesh())


def test_fieldset_of_models_in_different_libraries_raises():
    model_with_cupy_field_data = _rectilinear_fieldset().models[0]
    numpy_fieldset = parcels.FieldSet.from_sgrid_conventions(simple_UV_dataset(mesh_str="flat"), mesh=FlatMesh())
    with pytest.raises(TypeError, match="models of a FieldSet have to hold their field data in one array library"):
        parcels.FieldSet([model_with_cupy_field_data, numpy_fieldset.models[0]])
