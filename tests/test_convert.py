import numpy as np
import pytest
import uxarray as ux
import xarray as xr
import xroms

import parcels
import parcels.convert as convert
import parcels.tutorial
from parcels import FieldSet
from parcels._datasets.remote import open_remote_dataset
from parcels._datasets.structured.circulation_models import datasets as datasets_circulation_models
from parcels.interpolators._xinterpolators import _get_offsets_dictionary


@pytest.mark.parametrize(
    "U, V, coords",
    [
        pytest.param(
            parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/U"),
            parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/V"),
            parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/mesh_mask"),
            id="NemoCurvilinear_data_zonal",
        ),
    ],
)
def test_nemo_to_sgrid_2d(U, V, coords):  # noqa: N803
    ds = convert.nemo_to_sgrid(fields=dict(U=U, V=V), coords=coords)

    assert ds["grid"].attrs == {
        "cf_role": "grid_topology",
        "topology_dimension": 2,
        "node_dimensions": "x y",
        "face_dimensions": "x_center:x (padding:low) y_center:y (padding:low)",
        "node_coordinates": "lon lat",
        "vertical_dimensions": "ZC:ZG (padding:high)",
    }

    meta = ds.sgrid.metadata

    # Assuming that node_dimension1 and node_dimension2 correspond to X and Y respectively
    # check that U and V are properly defined on the staggered grid
    assert {
        meta.get_value_by_id("node_dimension1"),  # X edge
        meta.get_value_by_id("face_dimension2"),  # Y center
    }.issubset(set(ds["U"].dims))
    assert {
        meta.get_value_by_id("face_dimension1"),  # X center
        meta.get_value_by_id("node_dimension2"),  # Y edge
    }.issubset(set(ds["V"].dims))

    parcels.FieldSet.from_sgrid_conventions(ds)


@pytest.mark.parametrize(
    "U, V, depth, coords",
    [
        (
            open_remote_dataset("Benchmarks_MOi_data_metadata-only/U")[["vozocrtx"]].rename_vars({"vozocrtx": "U"}),
            open_remote_dataset("Benchmarks_MOi_data_metadata-only/V")[["vomecrty"]].rename_vars({"vomecrty": "V"}),
            open_remote_dataset("Benchmarks_MOi_data_metadata-only/W")["depthw"],
            open_remote_dataset("Benchmarks_MOi_data_metadata-only/mesh")[["glamf", "gphif"]].isel(t=0),
        ),
    ],
)
def test_nemo_to_sgrid_with_depth(U, V, depth, coords):  # noqa: N803
    coords["depthw"] = depth
    ds = parcels.convert.nemo_to_sgrid(fields=dict(U=U, V=V), coords=coords)

    assert ds["grid"].attrs == {
        "cf_role": "grid_topology",
        "topology_dimension": 2,
        "node_dimensions": "x y",
        "face_dimensions": "x_center:x (padding:low) y_center:y (padding:low)",
        "node_coordinates": "lon lat",
        "vertical_dimensions": "ZC:ZG (padding:high)",
    }

    meta = ds.sgrid.metadata

    # Assuming that node_dimension1 and node_dimension2 correspond to X and Y respectively
    # check that U and V are properly defined on the staggered grid
    assert {
        meta.get_value_by_id("node_dimension1"),  # X edge
        meta.get_value_by_id("face_dimension2"),  # Y center
    }.issubset(set(ds["U"].dims))
    assert {
        meta.get_value_by_id("face_dimension1"),  # X center
        meta.get_value_by_id("node_dimension2"),  # Y edge
    }.issubset(set(ds["V"].dims))

    with pytest.warns(parcels.FieldSetWarning, match="chunk cache holds"):
        parcels.FieldSet.from_sgrid_conventions(ds)


def test_convert_nemo_to_sgrid_without_time():
    ds = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/mesh_mask")
    ds_fset = parcels.convert.nemo_to_sgrid(fields={"fmask": ds.fmask}, coords=ds)
    fieldset = parcels.FieldSet.from_sgrid_conventions(ds_fset)

    assert "mockT" in fieldset.fmask.data.dims
    # sampling time-constant field should yield the same value
    assert fieldset.fmask[10, 0, 0, 0] == fieldset.fmask[1, 0, 0, 0]


def test_convert_nemo_offsets():
    U = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/U")
    V = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/V")
    coords = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/mesh_mask")

    ds = convert.nemo_to_sgrid(fields=dict(U=U, V=V), coords=coords)
    fieldset = FieldSet.from_sgrid_conventions(ds)

    offsets = _get_offsets_dictionary(fieldset.UV.grid)
    assert offsets["X"] == 1
    assert offsets["Y"] == 1
    assert offsets["Z"] == 0


def test_convert_nemo_3d_without_depthw():
    U = parcels.tutorial.open_dataset("NemoNorthSeaORCA025-N006_data/U")
    V = parcels.tutorial.open_dataset("NemoNorthSeaORCA025-N006_data/V")
    coords = parcels.tutorial.open_dataset("NemoNorthSeaORCA025-N006_data/mesh_mask")[["glamf", "gphif"]]

    with pytest.raises(ValueError, match="'depthw' is missing"):
        convert.nemo_to_sgrid(fields=dict(U=U["uo"], V=V["vo"]), coords=coords)


def test_convert_mitgcm_to_sgrid():
    ds = datasets_circulation_models["ds_MITgcm_netcdf"]
    ds = convert.mitgcm_to_sgrid(fields={"U": ds["U"], "V": ds["V"]}, coords=ds)
    parcels.FieldSet.from_sgrid_conventions(ds)


def test_convert_mitgcm_offsets():
    ds_fields = parcels.tutorial.open_dataset("MITgcm_example_data/mitgcm_UV_surface_zonally_reentrant")
    ds_fset = convert.mitgcm_to_sgrid(fields={"U": ds_fields.UVEL, "V": ds_fields.VVEL}, coords=ds_fields.coords)
    fieldset = FieldSet.from_sgrid_conventions(ds_fset)
    offsets = _get_offsets_dictionary(fieldset.UV.grid)
    assert offsets["X"] == 0
    assert offsets["Y"] == 0
    assert offsets["Z"] == 0


@pytest.mark.xfail(reason="Compatibility issue between xroms v0.6.1 and xgcm v0.10.1")
def test_convert_croco_offsets():
    ds = datasets_circulation_models["ds_CROCO_idealized"]
    coords = ds[["x_rho", "y_rho", "s_w", "time"]]
    ds, xgrid = xroms.roms_dataset(ds)
    ds.xroms.set_grid(xgrid)

    ds = convert.croco_to_sgrid(fields={"U": ds["u"], "V": ds["v"]}, coords=coords)
    fieldset = FieldSet.from_sgrid_conventions(ds)

    offsets = _get_offsets_dictionary(fieldset.UV.grid)
    assert offsets["X"] == 0
    assert offsets["Y"] == 0
    assert offsets["Z"] == 0


_COPERNICUS_DATASETS = [
    datasets_circulation_models["ds_copernicusmarine"],
    datasets_circulation_models["ds_copernicusmarine_elevation"],
    datasets_circulation_models["ds_copernicusmarine_waves"],
]


@pytest.mark.parametrize("ds", _COPERNICUS_DATASETS)
def test_convert_copernicusmarine(ds, caplog):
    if "uo" in ds:
        fields = {"U": ds["uo"], "V": ds["vo"]}
    elif "VSDX" in ds:
        fields = {"U": ds["VSDX"], "V": ds["VSDY"]}
    else:
        raise ValueError("Test dataset does not contain recognized current variables.")
    ds_fset = convert.copernicusmarine_to_sgrid(fields=fields)
    fieldset = FieldSet.from_sgrid_conventions(ds_fset)
    assert "U" in fieldset.fields
    assert "V" in fieldset.fields
    assert "UV" in fieldset.fields


def test_convert_copernicusmarine_no_currents(caplog):
    ds = datasets_circulation_models["ds_copernicusmarine"]
    ds_fset = convert.copernicusmarine_to_sgrid(fields={"do": ds["uo"]})
    fieldset = FieldSet.from_sgrid_conventions(ds_fset)
    assert "U" not in fieldset.fields
    assert "V" not in fieldset.fields
    assert "UV" not in fieldset.fields
    assert caplog.text == ""


@pytest.mark.filterwarnings("ignore:The delft3d_to_sgrid function is experimental")
def test_convert_structured_delft3d():
    ds = open_remote_dataset("Delft3D_data/Rotterdam_tiny")
    coords = ds[["XZETA", "YZETA", "SIGMA_C"]]
    ds_fset = convert.delft3d_to_sgrid(fields={"U": ds["VELU"], "V": ds["VELV"]}, coords=coords)
    fieldset = FieldSet.from_sgrid_conventions(ds_fset)
    assert "U" in fieldset.fields
    assert "V" in fieldset.fields
    assert "UV" in fieldset.fields


@pytest.mark.parametrize("ds", _COPERNICUS_DATASETS)
def test_convert_copernicusmarine_no_logs(ds, caplog):
    ds = ds.copy()
    zeros = xr.zeros_like(list(ds.data_vars.values())[0])
    ds["U"] = zeros
    ds["V"] = zeros

    ds_fset = convert.copernicusmarine_to_sgrid(fields={"U": ds["U"], "V": ds["V"]})
    fieldset = FieldSet.from_sgrid_conventions(ds_fset)
    assert "U" in fieldset.fields
    assert "V" in fieldset.fields
    assert "UV" in fieldset.fields
    assert caplog.text == ""


def test_convert_swash():
    files = parcels.tutorial.get_dataset_files("SWASH_data/data")

    names = ["coord", "U", "V", "W", "WATLEV", "ZK"]
    file_dict = {name: file for name, file in zip(names, files, strict=True)}
    with pytest.warns(UserWarning, match="The swash_to_sgrid function is experimental"):
        ds_fset = convert.swash_to_sgrid(field_files=file_dict)
    FieldSet.from_sgrid_conventions(ds_fset)


_ECMWF_DATASETS = [
    parcels.tutorial.open_dataset("CDS_ERA5_lowres_data/data"),
    parcels.tutorial.open_dataset("AIFSmeteo/data"),
]


@pytest.mark.parametrize("ds", _ECMWF_DATASETS)
def test_convert_ecmwf(ds):
    ds = ds.copy()
    ds_fset = convert.ecmwf_to_sgrid(fields={"U": ds["u"], "V": ds["v"], "W": ds["w"]})
    assert ds_fset["W"].units == "hPa/s"
    assert ds_fset["ZG"].units == "hPa"
    FieldSet.from_sgrid_conventions(ds_fset)


def test_convert_fesom_to_ugrid():
    grid_file = open_remote_dataset("Benchmarks_FESOM2-baroclinic-gyre/grid")
    data_files = open_remote_dataset("Benchmarks_FESOM2-baroclinic-gyre/data")

    grid = ux.open_grid(grid_file)
    uxds = ux.UxDataset(data_files, uxgrid=grid)
    uxds = convert.fesom_to_ugrid(uxds)
    FieldSet.from_ugrid_conventions(uxds)


@pytest.mark.parametrize("converter", ["copernicusmarine_to_sgrid", "nemo_to_sgrid"])
def test_convert_does_not_modify_input_w(converter):
    if converter == "copernicusmarine_to_sgrid":
        ds = datasets_circulation_models["ds_copernicusmarine"].copy(deep=True)
        W = 0.5 * ds["uo"]
        kwargs = dict(fields={"U": ds["uo"], "V": ds["vo"], "W": W})
    else:
        U, V, W, coords = (
            parcels.tutorial.open_dataset(f"NemoNorthSeaORCA025-N006_data/{name}")
            for name in ("U", "V", "W", "mesh_mask")
        )
        W = W["wo"].load()
        kwargs = dict(fields={"U": U["uo"], "V": V["vo"], "W": W}, coords=coords)
    W_before = W.copy(deep=True)

    getattr(convert, converter)(**kwargs)

    xr.testing.assert_identical(W, W_before)


@pytest.mark.parametrize(
    "standard_name, positive, expected",
    [
        ("upward_sea_water_velocity", "down", [-1.0, 2.0]),
        ("upward_sea_water_velocity", "up", [1.0, -2.0]),
        ("downward_sea_water_velocity", "up", [-1.0, 2.0]),
        ("downward_sea_water_velocity", "down", [1.0, -2.0]),
        ("UPWARD_sea_water_velocity", "DOWN", [-1.0, 2.0]),
    ],
)
def test_maybe_flip_w_to_match_depth(standard_name, positive, expected, caplog):
    W = xr.DataArray([1.0, -2.0], dims="ZG", attrs={"standard_name": standard_name, "units": "m s-1"})
    ds = xr.Dataset({"W": W}, coords={"ZG": ("ZG", [0, 1], {"positive": positive})})
    original = W.copy(deep=True)

    result = convert._maybe_flip_w_to_positive_z_direction(ds)

    np.testing.assert_array_equal(result["W"].values, expected)
    assert result["W"].attrs == original.attrs
    xr.testing.assert_identical(W, original)
    assert not caplog.records


@pytest.mark.parametrize("standard_name", [None, "sea_water_velocity", "upward_and_downward_velocity"])
def test_maybe_flip_w_unknown_direction(standard_name, caplog):
    attrs = {} if standard_name is None else {"standard_name": standard_name}
    ds = xr.Dataset({"W": ("depth", [1.0, -2.0], attrs)}, coords={"depth": ("depth", [0, 1], {"positive": "down"})})

    result = convert._maybe_flip_w_to_positive_z_direction(ds)

    np.testing.assert_array_equal(result["W"].values, [1.0, -2.0])
    assert "Cannot determine the positive direction of W from its standard_name" in caplog.text


@pytest.mark.parametrize("positive", [None, "invalid"])
def test_maybe_flip_w_unknown_depth_direction(positive, caplog):
    attrs = {} if positive is None else {"positive": positive}
    ds = xr.Dataset(
        {"W": ("depth", [1.0, -2.0], {"standard_name": "upward_sea_water_velocity"})},
        coords={"depth": ("depth", [0, 1], attrs)},
    )

    result = convert._maybe_flip_w_to_positive_z_direction(ds)

    np.testing.assert_array_equal(result["W"].values, [1.0, -2.0])
    assert "positive direction of the ZG coordinate" in caplog.text


def test_maybe_flip_w_without_depth_or_w(caplog):
    ds = xr.Dataset({"W": ((), 1.0, {"standard_name": "upward_sea_water_velocity"})})
    result = convert._maybe_flip_w_to_positive_z_direction(ds)
    assert result["W"].item() == 1.0
    assert "positive direction of the ZG coordinate" in caplog.text

    caplog.clear()
    convert._maybe_flip_w_to_positive_z_direction(xr.Dataset())
    assert not caplog.records


@pytest.mark.parametrize("vertical_coord", ["ZG", "ZC"])
def test_maybe_flip_w_with_vertical_coordinate(vertical_coord):
    ds = xr.Dataset(
        {"W": ((vertical_coord,), [1.0, -2.0], {"standard_name": "upward_sea_water_velocity"})},
        coords={vertical_coord: (vertical_coord, [0.0, 1.0], {"positive": "down"})},
    )

    result = convert._maybe_flip_w_to_positive_z_direction(ds)

    np.testing.assert_array_equal(result["W"].values, [-1.0, 2.0])


def test_maybe_flip_w_uses_next_coordinate_when_positive_is_missing():
    ds = xr.Dataset(
        {"W": ("ZG", [1.0, -2.0], {"standard_name": "upward_sea_water_velocity"})},
        coords={"ZG": ("ZG", [0.0, 1.0]), "ZC": ("ZC", [0.5], {"positive": "down"})},
    )

    result = convert._maybe_flip_w_to_positive_z_direction(ds)

    np.testing.assert_array_equal(result["W"].values, [-1.0, 2.0])


@pytest.mark.parametrize("converter", ["nemo_to_sgrid", "copernicusmarine_to_sgrid"])
def test_convert_w_direction_matches_depth(converter):
    if converter == "nemo_to_sgrid":
        coords = xr.Dataset(
            {
                "glamf": (("y", "x"), np.zeros((2, 2))),
                "gphif": (("y", "x"), np.zeros((2, 2))),
            },
            coords={"depthw": ("depthw", [0.0, 1.0], {"positive": "down"})},
        )
        W = xr.DataArray(
            np.ones((2, 2, 2)), dims=("depthw", "y", "x"), attrs={"standard_name": "upward_sea_water_velocity"}
        )
        result = convert.nemo_to_sgrid(fields={"W": W}, coords=coords)
    else:
        W = xr.DataArray(
            np.ones((2, 2, 2)),
            dims=("depth", "latitude", "longitude"),
            coords={
                "depth": ("depth", [0.0, 1.0], {"axis": "Z", "positive": "down"}),
                "latitude": ("latitude", [0.0, 1.0], {"axis": "Y"}),
                "longitude": ("longitude", [0.0, 1.0], {"axis": "X"}),
            },
            attrs={"standard_name": "upward_sea_water_velocity"},
        )
        result = convert.copernicusmarine_to_sgrid(fields={"W": W})

    np.testing.assert_array_equal(result["W"].values, -np.ones((2, 2, 2)))
    np.testing.assert_array_equal(W.values, np.ones((2, 2, 2)))


def test_convert_raises_on_existing_grid_metadata():
    ds = datasets_circulation_models["ds_copernicusmarine"]
    coords = ds[["time", "depth", "latitude", "longitude"]]
    coords["some_grid"] = xr.DataArray(0, attrs={"cf_role": "grid_topology"})
    with pytest.raises(ValueError, match="Dataset already has SGRID metadata"):
        convert.copernicusmarine_to_sgrid(fields={"U": ds["uo"], "V": ds["vo"]}, coords=coords)


@pytest.mark.filterwarnings("ignore:The delft3d_to_sgrid function is experimental")
def test_convert_sets_only_conventions_global_attr():
    U = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/U")
    V = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/V")
    coords = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/mesh_mask")
    U.attrs["source"] = "NEMO"
    ds = convert.nemo_to_sgrid(fields=dict(U=U, V=V), coords=coords)
    assert ds.attrs == {"Conventions": "SGRID"}

    ds = open_remote_dataset("Delft3D_data/Rotterdam_tiny")
    ds_fset = convert.delft3d_to_sgrid(fields={"U": ds["VELU"], "V": ds["VELV"]}, coords=ds[["XZETA", "YZETA"]])
    assert ds_fset.attrs == {"Conventions": "SGRID"}


def test_convert_nemo_surface_adds_mockZ():
    U = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/U")
    V = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/V")
    coords = parcels.tutorial.open_dataset("NemoCurvilinear_data_zonal/mesh_mask")
    ds = convert.nemo_to_sgrid(fields=dict(U=U, V=V), coords=coords)

    fieldset = FieldSet.from_sgrid_conventions(ds)
    assert fieldset.U.data.dims[:2] == ("time", "mockZ")
    assert fieldset.V.data.dims[:2] == ("time", "mockZ")


def test_convert_nemo_edges():
    ds = parcels.tutorial.open_dataset("NemoNorthSeaORCA025-N006_data/mesh_mask")
    ds = convert.nemo_to_sgrid(fields={"e1u": ds["e1u"]}, coords=ds)
    fieldset = FieldSet.from_sgrid_conventions(ds)
    assert fieldset.e1u.data.dims[:2] == ("mockT", "mockZ")


def test_convert_dataset_field_without_matching_variable():
    ds = datasets_circulation_models["ds_copernicusmarine"]
    with pytest.raises(ValueError, match=r"fields\['U'\] is a Dataset without a variable named 'U'"):
        convert.copernicusmarine_to_sgrid(fields={"U": ds, "V": ds})


def test_convert_mom6():
    ds = datasets_circulation_models["ds_mom6"]
    ds = convert.mom6_to_sgrid(fields={"U": ds["uo"], "V": ds["vo"], "thetao": ds["thetao"]}, coords=ds)
    FieldSet.from_sgrid_conventions(ds)


def test_mom6_to_sgrid_cefi_example():
    U = parcels.tutorial.open_dataset("MOM6_example_data/U")["ssu"]
    V = parcels.tutorial.open_dataset("MOM6_example_data/V")["ssv"]
    coords = parcels.tutorial.open_dataset("MOM6_example_data/static")
    ds = convert.mom6_to_sgrid(fields={"U": U, "V": V}, coords=coords)

    # CEFI NEP output is symmetric: one more corner point than cell centres along each axis
    assert ds["grid"].attrs["face_dimensions"] == "xh:xq (padding:none) yh:yq (padding:none)"

    fieldset = FieldSet.from_sgrid_conventions(ds)
    lon = float(ds["lon"].mean())
    lat = float(ds["lat"].mean())
    pset = parcels.ParticleSet(fieldset, x=[lon], y=[lat])
    pset.execute(parcels.kernels.AdvectionRK4, runtime=np.timedelta64(1, "D"), dt=np.timedelta64(10, "m"))
    assert np.isfinite(pset.x).all() and np.isfinite(pset.y).all()


def _mom6_synthetic(nx=4, ny=3, symmetric=True):
    """Small MOM6-like C-grid: U on (yh, xq), V on (yq, xh), corners on (yq, xq)."""
    nxq = nx + 1 if symmetric else nx
    nyq = ny + 1 if symmetric else ny
    lon_c, lat_c = np.meshgrid(np.linspace(-130.0, -125.0, nxq), np.linspace(40.0, 45.0, nyq))
    time = np.array(["2022-01-01", "2022-01-02"], dtype="datetime64[ns]")
    coords = xr.Dataset(
        {
            "geolon_c": (("yq", "xq"), lon_c, {"units": "degree"}),
            "geolat_c": (("yq", "xq"), lat_c, {"units": "degree"}),
            "areacello": (("yh", "xh"), np.ones((ny, nx))),  # unused static variable, should be dropped
        }
    )
    U = xr.DataArray(np.full((2, ny, nxq), 0.1), dims=("time", "yh", "xq"), coords={"time": time}, name="ssu")
    V = xr.DataArray(np.full((2, nyq, nx), 0.1), dims=("time", "yq", "xh"), coords={"time": time}, name="ssv")
    return U, V, coords


@pytest.mark.parametrize("symmetric, padding", [(True, "none"), (False, "low")])
def test_mom6_to_sgrid(symmetric, padding):
    U, V, coords = _mom6_synthetic(symmetric=symmetric)
    ds = convert.mom6_to_sgrid(fields={"U": U, "V": V}, coords=coords)

    assert ds["grid"].attrs == {
        "cf_role": "grid_topology",
        "topology_dimension": 2,
        "node_dimensions": "xq yq",
        "face_dimensions": f"xh:xq (padding:{padding}) yh:yq (padding:{padding})",
        "node_coordinates": "lon lat",
        "vertical_dimensions": "z_i:z_l (padding:none)",
    }
    assert "areacello" not in ds

    meta = ds.sgrid.metadata
    assert {
        meta.get_value_by_id("node_dimension1"),  # X edge
        meta.get_value_by_id("face_dimension2"),  # Y center
    }.issubset(set(ds["U"].dims))
    assert {
        meta.get_value_by_id("face_dimension1"),  # X center
        meta.get_value_by_id("node_dimension2"),  # Y edge
    }.issubset(set(ds["V"].dims))

    FieldSet.from_sgrid_conventions(ds)


def test_mom6_to_sgrid_inconsistent_sizes():
    U, V, coords = _mom6_synthetic(symmetric=True)
    V = V.isel(xh=slice(0, -2))  # two fewer centres than corners along X
    with pytest.raises(ValueError, match="Unexpected MOM6 grid sizes"):
        convert.mom6_to_sgrid(fields={"U": U, "V": V}, coords=coords)


def test_mom6_to_sgrid_clip_ei():
    U = parcels.tutorial.open_dataset("MOM6_example_data/U")["ssu"]
    V = parcels.tutorial.open_dataset("MOM6_example_data/V")["ssv"]
    coords = parcels.tutorial.open_dataset("MOM6_example_data/static")
    ds = convert.mom6_to_sgrid(fields={"U": U, "V": V}, coords=coords)
    fieldset = FieldSet.from_sgrid_conventions(ds)

    X = coords.geolon.isel(xh=-1)
    Y = coords.geolat.isel(xh=-1)

    pset = parcels.ParticleSet(fieldset=fieldset, x=X, y=Y)

    pset.execute(
        [parcels.kernels.AdvectionRK2],
        runtime=np.timedelta64(12, "h"),
        dt=np.timedelta64(1, "h"),
    )


def test_normalize_fields_warns_about_other_variables(caplog):
    ds = xr.Dataset({"U": ("x", [1.0]), "V": ("x", [2.0])})

    result = convert._normalize_fields({"U": ds})

    xr.testing.assert_identical(result["U"], ds["U"])
    assert "other data variables are ignored for this entry: ['V']" in caplog.text


def test_mom5_to_sgrid():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    u, v, wt, temp = ds_mom5["u"], ds_mom5["v"], ds_mom5["wt"], ds_mom5["temp"]
    ds = convert.mom5_to_sgrid(fields={"U": u, "V": v, "W": wt, "T": temp})

    assert ds["grid"].attrs == {
        "cf_role": "grid_topology",
        "topology_dimension": 2,
        "node_dimensions": "xu_ocean yu_ocean",
        "face_dimensions": "xt_ocean:xu_ocean (padding:low) yt_ocean:yu_ocean (padding:low)",
        "vertical_dimensions": "st_ocean:ZG (padding:none)",
        "node_coordinates": "lon lat",
    }
    # the sea surface is added as the first vertical node, where W is zero
    np.testing.assert_array_equal(ds["ZG"].values, [0.0, 10.0, 30.0, 60.0])
    assert ds["ZG"].attrs["positive"] == "down"
    np.testing.assert_array_equal(ds["W"].isel(ZG=0).values, 0.0)
    # wt is positive upward, W is positive downward like depth
    np.testing.assert_allclose(ds["W"].isel(ZG=slice(1, None)).values, -wt.values)
    np.testing.assert_array_equal(ds["lon"].values, u["xu_ocean"].values)
    assert ds["lon"].attrs["units"] == "degrees"

    fieldset = FieldSet.from_sgrid_conventions(ds)
    assert isinstance(fieldset.UVW.interp_method, parcels.interpolators.BGrid_Velocity)
    assert isinstance(fieldset.UV.interp_method, parcels.interpolators.BGrid_Velocity)
    assert isinstance(fieldset.T.interp_method, parcels.interpolators.CGrid_Tracer)
    assert isinstance(fieldset.W.interp_method, parcels.interpolators.XLinear)


def test_mom5_to_sgrid_2d():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    u, v = ds_mom5["u"], ds_mom5["v"]
    ds = convert.mom5_to_sgrid(fields={"U": u.isel(st_ocean=0), "V": v.isel(st_ocean=0)})

    assert "vertical_dimensions" not in ds["grid"].attrs
    fieldset = FieldSet.from_sgrid_conventions(ds)

    # at the surface, U and V are only interpolated in the horizontal, as on an A-grid
    assert isinstance(fieldset.UV.interp_method, parcels.interpolators.XLinear_Velocity)
    pset = parcels.ParticleSet(fieldset, x=[-98.0], y=[-62.0])
    pset.execute(parcels.kernels.AdvectionRK2, runtime=np.timedelta64(1, "D"), dt=np.timedelta64(1, "h"))
    assert np.isfinite(pset.x).all() and np.isfinite(pset.y).all()
    assert pset.x[0] > -98.0


def test_mom5_to_sgrid_3d_needs_sw_ocean():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    u, v, wt = ds_mom5["u"], ds_mom5["v"], ds_mom5["wt"]
    with pytest.raises(ValueError, match="'sw_ocean' is missing"):
        convert.mom5_to_sgrid(fields={"U": u, "V": v})

    ds = convert.mom5_to_sgrid(fields={"U": u, "V": v}, coords=wt.to_dataset())
    np.testing.assert_array_equal(ds["ZG"].values, [0.0, 10.0, 30.0, 60.0])
    assert "W" not in ds
    fieldset = FieldSet.from_sgrid_conventions(ds)
    assert isinstance(fieldset.UV.interp_method, parcels.interpolators.BGrid_Velocity)


def test_mom5_to_sgrid_inconsistent_sizes():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    u, v, wt = ds_mom5["u"], ds_mom5["v"], ds_mom5["wt"]
    with pytest.raises(ValueError, match="Unexpected MOM5 grid sizes"):
        convert.mom5_to_sgrid(fields={"U": u, "V": v, "W": wt.isel(xt_ocean=slice(1, None))})


def test_mom5_to_sgrid_does_not_modify_input_w():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    u, v, wt = ds_mom5["u"], ds_mom5["v"], ds_mom5["wt"]
    wt_before = wt.copy(deep=True)
    convert.mom5_to_sgrid(fields={"U": u, "V": v, "W": wt})
    xr.testing.assert_identical(wt, wt_before)


def test_mom5_to_sgrid_sw_ocean_without_surface():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    wt = ds_mom5["wt"].assign_coords(sw_ocean=[0.0, 30.0, 60.0])
    with pytest.raises(ValueError, match="values <= 0"):
        convert.mom5_to_sgrid(fields={"U": ds_mom5["u"], "V": ds_mom5["v"], "W": wt})


def test_mom5_to_sgrid_checks_regular_grid():
    ds_mom5 = datasets_circulation_models["ds_MOM5"]
    lon_c, lat_c = xr.broadcast(ds_mom5["xu_ocean"], ds_mom5["yu_ocean"])
    grid = xr.Dataset({"geolon_c": lon_c.T, "geolat_c": lat_c.T})  # on (yu_ocean, xu_ocean)
    fields = {"U": ds_mom5["u"], "V": ds_mom5["v"], "W": ds_mom5["wt"]}

    convert.mom5_to_sgrid(fields=fields, coords=grid)  # regular grid
    convert.mom5_to_sgrid(fields={**fields, "U": ds_mom5["u"].assign_coords(grid)})  # corners on the field

    # e.g., the tripolar region of a global grid, in the last row
    lat_c_tripolar = grid["geolat_c"].where(grid["yu_ocean"] < -60.0, grid["geolat_c"] + 0.01 * grid["xu_ocean"])
    with pytest.raises(NotImplementedError, match="not a regular latitude-longitude grid"):
        convert.mom5_to_sgrid(fields=fields, coords=grid.assign(geolat_c=lat_c_tripolar))
    # only the rows of the fields are checked
    convert.mom5_to_sgrid(
        fields={
            n: da.isel(yu_ocean=slice(0, -1), yt_ocean=slice(0, -1), missing_dims="ignore") for n, da in fields.items()
        },
        coords=grid.assign(geolat_c=lat_c_tripolar),
    )
