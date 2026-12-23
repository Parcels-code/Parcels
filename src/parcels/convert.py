"""
This module provides a series of functions to convert model outputs (which might be following
their own conventions) to metadata rich data (i.e., data following SGRID/UGRID as well as CF
conventions). Parcels needs this metadata rich data to discover grid geometries among other
things.

These functions use knowledge about the model to attach any missing metadata. The functions
emit verbose messaging so that the user is kept in the loop. The returned output is an
Xarray dataset so that users can further provide any missing metadata that was unable to
be determined before they pass it to the FieldSet constructor.
"""

from __future__ import annotations

import dataclasses
import enum
import re
import typing
import warnings
from typing import cast

import numpy as np
import scipy
import scipy.io
import xarray as xr

import parcels._sgrid as sgrid
from parcels._logger import logger

T_Dataset = typing.TypeVar("T_Dataset", bound=xr.Dataset)

if typing.TYPE_CHECKING:
    import uxarray as ux

    from parcels._typing import XgcmAxisDirection


class _Status(enum.Enum):
    REQUIRED = enum.auto()
    OPTIONAL = enum.auto()


@dataclasses.dataclass(frozen=True)
class _ModelConventions:
    """Names used in a model's output, and how they map onto the names Parcels expects."""

    # Coordinates to pick out of the user-provided ``coords`` dataset
    expected_coords: list[tuple[str, _Status]] = dataclasses.field(default_factory=list)

    # Renames for variables
    varnames_mapping: dict[str, str] = dataclasses.field(default_factory=dict)

    # CF axis of each dimension coordinate (set as its 'axis' attribute)
    axis_varnames: dict[str, XgcmAxisDirection] = dataclasses.field(default_factory=dict)


# ---------------------------------------------------------------------------
# Structured Grid general functions section
# ---------------------------------------------------------------------------


def _pick_expected_coords(coords: xr.Dataset, expected_coord_names: list[tuple[str, _Status]]) -> xr.Dataset:
    coords_to_use = {}
    for name, status in expected_coord_names:
        if name in coords:
            coords_to_use[name] = coords[name]
        else:
            if status == _Status.REQUIRED:
                raise ValueError(f"Expected coordinate '{name}' not found in provided coords dataset.")
    return xr.Dataset(coords_to_use)


def _maybe_rename_variables(ds: xr.Dataset, names_mapping: dict[str, str]) -> xr.Dataset:
    rename_dict = {old: new for old, new in names_mapping.items() if old in ds.variables}
    if rename_dict:
        ds = ds.rename(rename_dict)
    return ds


def _assign_dims_as_coords(ds: xr.Dataset, dimension_names: list[str]):
    for axis in dimension_names:
        if axis in ds.dims and axis not in ds.coords:
            ds = ds.assign_coords({axis: np.arange(ds.sizes[axis])})
    return ds


def _drop_unused_dimensions_and_coords(ds: xr.Dataset, dimension_and_coord_names: list[str]):
    for dim in ds.dims:
        if dim not in dimension_and_coord_names:
            dim = cast(str, dim)
            ds = ds.isel({dim: 0})
    for coord in ds.coords:
        coord = cast(str, coord)
        if coord not in dimension_and_coord_names:
            ds = ds.drop_vars(coord, errors="ignore")
    return ds


def _set_coords(ds: xr.Dataset, dimension_names):
    for varname in dimension_names:
        if varname in ds and varname not in ds.coords:
            ds = ds.set_coords([varname])
    return ds


def _set_axis_attrs(ds: xr.Dataset, dim_axis: dict[str, XgcmAxisDirection]):
    for dim, axis in dim_axis.items():
        if dim in ds:
            ds[dim].attrs["axis"] = axis
    return ds


def _normalize_fields(fields: dict[str, xr.Dataset | xr.DataArray]) -> dict[str, xr.DataArray]:
    """Return each field as a DataArray named after its key in ``fields``."""
    normalized = {}
    for name, field in fields.items():
        if isinstance(field, xr.Dataset):
            # Convenience for model output with one dataset per grid (e.g., NEMO's U and V files) where the
            # variable already has the Parcels name: {"U": ds_u} selects ds_u["U"]. Other variables are dropped.
            if name not in field.data_vars:
                raise ValueError(
                    f"fields[{name!r}] is a Dataset without a variable named {name!r} (it has variables "
                    f"{list(field.data_vars)}). Either rename the variable in the Dataset to {name!r}, or pass "
                    f"the DataArray instead (e.g., fields={{{name!r}: ds['<variable name>']}})."
                )
            normalized[name] = field[name]
            ignored = [var for var in field.data_vars if var != name]
            if ignored:
                logger.warning(
                    f"fields[{name!r}] selects only {name!r} from the Dataset; "
                    f"other data variables are ignored for this entry: {ignored}."
                )
        else:
            normalized[name] = field.rename(name)
    return normalized


def _maybe_flip_w_to_positive_z_direction(ds: T_Dataset) -> T_Dataset:
    """Negate W when its standard name and the ZG coordinate have opposite positive directions."""
    if "W" not in ds.data_vars:
        return ds

    positive = None
    for name in ("ZG", "ZC"):
        if name in ds and "positive" in ds[name].attrs:
            positive = ds[name].attrs["positive"]
            break
    positive = positive.lower() if isinstance(positive, str) else None

    standard_name = ds["W"].attrs.get("standard_name", "")
    standard_name = standard_name.lower() if isinstance(standard_name, str) else ""
    upward = "upward" in standard_name
    downward = "downward" in standard_name
    if (upward == downward) and (positive not in ["up"]):
        logger.warning(
            "Cannot determine the positive direction of W from its standard_name. "
            "Since the positive direction of the ZG coordinate is not 'up', it could be that W is in the opposite direction as expected. "
            "Be careful to confirm that positive W is in the same direction as positive ZG."
        )
        return ds

    if positive not in ("up", "down"):
        logger.warning(
            "Cannot determine the positive direction of the ZG coordinate from its positive attribute. "
            "Be careful to confirm that positive W is in the same direction as positive ZG."
        )
        return ds

    if (upward and positive == "down") or (downward and positive == "up"):
        ds["W"] = ds["W"].copy(data=-ds["W"].data)  # new array, so that the caller's data is left untouched
    return ds


# ---------------------------------------------------------------------------
# NEMO convert section
# ---------------------------------------------------------------------------

_NEMO = _ModelConventions(
    expected_coords=[
        ("glamf", _Status.REQUIRED),
        ("gphif", _Status.REQUIRED),
        ("depthw", _Status.OPTIONAL),
    ],
    varnames_mapping={
        "time_counter": "time",
        "depthw": "ZG",
        "deptht": "ZC",
        "uo": "U",
        "vo": "V",
        "wo": "W",
    },
    axis_varnames={
        "x": "X",
        "x_center": "X",
        "y": "Y",
        "y_center": "Y",
        "ZG": "Z",
        "ZC": "Z",
        "time": "T",
    },
)

# Dimensions and coordinates kept in the NEMO output (others are dropped)
_NEMO_DIMENSION_COORD_NAMES: list[str] = [
    "time",
    "x",
    "x_center",
    "y",
    "y_center",
    "ZG",
    "ZC",
    "glamf",
    "gphif",
]

# NEMO uses a separate depth dimension per grid (T, U, V and W points)
_NEMO_DEPTH_DIM_RENAMES: dict[str, str] = {
    "depthu": "ZC",
    "depthv": "ZC",
    "deptht": "ZC",
    "depthw": "ZG",
}


def _rename_nemo_depth_dims(ds: xr.Dataset) -> xr.Dataset:
    for var in ds.data_vars:
        for old_depth, target in _NEMO_DEPTH_DIM_RENAMES.items():
            if old_depth in ds[var].dims:
                ds[var] = ds[var].rename({old_depth: target})
    if "ZC" in ds.dims and "ZG" not in ds.dims:
        raise ValueError(
            "The fields have a vertical dimension (depthu, depthv or deptht), but 'depthw' is missing. "
            "The z levels of the W points are needed for the vertical grid. Either pass the W field "
            "(e.g., fields={..., 'W': ds_w['wo']}) or add 'depthw' from the W files to coords."
        )
    return ds


def nemo_to_sgrid(*, fields: dict[str, xr.Dataset | xr.DataArray], coords: xr.Dataset):
    """Create an sgrid-compliant xarray.Dataset from a dataset of NEMO netcdf files.

    Parameters
    ----------
    fields : dict[str, xr.Dataset | xr.DataArray]
        Dictionary mapping Parcels field names (e.g., "U", "V") to xarray.DataArray objects as obtained from a
        set of NEMO netcdf files, e.g. ``{"U": ds["uo"]}``. An xarray.Dataset can be given instead of a
        DataArray if it contains a variable with the field name, which is then used (e.g., ``{"U": ds_u}`` uses
        ``ds_u["U"]``).
    coords : xarray.Dataset
        xarray.Dataset containing coordinate variables (e.g., the NEMO mesh mask). Must contain
        ``glamf`` and ``gphif``, and can optionally contain ``depthw``.

    Returns
    -------
    xarray.Dataset
        Dataset object following SGRID conventions to be (optionally) modified and passed to a FieldSet constructor.

    Notes
    -----
    The NEMO model (https://nemo-ocean.eu/) is used by a variety of oceanographic institutions around the world.
    Output from these models may differ subtly in terms of variable names and metadata conventions.
    This function attempts to standardize these differences to create a Parcels FieldSet.
    W is negated when its ``standard_name`` indicates a direction opposite to the ``positive`` attribute of depth.
    If you encounter issues with your specific NEMO dataset, please open an issue on the Parcels GitHub repository with details about your dataset.

    """
    coords = _pick_expected_coords(coords, _NEMO.expected_coords)
    field_das = _normalize_fields(fields)

    for name, field_da in field_das.items():
        match name:
            case "U":
                field_da = field_da.rename({"y": "y_center"})
            case "V":
                field_da = field_da.rename({"x": "x_center"})
            case _:
                pass
        field_da = field_da.reset_coords(drop=True)
        field_das[name] = field_da

    if "time" in coords.dims:
        if coords.sizes["time"] != 1:
            raise ValueError("Time dimension in coords must be length 1 (i.e., no time-varying grid).")
        coords = coords.isel(time=0).drop_vars("time")

    ds = xr.merge(list(field_das.values()) + [coords], join="exact", compat="override")
    ds.attrs.clear()  # Clear global attributes from the merging

    ds = _maybe_rename_variables(ds, _NEMO.varnames_mapping)
    ds = _rename_nemo_depth_dims(ds)
    ds = _drop_unused_dimensions_and_coords(ds, _NEMO_DIMENSION_COORD_NAMES)
    ds = _assign_dims_as_coords(ds, _NEMO_DIMENSION_COORD_NAMES)
    ds = _set_coords(ds, _NEMO_DIMENSION_COORD_NAMES)
    ds = _set_axis_attrs(ds, _NEMO.axis_varnames)

    expected_axes = set("XY")
    if missing_axes := (expected_axes - set(ds.cf.axes)):
        raise ValueError(
            f"Dataset missing CF compliant metadata for axes "
            f"{missing_axes}. Expected 'axis' attribute to be set "
            f"on all dimension axes {expected_axes}. "
            "HINT: Add xarray metadata attribute 'axis' to dimension - e.g., ds['lat'].attrs['axis'] = 'Y'"
        )

    if "W" in ds.data_vars and "standard_name" not in ds["W"].attrs:
        # NEMO's vertical velocity is positive upward but its output often lacks a standard_name
        ds["W"].attrs = {**ds["W"].attrs, "standard_name": "upward_sea_water_velocity"}
    ds = _maybe_flip_w_to_positive_z_direction(ds)

    ds = sgrid._attach_sgrid_metadata(
        ds,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("x", "y"),
            node_coordinates=("glamf", "gphif"),
            face_dimensions=(
                sgrid.FaceNodePadding("x_center", "x", sgrid.Padding.LOW),
                sgrid.FaceNodePadding("y_center", "y", sgrid.Padding.LOW),
            ),
            vertical_dimensions=(sgrid.FaceNodePadding("ZC", "ZG", sgrid.Padding.HIGH),),
        ),
    )

    # NEMO models are always in degrees
    ds["glamf"].attrs["units"] = "degrees"
    ds["gphif"].attrs["units"] = "degrees"

    # Update to use lon and lat for internal naming
    ds = ds.sgrid.rename({"gphif": "lat", "glamf": "lon"})
    return ds


# ---------------------------------------------------------------------------
# MOM6 convert section
# ---------------------------------------------------------------------------

_MOM6 = _ModelConventions(
    expected_coords=[
        ("lon", _Status.REQUIRED),
        ("lat", _Status.REQUIRED),
    ],
    varnames_mapping={
        "geolonb": "lon",
        "geolatb": "lat",
        "geolon_c": "lon",
        "geolat_c": "lat",
    },
    axis_varnames={
        "xq": "X",
        "xh": "X",
        "yq": "Y",
        "yh": "Y",
        "time": "T",
    },
)

# Dimensions and coordinates kept in the MOM6 output (others are dropped)
_MOM6_DIMENSION_COORD_NAMES: list[str] = [
    "xq",
    "yq",
    "time",
    "xh",
    "yh",
    "lon",
    "lat",
]


def mom6_to_sgrid(*, fields: dict[str, xr.Dataset | xr.DataArray], coords: xr.Dataset) -> xr.Dataset:
    """Create an sgrid-compliant xarray.Dataset from a dataset of MOM6 netcdf files.

    Parameters
    ----------
    fields : dict[str, xr.Dataset | xr.DataArray]
        Dictionary mapping Parcels field names (e.g., "U", "V") to xarray.DataArray objects as obtained from a
        set of MOM6 netcdf files, e.g. ``{"U": ds["ssu"], "V": ds["ssv"]}``. An xarray.Dataset can be given
        instead of a DataArray if it contains a variable with the field name, which is then used (e.g.,
        ``{"U": ds_u}`` uses ``ds_u["U"]``). U must be on ``(yh, xq)`` and V on ``(yq, xh)``. The time
        coordinate must be in ascending order.
    coords : xarray.Dataset
        MOM6 static grid dataset (e.g. ``ocean_static.nc``) containing ``geolon_c`` and ``geolat_c``
        on ``(yq, xq)``.

    Returns
    -------
    xarray.Dataset
        Dataset object following SGRID conventions to be (optionally) modified and passed to a FieldSet constructor.

    Notes
    -----
    MOM6 (https://github.com/mom-ocean/MOM6) uses a curvilinear Arakawa C-grid. The grid geometry is defined
    by the corner points ``geolon_c`` and ``geolat_c``.

    MOM6 output can be written in symmetric or non-symmetric layout. In symmetric output (required for
    regional configurations), each axis has one more corner point than cell centres
    (``len(xq) == len(xh) + 1``); in non-symmetric output they have the same length. The layout is
    detected from the grid sizes. When subsetting symmetric output, keep one more corner point than
    centre points along each axis.

    Currently only 2D (surface) velocity fields are supported.
    """
    coords = _maybe_rename_variables(coords, _MOM6.varnames_mapping)
    coords = _pick_expected_coords(coords, _MOM6.expected_coords)
    field_das = {name: da.reset_coords(drop=True) for name, da in _normalize_fields(fields).items()}

    ds = xr.merge(list(field_das.values()) + [coords])
    ds.attrs.clear()  # Clear global attributes from the merging

    ds = _drop_unused_dimensions_and_coords(ds, _MOM6_DIMENSION_COORD_NAMES)
    ds = _assign_dims_as_coords(ds, _MOM6_DIMENSION_COORD_NAMES)
    ds = _set_coords(ds, _MOM6_DIMENSION_COORD_NAMES)
    ds = _set_axis_attrs(ds, _MOM6.axis_varnames)
    ds = _maybe_flip_w_to_positive_z_direction(ds)

    for node, face in [("xq", "xh"), ("yq", "yh")]:
        if ds.sizes[node] - ds.sizes[face] not in (0, 1):
            raise ValueError(
                f"Unexpected MOM6 grid sizes: {node}={ds.sizes[node]}, {face}={ds.sizes[face]}. "
                "Expected symmetric (node = face + 1) or non-symmetric (node = face) layout."
            )

    # Symmetric layout (one more corner than centre) -> padding "none"; non-symmetric (equal sizes) -> "low"
    pad_x = sgrid.Padding.NONE if ds.sizes["xq"] == ds.sizes["xh"] + 1 else sgrid.Padding.LOW
    pad_y = sgrid.Padding.NONE if ds.sizes["yq"] == ds.sizes["yh"] + 1 else sgrid.Padding.LOW

    ds = sgrid._attach_sgrid_metadata(
        ds,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("xq", "yq"),
            node_coordinates=("lon", "lat"),
            face_dimensions=(
                sgrid.FaceNodePadding("xh", "xq", pad_x),
                sgrid.FaceNodePadding("yh", "yq", pad_y),
            ),
            vertical_dimensions=(sgrid.FaceNodePadding("z_i", "z_l", sgrid.Padding.NONE),),
        ),
    )
    return ds


# ---------------------------------------------------------------------------
# MOM5 convert section
# ---------------------------------------------------------------------------
_MOM5 = _ModelConventions(
    axis_varnames={
        "xu_ocean": "X",
        "xt_ocean": "X",
        "yu_ocean": "Y",
        "yt_ocean": "Y",
        "ZG": "Z",
        "st_ocean": "Z",
        "time": "T",
    },
)

# Dimensions and coordinates kept in the MOM5 output (others are dropped)
_MOM5_DIMENSION_COORD_NAMES: list[str] = [
    "time",
    "xu_ocean",
    "yu_ocean",
    "xt_ocean",
    "yt_ocean",
    "st_ocean",
    "ZG",
]


def _add_mom5_surface_node(
    field_das: dict[str, xr.DataArray], coords: xr.Dataset | None
) -> tuple[dict[str, xr.DataArray], xr.DataArray | None]:
    """Make the vertical nodes of MOM5 output: the sea surface followed by the bottoms of the cells (``sw_ocean``).

    MOM5 saves the vertical velocity ``wt`` at the bottom of each tracer cell (``sw_ocean``), so the top of the
    first cell (the sea surface) is not in the output. Parcels needs it as the first vertical node to find particles
    in the top half of the first cell. The vertical velocity there is zero. Fields on ``sw_ocean`` get a zero
    added at the surface, and ``sw_ocean`` is renamed to ``ZG``.
    """
    sources = list(field_das.values()) + ([coords] if coords is not None else [])
    sw_ocean = next((source["sw_ocean"] for source in sources if "sw_ocean" in source.coords), None)
    if sw_ocean is None:
        return field_das, None
    if (sw_ocean <= 0).any():
        raise ValueError(
            "Expected 'sw_ocean' to be the depths of the bottoms of the cells, which are all positive, but it has "
            f"values <= 0: {sw_ocean.values[sw_ocean.values <= 0]}. The sea surface (depth 0) is added by Parcels."
        )

    depth = xr.DataArray(
        np.concatenate([[0.0], sw_ocean.values]),
        dims="ZG",
        attrs={"units": sw_ocean.attrs.get("units", "m"), "positive": "down"},
    )
    for name, field_da in field_das.items():
        if "sw_ocean" in field_da.dims:
            field_da = field_da.pad(sw_ocean=(1, 0), constant_values=0.0).drop_vars("sw_ocean")
            field_das[name] = field_da.rename(sw_ocean="ZG").assign_coords(ZG=depth)
    return field_das, depth


def _assert_mom5_grid_is_regular(field_das: dict[str, xr.DataArray], coords: xr.Dataset | None) -> None:
    """Raise a NotImplementedError if the corners of the cells are not on a regular latitude-longitude grid.

    Parcels uses the one-dimensional ``xu_ocean`` and ``yu_ocean`` as the longitudes and latitudes of the corners. On a
    regular grid, these are the same as the two-dimensional ``geolon_c`` and ``geolat_c``, but not, e.g., in the
    tripolar region of a global grid. ``geolon_c`` and ``geolat_c`` are taken from the fields or from ``coords``, and
    only the rows (``yu_ocean``) of the fields are checked. Without ``geolon_c`` and ``geolat_c``, nothing is checked.
    """
    sources = [*field_das.values(), *([coords] if coords is not None else [])]
    source = next(
        (src for src in sources if {"geolon_c", "geolat_c"} <= set(src.coords) | set(getattr(src, "data_vars", ()))),
        None,
    )
    yu_ocean = [da["yu_ocean"] for da in field_das.values() if "yu_ocean" in da.dims]
    if source is None or not yu_ocean:
        return

    lon_c, lat_c = source["geolon_c"], source["geolat_c"]
    if not {"xu_ocean", "yu_ocean"} <= set(lat_c.dims) or not {"xu_ocean", "yu_ocean"} <= set(lon_c.dims):
        raise ValueError(
            f"Expected geolon_c and geolat_c on (yu_ocean, xu_ocean), but they are on {lon_c.dims} and {lat_c.dims}."
        )
    rows = slice(min(float(y.min()) for y in yu_ocean), max(float(y.max()) for y in yu_ocean))
    lon_c, lat_c = lon_c.sel(yu_ocean=rows), lat_c.sel(yu_ocean=rows)
    dlon = abs((lon_c - lon_c["xu_ocean"] + 180) % 360 - 180).max()  # NaNs (e.g., land-masked tiles) are skipped
    dlat = abs(lat_c - lat_c["yu_ocean"]).max()
    max_difference = max(float(dlon), float(dlat))
    if max_difference > 1e-3:
        raise NotImplementedError(
            f"The corners of the cells (geolon_c, geolat_c) differ from xu_ocean and yu_ocean by up to "
            f"{max_difference:.3g} degrees in the rows of the fields, so the grid is not a regular latitude-longitude "
            "grid there (e.g., in the tripolar region of a global grid). This isn't supported yet. Select a region "
            "where the grid is regular."
        )


def mom5_to_sgrid(*, fields: dict[str, xr.Dataset | xr.DataArray], coords: xr.Dataset | None = None) -> xr.Dataset:
    """Create an sgrid-compliant xarray.Dataset from a dataset of MOM5 netcdf files.

    Parameters
    ----------
    fields : dict[str, xr.Dataset | xr.DataArray]
        Dictionary mapping Parcels field names (e.g., "U", "V") to xarray.DataArray objects as obtained from a
        set of MOM5 netcdf files, e.g. ``{"U": ds["u"], "V": ds["v"], "W": ds["wt"], "T": ds["temp"]}``. An
        xarray.Dataset can be given instead of a DataArray if it contains a variable with the field name, which
        is then used (e.g., ``{"U": ds_u}`` uses ``ds_u["U"]``). U and V must be on ``(yu_ocean, xu_ocean)``,
        W on ``(sw_ocean, yt_ocean, xt_ocean)``, and tracers on ``(yt_ocean, xt_ocean)``.
    coords : xarray.Dataset, optional
        xarray.Dataset with the ``sw_ocean`` coordinate (the depths of the bottoms of the cells), which is only needed
        for 3D fields without W, since W already has ``sw_ocean``. It can also contain the corners of the cells
        (``geolon_c`` and ``geolat_c`` on ``(yu_ocean, xu_ocean)``, e.g., from MOM5's ``ocean_grid.nc``), which are
        used to check that the grid is a regular latitude-longitude grid.

    Returns
    -------
    xarray.Dataset
        Dataset object following SGRID conventions to be (optionally) modified and passed to a FieldSet constructor.

    Notes
    -----
    MOM5 (https://github.com/mom-ocean/MOM5) uses an Arakawa B-grid. U and V are on the corners of the tracer
    cells, at (``xu_ocean``, ``yu_ocean``), and tracer cell ``i`` lies between corners ``i-1`` and ``i``.
    Vertically, U, V and the tracers are at the centres of the cells (``st_ocean``), and W is at the
    bottoms of the cells (``sw_ocean``). The sea surface, where W is zero, is added as the first vertical node,
    so the ``depth`` of the vertical nodes is ``[0, *sw_ocean]``.

    The velocities on a B-grid need the :class:`parcels.interpolators.BGrid_Velocity` interpolator, which
    :meth:`parcels.FieldSet.from_sgrid_conventions` uses by default for this dataset. Tracers, which are at the
    centres of the cells as on a C-grid, use :class:`parcels.interpolators.CGrid_Tracer` by default.

    The node coordinates are the one-dimensional ``xu_ocean`` and ``yu_ocean``, so the grid must be a regular
    latitude-longitude grid. This is not the case, e.g., in the tripolar region of a global grid, where ``xu_ocean``
    and ``yu_ocean`` are not the actual longitudes and latitudes, and U and V are not eastward and northward. If the
    corners of the cells (``geolon_c`` and ``geolat_c``) are given, on the fields or in ``coords``, this is checked,
    and a NotImplementedError is raised if the grid is not regular in the rows of the fields.

    MOM5 output does not have a periodic halo. For a global domain, you can add one (e.g., with
    ``xarray.Dataset.pad(..., mode="wrap")`` along ``xu_ocean`` and ``xt_ocean``, shifting the longitudes of the
    halo by 360 degrees) and a kernel that moves particles across the periodic boundary.

    The vertical velocity of MOM5 (``wt``) is positive upward, so W is automatically negated, since depth is positive downward.
    """
    field_das = _normalize_fields(fields)
    _assert_mom5_grid_is_regular(field_das, coords)
    field_das = {name: da.reset_coords(drop=True) for name, da in field_das.items()}
    field_das, depth = _add_mom5_surface_node(field_das, coords)

    if any("st_ocean" in da.dims for da in field_das.values()) and depth is None:
        raise ValueError(
            "The fields have a vertical dimension (st_ocean), but 'sw_ocean' is missing. The depths of the bottoms of "
            "the cells are needed for the vertical grid. Either pass the W field (e.g., fields={..., 'W': ds['wt']}) "
            "or pass a dataset with 'sw_ocean' as coords (e.g., coords=ds_wt)."
        )

    ds = xr.merge(list(field_das.values()), join="exact", compat="override")
    if depth is not None and "ZG" not in ds.dims:
        ds = ds.assign_coords(ZG=depth)
    ds.attrs.clear()  # Clear global attributes from the merging

    for face, node in [("xt_ocean", "xu_ocean"), ("yt_ocean", "yu_ocean"), ("st_ocean", "ZG")]:
        expected_face_size = ds.sizes.get(node, 0) - 1 if face == "st_ocean" else ds.sizes.get(node, 0)
        if face in ds.dims and node in ds.dims and ds.sizes[face] != expected_face_size:
            raise ValueError(
                f"Unexpected MOM5 grid sizes: {face}={ds.sizes[face]}, {node}={ds.sizes[node]}. "
                "When subsetting MOM5 output, select the same indices along the t-cell and u-cell dimensions "
                "(e.g., xt_ocean and xu_ocean) and all the depths."
            )

    if "xu_ocean" not in ds.dims or "yu_ocean" not in ds.dims:
        raise ValueError(
            "The MOM5 output needs the dimensions 'xu_ocean' and 'yu_ocean' (the corners of the cells). "
            "Pass U and V (e.g., fields={'U': ds['u'], 'V': ds['v']})."
        )

    ds = _drop_unused_dimensions_and_coords(ds, _MOM5_DIMENSION_COORD_NAMES)
    ds = _set_axis_attrs(ds, _MOM5.axis_varnames)

    if "W" in ds.data_vars and "standard_name" not in ds["W"].attrs:
        # MOM5's vertical velocity (wt) is positive upward, but its output lacks a standard_name
        ds["W"].attrs = {**ds["W"].attrs, "standard_name": "upward_sea_water_velocity"}
    ds = _maybe_flip_w_to_positive_z_direction(ds)

    ds = ds.assign_coords(
        lon=("xu_ocean", ds["xu_ocean"].values, {"units": "degrees"}),
        lat=("yu_ocean", ds["yu_ocean"].values, {"units": "degrees"}),
    )

    vertical_dimensions = None
    if "ZG" in ds.dims:
        vertical_dimensions = (sgrid.FaceNodePadding("st_ocean", "ZG", sgrid.Padding.NONE),)

    ds = sgrid._attach_sgrid_metadata(
        ds,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("xu_ocean", "yu_ocean"),
            node_coordinates=("lon", "lat"),
            face_dimensions=(
                sgrid.FaceNodePadding("xt_ocean", "xu_ocean", sgrid.Padding.LOW),
                sgrid.FaceNodePadding("yt_ocean", "yu_ocean", sgrid.Padding.LOW),
            ),
            vertical_dimensions=vertical_dimensions,
        ),
    )
    return ds


# ---------------------------------------------------------------------------
# MITgcm convert section
# ---------------------------------------------------------------------------
_MITGCM = _ModelConventions(
    expected_coords=[(name, _Status.REQUIRED) for name in ["XG", "XC", "YG", "YC", "ZG", "ZC"]],
    varnames_mapping={
        "X": "XC",
        "Xp1": "XG",
        "Yp1": "YG",
        "Y": "YC",
        "Zl": "ZG",
        "Z": "ZC",
    },
    axis_varnames={
        "XC": "X",
        "XG": "X",
        "Xp1": "X",
        "lon": "X",
        "YC": "Y",
        "YG": "Y",
        "Yp1": "Y",
        "lat": "Y",
        "Zu": "Z",
        "Zl": "Z",
        "Zp1": "Z",
        "time": "T",
        "T": "T",
    },
)


def _maybe_swap_z_direction(ds: xr.Dataset) -> xr.Dataset:
    if ds["ZG"].size > 1:
        if ds["ZG"][0] > ds["ZG"][-1]:
            logger.info(
                "ZG dimension appears to be decreasing upward (i.e., from positive to negative values). Swapping ZG dimension to be increasing upward for Parcels simulation."
            )
            ds = ds.reindex(ZG=ds["ZG"][::-1])
        if "ZC" in ds and ds["ZC"].size > 1:
            if ds["ZC"][0] > ds["ZC"][-1]:
                ds = ds.reindex(ZC=ds["ZC"][::-1])
    return ds


def mitgcm_to_sgrid(*, fields: dict[str, xr.Dataset | xr.DataArray], coords: xr.Dataset) -> xr.Dataset:
    """Create an sgrid-compliant xarray.Dataset from a dataset of MITgcm netcdf files.

    Parameters
    ----------
    fields : dict[str, xr.Dataset | xr.DataArray]
        Dictionary mapping Parcels field names (e.g., "U", "V") to xarray.DataArray objects as obtained from a
        set of MITgcm netcdf files, e.g. ``{"U": ds["UVEL"]}``. An xarray.Dataset can be given instead of a
        DataArray if it contains a variable with the field name, which is then used (e.g., ``{"U": ds_u}`` uses
        ``ds_u["U"]``).
    coords : xarray.Dataset
        xarray.Dataset containing coordinate variables.

    Returns
    -------
    xarray.Dataset
        Dataset object following SGRID conventions to be (optionally) modified and passed to a FieldSet constructor.

    Notes
    -----
    See the MITgcm tutorial for more information on how to use MITgcm model outputs in Parcels

    """
    field_das = _normalize_fields(fields)

    ds = xr.merge(list(field_das.values()) + [coords], compat="override")
    ds.attrs.clear()  # Clear global attributes from the merging

    ds = _maybe_rename_variables(ds, _MITGCM.varnames_mapping)
    ds = _set_axis_attrs(ds, _MITGCM.axis_varnames)
    ds = _maybe_swap_z_direction(ds)
    ds = _maybe_flip_w_to_positive_z_direction(ds)

    pad_x = sgrid.Padding.NONE if ds.sizes["XC"] == ds.sizes["XG"] - 1 else sgrid.Padding.HIGH
    pad_y = sgrid.Padding.NONE if ds.sizes["YC"] == ds.sizes["YG"] - 1 else sgrid.Padding.HIGH
    vertical_dimensions = None
    if "ZC" in ds.dims and "ZG" in ds.dims:
        pad_z = sgrid.Padding.NONE if ds.sizes["ZC"] == ds.sizes["ZG"] - 1 else sgrid.Padding.HIGH
        vertical_dimensions = (sgrid.FaceNodePadding("ZC", "ZG", pad_z),)

    ds = sgrid._attach_sgrid_metadata(
        ds,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("XG", "YG"),
            node_coordinates=("XG", "YG"),
            face_dimensions=(
                sgrid.FaceNodePadding("XC", "XG", pad_x),
                sgrid.FaceNodePadding("YC", "YG", pad_y),
            ),
            vertical_dimensions=vertical_dimensions,
        ),
    )
    return ds


# ---------------------------------------------------------------------------
# CROCO convert section
# ---------------------------------------------------------------------------
_CROCO = _ModelConventions(
    expected_coords=[(name, _Status.REQUIRED) for name in ["x_rho", "y_rho", "s_w", "time"]]
    + [("z_w_psi", _Status.OPTIONAL)],
    varnames_mapping={
        "x_rho": "lon",
        "y_rho": "lat",
        "z_w_psi": "ZG",
    },
)


def _maybe_convert_time_from_float_to_timedelta(ds: xr.Dataset) -> xr.Dataset:
    if "time" in ds.coords:
        if np.issubdtype(ds["time"].data.dtype, np.floating):
            time_units = ds["time"].attrs.get("units", "").lower()
            if "hour" in time_units:
                factor = 3600.0 * 1e9
            elif "day" in time_units:
                factor = 86400.0 * 1e9
            elif "minute" in time_units:
                factor = 60.0 * 1e9
            else:
                # default to seconds if unspecified
                factor = 1.0 * 1e9

            ns_int = np.rint(ds["time"].values * factor).astype("int64")
            try:
                ds["time"] = ns_int.astype("timedelta64[ns]")
                logger.info("Converted time coordinate from float to timedelta based on units.")
            except Exception as e:
                logger.warning(f"Failed to convert time coordinate to timedelta: {e}")
    return ds


def croco_to_sgrid(*, fields: dict[str, xr.Dataset | xr.DataArray], coords: xr.Dataset) -> xr.Dataset:
    """Create an sgrid-compliant xarray.Dataset from a dataset of CROCO netcdf files.

    Parameters
    ----------
    fields : dict[str, xr.Dataset | xr.DataArray]
        Dictionary mapping Parcels field names (e.g., "U", "V") to xarray.DataArray objects as obtained from a
        set of Croco netcdf files, e.g. ``{"U": ds["u"]}``. An xarray.Dataset can be given instead of a
        DataArray if it contains a variable with the field name, which is then used (e.g., ``{"U": ds_u}`` uses
        ``ds_u["U"]``).
    coords : xarray.Dataset
        xarray.Dataset containing coordinate variables.

    Returns
    -------
    xarray.Dataset
        Dataset object following SGRID conventions to be (optionally) modified and passed to a FieldSet constructor.

    Notes
    -----
    See the CROCO 3D tutorial for more information on how to use CROCO model outputs in Parcels

    """
    field_das = _normalize_fields(fields)

    coords = _pick_expected_coords(coords, _CROCO.expected_coords)

    ds = xr.merge(list(field_das.values()) + [coords])
    ds.attrs.clear()  # Clear global attributes from the merging

    ds = _maybe_rename_variables(ds, _CROCO.varnames_mapping)
    ds = _maybe_convert_time_from_float_to_timedelta(ds)
    ds = _maybe_flip_w_to_positive_z_direction(ds)

    ds = sgrid._attach_sgrid_metadata(
        ds,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("xi_rho", "eta_rho"),
            node_coordinates=("lon", "lat"),
            face_dimensions=(
                sgrid.FaceNodePadding("xi_u", "xi_rho", sgrid.Padding.NONE),
                sgrid.FaceNodePadding("eta_v", "eta_rho", sgrid.Padding.NONE),
            ),
            vertical_dimensions=(sgrid.FaceNodePadding("s_rho", "s_w", sgrid.Padding.NONE),),
        ),
    )
    return ds


# ---------------------------------------------------------------------------
# Copernicus Marine convert section
# ---------------------------------------------------------------------------

_COPERNICUS_MARINE = _ModelConventions(
    varnames_mapping={"depth": "ZG", "elevation": "ZG", "longitude": "lon", "latitude": "lat"},
    axis_varnames={
        "lon": "X",
        "lat": "Y",
        "ZG": "Z",
        "time": "T",
    },
)


def copernicusmarine_to_sgrid(
    *, fields: dict[str, xr.Dataset | xr.DataArray], coords: xr.Dataset | None = None
) -> xr.Dataset:
    """Create an sgrid-compliant xarray.Dataset from a dataset of Copernicus Marine netcdf files.

    Parameters
    ----------
    fields : dict[str, xr.Dataset | xr.DataArray]
        Dictionary mapping Parcels field names (e.g., "U", "V") to xarray.DataArray objects as obtained from a
        set of Copernicus Marine netcdf files, e.g. ``{"U": ds["uo"]}``. An xarray.Dataset can be given instead of a
        DataArray if it contains a variable with the field name, which is then used (e.g., ``{"U": ds_u}`` uses
        ``ds_u["U"]``).
    coords : xarray.Dataset, optional
        xarray.Dataset containing coordinate variables. By default these are time, depth, latitude, longitude

    Returns
    -------
    xarray.Dataset
        Dataset object following SGRID conventions to be (optionally) modified and passed to a FieldSet constructor.

    Notes
    -----
    See https://help.marine.copernicus.eu/en/collections/9080063-copernicus-marine-toolbox for more information on the copernicusmarine toolbox.
    The toolbox to ingest data from most of the products on the Copernicus Marine Service (https://data.marine.copernicus.eu/products) into an xarray.Dataset.
    You can use indexing and slicing to select a subset of the data before passing it to this function.
    W is negated when its ``standard_name`` indicates a direction opposite to the ``positive`` attribute of depth.
    A warning is logged if either direction cannot be determined.

    """
    field_das = _normalize_fields(fields)

    ds = xr.merge(list(field_das.values()) + ([coords] if coords is not None else []))
    ds.attrs.clear()  # Clear global attributes from the merging

    ds = _maybe_rename_variables(ds, _COPERNICUS_MARINE.varnames_mapping)
    ds = _maybe_flip_w_to_positive_z_direction(ds)

    # use dummy *_center dimensions - this is A grid data (all defined on nodes)
    ds = sgrid._attach_sgrid_metadata(
        ds,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("lon", "lat"),
            node_coordinates=("lon", "lat"),
            face_dimensions=(
                sgrid.FaceNodePadding("x_center", "lon", sgrid.Padding.LOW),
                sgrid.FaceNodePadding("y_center", "lat", sgrid.Padding.LOW),
            ),
            vertical_dimensions=(sgrid.FaceNodePadding("ZC", "ZG", sgrid.Padding.LOW),),
        ),
    )

    return ds


# ---------------------------------------------------------------------------
# Delft3D convert section
# ---------------------------------------------------------------------------

_DELFT3D_X = _ModelConventions(
    expected_coords=[(name, _Status.REQUIRED) for name in ["XZETA", "YZETA"]],
    varnames_mapping={
        "XZETA": "lon",
        "YZETA": "lat",
        "SIGMA_C": "ZG",
        "TIME": "time",
    },
    axis_varnames={
        "M": "X",
        "N": "Y",
        "LAYER": "Z",
        "time": "T",
    },
)


def delft3d_to_sgrid(*, fields: dict[str, xr.Dataset | xr.DataArray], coords: xr.Dataset) -> xr.Dataset:
    """Create an sgrid-compliant xarray.Dataset from a dataset of structured-grid Delft3D netcdf files.

    Parameters
    ----------
    fields : dict[str, xr.Dataset | xr.DataArray]
        Dictionary mapping Parcels field names (e.g., "U", "V") to xarray.DataArray objects as obtained from a
        set of structured-grid Delft3D netcdf files, e.g. ``{"U": ds["VELU"]}``. An xarray.Dataset can be given
        instead of a DataArray if it contains a variable with the field name, which is then used (e.g.,
        ``{"U": ds_u}`` uses ``ds_u["U"]``).
    coords : xarray.Dataset
        xarray.Dataset containing coordinate variables.

    Returns
    -------
    xarray.Dataset
        Dataset object following SGRID conventions to be (optionally) modified and passed to a FieldSet constructor.

    """
    warnings.warn(
        "The delft3d_to_sgrid function is experimental and may not work for all Delft3D datasets. "
        "Furthermore, we are not entirely confident that the SGrid layout for Delft3D is implemented correctly. "
        "Please report any issues to the Parcels GitHub repository.",
        UserWarning,
        stacklevel=2,
    )

    coords = _pick_expected_coords(coords, _DELFT3D_X.expected_coords)
    field_das = _normalize_fields(fields)

    ds = xr.merge(list(field_das.values()) + [coords], compat="override")
    ds.attrs.clear()  # Clear global attributes from the merging

    ds = _maybe_rename_variables(ds, _DELFT3D_X.varnames_mapping)
    ds = _set_coords(ds, _DELFT3D_X.axis_varnames.keys())
    ds = _set_axis_attrs(ds, _DELFT3D_X.axis_varnames)
    ds = _maybe_flip_w_to_positive_z_direction(ds)

    ds = sgrid._attach_sgrid_metadata(
        ds,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("M", "N"),
            node_coordinates=("lon", "lat"),
            face_dimensions=(
                sgrid.FaceNodePadding("X", "M", sgrid.Padding.LOW),
                sgrid.FaceNodePadding("Y", "N", sgrid.Padding.LOW),
            ),
            vertical_dimensions=(sgrid.FaceNodePadding("Z", "LAYER", sgrid.Padding.HIGH),),
        ),
    )
    ds.variables["ZG"].attrs["positive"] = "up"

    return ds


# ---------------------------------------------------------------------------
# SWASH convert section
# ---------------------------------------------------------------------------


def _decode_time_ms(t0, t1):  ## for SWASH converter
    hh = t0 // 10000
    mm = (t0 // 100) % 100
    ss = t0 % 100
    return (hh * 3600 + mm * 60 + ss) * 1000 + t1


def _load(path):  ## to load the SWASH output files
    mat = scipy.io.loadmat(path)
    keys = [k for k in mat if not k.startswith("__")]
    return mat, keys


def _index_keys(keys, prefix):  ## to identify the keys or parameters inside SWASH file.
    """Map (ts_int, ts_dec) -> {layer: key} for keys matching `prefix` + timestamp.

    `prefix` may contain a named group `k` for the layer number; layer is None otherwise.
    """
    pat = re.compile("^" + prefix + _TS)
    out: dict[tuple[int, int], dict[int | None, str]] = {}
    for key in keys:
        m = pat.match(key)
        if m:
            layer = m.groupdict().get("k")
            lastindex = m.lastindex
            assert lastindex is not None
            out.setdefault((int(m.group(lastindex - 1)), int(m.group(lastindex))), {})[
                None if layer is None else int(layer)
            ] = key
    return out


_TS = r"_(\d{6})_(\d{3})$"  ## For SWASH converter


def swash_to_sgrid(field_files: dict, dt: int | None = None) -> xr.Dataset:
    """Create an sgrid-compliant xarray.Dataset from SWASH MATLAB output.

    Parameters
    ----------
    field_files : dict
        Paths to the SWASH output files. Must include `coord` for the
        coordinate file and `u_file`, `v_file`, `w_file`, `watlev_file`, and
        `zk_file` for the corresponding SWASH output files.
    dt : int or None, optional
        Storage timestep in milliseconds. Calculated from the differences between consecutive time stamps if not provided.

    Returns
    -------
    xarray.Dataset
        Dataset following SGRID conventions, to be passed to a FieldSet constructor.
    """
    warnings.warn(
        "The swash_to_sgrid function is experimental and may not work for all SWASH datasets. "
        "Furthermore, we are not entirely confident that the SGrid layout for SWASH is implemented correctly. "
        "Please report any issues to the Parcels GitHub repository.",
        UserWarning,
        stacklevel=2,
    )
    if "coord" not in field_files:
        raise ValueError("Coordinate file must be provided as field_files['coord'].")
    coord = scipy.io.loadmat(field_files["coord"])
    lon = coord["Xp"]
    lat = coord["Yp"]
    bot = coord["Botlev"]

    patterns = {
        "U": r"Vksi_k(?P<k>\d+)",
        "V": r"Veta_k(?P<k>\d+)",
        "W": r"w(?P<k>\d+)",
        "WATLEV": r"Watlev",
        "ZK": r"zk(?P<k>\d+)",
    }
    for name in patterns:
        if name not in field_files:
            raise ValueError(f"Provide all of {', '.join(patterns)} in field_files.")
    matrices, indices = {}, {}
    for name, pattern in patterns.items():
        matrices[name], keys = _load(field_files[name])
        indices[name] = _index_keys(keys, pattern)

    # --- time axis: Watlev is the reference, all other files must match ---
    time_keys = sorted(indices["WATLEV"])
    checks = [("U", indices["U"]), ("V", indices["V"]), ("W", indices["W"]), ("Zk", indices["ZK"])]
    for name, idx in checks:
        if set(idx) != set(time_keys):
            missing = sorted(set(time_keys) ^ set(idx))[:5]
            raise ValueError(f"Time stamps in {name} file differ from Watlev file, e.g. {missing}")

    raw_ms = np.array([_decode_time_ms(*t) for t in time_keys])  ## time stamps from SWASH result files
    if dt:
        dt_ms = round(np.median(np.diff(raw_ms)) / dt) * dt  ## homogenization of time steps
    else:
        dt_ms = np.median(np.diff(raw_ms))
    times = (np.round(raw_ms / dt_ms) * dt_ms).astype("timedelta64[ms]")

    nzf = len(indices["ZK"][time_keys[0]])
    nzc = nzf - 1
    nt, ny, nx = len(times), lat.shape[0], lon.shape[1]

    watlev = np.full((nt, ny, nx), np.nan, dtype=np.float32)
    U = np.full((nt, nzc, ny, nx), np.nan, dtype=np.float32)
    V = np.full((nt, nzc, ny, nx), np.nan, dtype=np.float32)
    W = np.full((nt, nzf, ny, nx), np.nan, dtype=np.float32)
    ZG = np.full((nt, nzf, ny, nx), np.nan, dtype=np.float32)

    kU, kW, kZ = (min(indices[name][time_keys[0]]) for name in ("U", "W", "ZK"))
    field_arrays = {"U": (U, kU), "V": (V, kU), "W": (W, kW), "ZK": (ZG, kZ)}
    for ti, tk in enumerate(time_keys):
        watlev[ti] = matrices["WATLEV"][indices["WATLEV"][tk][None]]
        for name, (array, k0) in field_arrays.items():
            for k, key in indices[name][tk].items():
                array[ti, k - k0] = matrices[name][key]

    if np.nanmean(ZG[0, 0]) > np.nanmean(ZG[0, -1]):  # index 0 is the bed -> flip all
        ZG, U, V, W = (a[:, ::-1] for a in (ZG, U, V, W))

    data_vars = {
        "watlev": (["time", "YC", "XC"], watlev),
        "U": (["time", "ZC", "YC", "XG"], U),
        "V": (["time", "ZC", "YG", "XC"], V),
        "W": (["time", "ZG", "YC", "XC"], W),
        "botlev": (["YC", "XC"], bot),
    }

    ds = xr.Dataset(
        data_vars,
        coords={
            "XG": (["XG"], np.arange(nx), {"axis": "X"}),
            "XC": (["XC"], np.arange(nx) + 0.5, {"axis": "X"}),
            "YG": (["YG"], np.arange(ny), {"axis": "Y"}),
            "YC": (["YC"], np.arange(ny) + 0.5, {"axis": "Y"}),
            "lat": (["YG", "XG"], lat, {"axis": "Y", "units": "m"}),
            "lon": (["YG", "XG"], lon, {"axis": "X", "units": "m"}),
            "time": (["time"], times, {"axis": "T", "units": "ms"}),
            "ZG": (["time", "ZG", "YC", "XC"], ZG, {"axis": "Z", "positive": "up"}),
        },
    ).pipe(
        sgrid._attach_sgrid_metadata,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("XG", "YG"),
            face_dimensions=(
                sgrid.FaceNodePadding("XC", "XG", sgrid.Padding.HIGH),
                sgrid.FaceNodePadding("YC", "YG", sgrid.Padding.HIGH),
            ),
            node_coordinates=("lon", "lat"),
            vertical_dimensions=(sgrid.FaceNodePadding("ZC", "ZG", sgrid.Padding.NONE),),
        ),
    )
    return ds


# ---------------------------------------------------------------------------
# ERA5 convert section
# ---------------------------------------------------------------------------

_ERA5 = _ModelConventions(
    varnames_mapping={
        "pressure_level": "ZG",
        "pressure": "ZG",
        "plev": "ZG",
        "valid_time": "time",
        "lat": "latitude",
        "lon": "longitude",
        "u": "U",
        "v": "V",
        "w": "W",
    },
    axis_varnames={
        "longitude": "X",
        "latitude": "Y",
        "ZG": "Z",
        "time": "T",
    },
)


def _convert_Pa_to_hPa(ds: xr.Dataset) -> xr.Dataset:
    # Convert pressure from Pa to hPa and the pressure tendency from Pa/s to hPa/s
    if "ZG" in ds and ds["ZG"].units == "Pa":
        logger.info("Converting vertical coordinate from Pa to hPa")
        ds["ZG"] = (ds["ZG"] / 100.0).assign_attrs({**ds["ZG"].attrs, "units": "hPa"})

    if "W" in ds and ds["W"].units in ["Pa/s", "Pa s-1", "Pa s^-1", "Pa s**-1"]:
        logger.info("Converting W from Pa/s to hPa/s")
        ds["W"] = ds["W"] / 100.0
        ds["W"].attrs["units"] = "hPa/s"
    return ds


def ecmwf_to_sgrid(*, fields: dict[str, xr.Dataset | xr.DataArray], coords: xr.Dataset | None = None) -> xr.Dataset:
    """Create an sgrid-compliant xarray.Dataset from a dataset of ECMWF-datastores-client netcdf files.

    Parameters
    ----------
    fields : dict[str, xr.Dataset | xr.DataArray]
        Dictionary mapping Parcels field names (e.g., "U", "V") to xarray.DataArray objects as obtained from a
        set of Climate Data Store netcdf files, e.g. ``{"U": ds["u"]}``. An xarray.Dataset can be given instead of a
        DataArray if it contains a variable with the field name, which is then used (e.g., ``{"U": ds_u}`` uses
        ``ds_u["U"]``).

    Returns
    -------
    xarray.Dataset
        Dataset object following SGRID conventions to be (optionally) modified and passed to a FieldSet constructor.

    """
    field_das = _normalize_fields(fields)
    ds = xr.merge(list(field_das.values()) + ([coords] if coords is not None else []))
    ds.attrs.clear()  # Clear global attributes from the merging

    ds = _maybe_rename_variables(ds, _ERA5.varnames_mapping)
    ds = _set_axis_attrs(ds, _ERA5.axis_varnames)

    # Reverse the latitude axis (and its data) to ascending order
    if ds["latitude"][0] > ds["latitude"][-1]:
        ds = ds.isel(latitude=slice(None, None, -1))

    # Reverse the pressure levels so that pressure increases downwards
    if ds["ZG"][0] > ds["ZG"][-1]:
        ds = ds.isel(ZG=slice(None, None, -1))

    ds = _convert_Pa_to_hPa(ds)
    ds = sgrid._attach_sgrid_metadata(
        ds,
        sgrid.SGrid2DMetadata(
            cf_role="grid_topology",
            topology_dimension=2,
            node_dimensions=("longitude", "latitude"),
            node_coordinates=("longitude", "latitude"),
            face_dimensions=(
                sgrid.FaceNodePadding("x_center", "longitude", sgrid.Padding.NONE),
                sgrid.FaceNodePadding("y_center", "latitude", sgrid.Padding.NONE),
            ),
            vertical_dimensions=(sgrid.FaceNodePadding("ZC", "ZG", sgrid.Padding.NONE),),
        ),
    )

    return ds


# ---------------------------------------------------------------------------
# Unstructured Grid general functions section
# ---------------------------------------------------------------------------


def _detect_ux_vertical_coordinates(
    ds: ux.UxDataset,
    known_mappings: dict[str, str] | None = None,
) -> tuple[str, str]:
    """Detect vertical coordinate dimensions for faces (ZG) and centers (ZC).

    Detection strategy (with fallback):
    1. Use known_mappings if provided and dimensions exist
    2. Look for CF convention axis='Z' metadata
    3. Find dimension pairs where sizes differ by exactly 1

    Parameters
    ----------
    ds : ux.UxDataset
        UxDataset to analyze for vertical coordinates.
    known_mappings : dict[str, str] | None
        Optional mapping with keys "interface" and "center" specifying
        the dimension names for layer interfaces (ZG) and centers (ZC).

    Returns
    -------
    tuple[str, str]
        Tuple of (interface_dim_name, center_dim_name).

    Raises
    ------
    ValueError
        If vertical coordinates cannot be detected.
    """
    ds_dims = cast(set[str], set(ds.dims))

    # Strategy 1: Use known mappings if provided and dimensions exist
    if known_mappings is not None:
        interface_dim = known_mappings.get("interface")
        center_dim = known_mappings.get("center")
        if interface_dim in ds_dims and center_dim in ds_dims:
            logger.info(
                f"Using known vertical dimension mapping: {interface_dim!r} (interfaces) and {center_dim!r} (centers)."
            )
            return interface_dim, center_dim
        logger.debug(f"Known mappings {known_mappings} not found in dataset dimensions {ds_dims}. Trying CF metadata.")

    # Strategy 2: Look for CF convention axis='Z' metadata
    z_dims = []
    for dim in ds_dims:
        if dim in ds.coords:
            coord = ds.coords[dim]
            if coord.attrs.get("axis") == "Z":
                z_dims.append(dim)
            elif coord.attrs.get("positive") in ("up", "down"):
                z_dims.append(dim)
            elif "depth" in coord.attrs.get("standard_name", "").lower():
                z_dims.append(dim)

    if len(z_dims) == 2:
        # Sort by size - interface has n+1 values, center has n
        z_dims_sorted = sorted(z_dims, key=lambda d: ds.sizes[d], reverse=True)
        interface_dim, center_dim = z_dims_sorted
        if ds.sizes[interface_dim] == ds.sizes[center_dim] + 1:
            logger.info(
                f"Detected vertical dimensions from CF metadata: {interface_dim!r} (interfaces) and {center_dim!r} (centers)."
            )
            return interface_dim, center_dim

    # Strategy 3: Find dimension pairs where sizes differ by exactly 1
    # Skip known non-vertical dimensions
    skip_dims = {"time", "n_face", "n_node", "n_edge", "n_max_face_nodes"}
    candidate_dims = [d for d in ds_dims if d not in skip_dims]

    for dim1 in candidate_dims:
        for dim2 in candidate_dims:
            if dim1 != dim2:
                size1, size2 = ds.sizes[dim1], ds.sizes[dim2]
                if size1 == size2 + 1:
                    logger.info(
                        f"Auto-detected vertical dimensions by size difference: {dim1!r} (interfaces, size={size1}) "
                        f"and {dim2!r} (centers, size={size2})."
                    )
                    return dim1, dim2

    raise ValueError(
        f"Could not detect vertical coordinate dimensions in dataset with dims {list(ds_dims)}. "
        "Please ensure the dataset has vertical layer interface and center dimensions, "
        "or rename them manually to 'ZG' (interfaces) and 'ZC' (centers)."
    )


def _rename_ux_vertical_dims(
    ds: ux.UxDataset,
    interface_dim: str,
    center_dim: str,
) -> ux.UxDataset:
    """Rename vertical dimensions to ZG (interfaces) and ZC (centers).

    Parameters
    ----------
    ds : ux.UxDataset
        UxDataset with vertical dimensions to rename.
    interface_dim : str
        Current name of the interface dimension.
    center_dim : str
        Current name of the center dimension.

    Returns
    -------
    ux.UxDataset
        Dataset with renamed dimensions and indexed coordinates.
    """
    rename_dict = {}
    if interface_dim != "ZG":
        rename_dict[interface_dim] = "ZG"
    if center_dim != "ZC":
        rename_dict[center_dim] = "ZC"

    if rename_dict:
        logger.info(f"Renaming vertical dimensions: {rename_dict}")
        ds = ds.rename(rename_dict)

    ds = ds.set_index(ZG="ZG", ZC="ZC")
    return ds


# ---------------------------------------------------------------------------
# FESOM2 convert section
# ---------------------------------------------------------------------------

_FESOM2_VERTICAL_DIMS = {"interface": "nz", "center": "nz1"}


def fesom_to_ugrid(ds: ux.UxDataset) -> ux.UxDataset:
    """Convert FESOM2 UxDataset to Parcels UGRID-compliant format.

    Renames vertical dimensions:
    - nz -> ZG (vertical layer faces/interfaces)
    - nz1 -> ZC (vertical layer centers)
    - nod2 -> n_node (node)
    - elem -> n_face (face)

    Parameters
    ----------
    ds : ux.UxDataset
        FESOM2 UxDataset as obtained from uxarray.

    Returns
    -------
    ux.UxDataset
        UGRID-compliant dataset ready for FieldSet.from_ugrid_conventions().

    Examples
    --------
    >>> import uxarray as ux
    >>> from parcels import FieldSet
    >>> from parcels.convert import fesom_to_ugrid
    >>> ds = ux.open_mfdataset(grid_path, data_path)
    >>> ds_ugrid = fesom_to_ugrid(ds)
    >>> fieldset = FieldSet.from_ugrid_conventions(ds_ugrid)
    """
    ds = ds.copy()

    for try_dim, target in [("elem", "n_face"), ("nod2", "n_node")]:
        if try_dim in ds.dims:
            ds = ds.rename_dims({try_dim: target})

    interface_dim, center_dim = _detect_ux_vertical_coordinates(ds, _FESOM2_VERTICAL_DIMS)
    ds = _rename_ux_vertical_dims(ds, interface_dim, center_dim)
    ds = _maybe_flip_w_to_positive_z_direction(ds)
    return ds


# ---------------------------------------------------------------------------
# ICON convert section
# ---------------------------------------------------------------------------

_ICON_VERTICAL_DIMS = {"interface": "depth_2", "center": "depth"}


def icon_to_ugrid(ds: ux.UxDataset) -> ux.UxDataset:
    """Convert ICON UxDataset to Parcels UGRID-compliant format.

    Renames vertical dimensions:
    - depth_2 -> ZG (vertical layer faces/interfaces)
    - depth -> ZC (vertical layer centers)

    Parameters
    ----------
    ds : ux.UxDataset
        ICON UxDataset as obtained from uxarray.

    Returns
    -------
    ux.UxDataset
        UGRID-compliant dataset ready for FieldSet.from_ugrid_conventions().

    Examples
    --------
    >>> import uxarray as ux
    >>> from parcels import FieldSet
    >>> from parcels.convert import icon_to_ugrid
    >>> ds = ux.open_mfdataset(grid_path, data_path)
    >>> ds_ugrid = icon_to_ugrid(ds)
    >>> fieldset = FieldSet.from_ugrid_conventions(ds_ugrid)
    """
    ds = ds.copy()
    interface_dim, center_dim = _detect_ux_vertical_coordinates(ds, _ICON_VERTICAL_DIMS)
    ds = _rename_ux_vertical_dims(ds, interface_dim, center_dim)
    ds = _maybe_flip_w_to_positive_z_direction(ds)
    return ds
