from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Hashable, Sequence
from functools import cached_property
from types import ModuleType
from typing import TYPE_CHECKING, Any, Self, cast

import array_api_compat.numpy
import cf_xarray  # noqa: F401
import numpy as np
import xarray as xr
from dask import is_dask_collection

import parcels._sgrid as sgrid
import parcels._typing as ptyping
from parcels._chunk_cached_array import ChunkCachedArray, unwrap_dataset, wrap_dataset
from parcels._core.basegrid import BaseGrid
from parcels._core.field import Field, VectorField
from parcels._core.mesh import FlatMesh, SphericalMesh, _infer_mesh_from_coordinates
from parcels._core.utils.array_backend import array_namespace, to_numpy
from parcels._core.utils.time import TimeInterval, timedelta_to_float
from parcels._core.uxgrid import UxGrid, _transpose_uxfield_data
from parcels._core.xgrid import (
    XGrid,
    _transpose_xfield_data_to_tzyx,
    assert_all_field_dims_have_axis,
)
from parcels._logger import logger
from parcels._python import NOTSET, NotSetType
from parcels.interpolators import (
    BGrid_Velocity,
    CGrid_Tracer,
    CGrid_Velocity,
    ScalarInterpolator,
    Ux_Velocity,
    UxConstantEdgeConstantZC,
    UxConstantEdgeLinearZF,
    UxConstantFaceConstantZC,
    UxConstantFaceLinearZF,
    UxLinearNodeConstantZC,
    UxLinearNodeLinearZF,
    VectorInterpolator,
    XLinear,
    XLinear_Velocity,
)

if TYPE_CHECKING:
    import uxarray as ux


class ModelData(ABC):
    data: Any
    grid: BaseGrid
    field_to_interpolator: dict[str, ScalarInterpolator | VectorInterpolator]
    vector_field_components: ptyping.VectorFields
    _xp: ModuleType | None

    @property
    def mesh(self) -> FlatMesh | SphericalMesh:
        return self.grid.mesh

    @property
    def vertical_units(self) -> str | None:
        if "Z" not in self.grid.axes:
            return None
        grid_z = getattr(self.grid, "z", None)
        return getattr(grid_z, "attrs", {}).get("units")

    @abstractmethod
    def construct_fields(self) -> list[Field | VectorField]: ...

    @property
    @abstractmethod
    def scalar_field_names(self) -> list[str]: ...

    @abstractmethod
    def assert_valid_field_data(self, field_data: Any) -> None: ...

    def assert_valid_model_data(self) -> None:
        for field_name in self.scalar_field_names:
            field_data = self.data[field_name]
            try:
                self.assert_valid_field_data(field_data)
            except Exception as e:
                e.add_note(f"Error validating field {field_name!r}.")
                raise e
        return

    def _set_xp_from_field_data(self) -> None:
        """Set ``_xp`` of this model and of its grid to the array namespace that holds the field data.

        All fields of a model have to be held in one library. A model without fields gets ``None``.
        """
        namespace: ModuleType | None = None
        first_field_name = ""
        for name in self.scalar_field_names:
            data = self.data[name].variable._data
            if is_dask_collection(data):
                data = data._meta
            field_namespace = array_namespace(data)
            if namespace is None:
                namespace, first_field_name = field_namespace, name
            elif field_namespace is not namespace:
                raise TypeError(
                    f"The fields of a model have to be held in one array library, but field {first_field_name!r} is "
                    f"held in {namespace.__name__} and field {name!r} in {field_namespace.__name__}."
                )
        self._xp = self.grid._xp = namespace

    def _replace_field_data(self, data: Any) -> None:
        """Hold ``data`` as the field data, and update the array library that follows from it.

        Sets ``_xp`` again and drops the cached ``_xp_*`` arrays of this model, its grid and the grid's spatial
        hash, so that they are created again in the array library of the new field data.
        """
        self.data = data
        self._set_xp_from_field_data()
        for owner in (self, self.grid, self.grid._spatialhash):
            if owner is None:
                continue
            for name in [name for name in vars(owner) if name.startswith("_xp_")]:
                del vars(owner)[name]

    @cached_property
    def _xp_time_since_start_s(self):
        """The time axis, in seconds since the start of the time interval, in the array library of the field data."""
        time_interval = self.time_interval
        if self._xp is None or time_interval is None:
            raise ValueError("This model does not have fields or a time axis.")
        return self._xp.asarray(timedelta_to_float(self.data.time.data - time_interval.left))

    def to_chunk_cached_arrays(
        self, *, max_cache_bytes: int = 600_000_000, parallel: bool = True, prefetch: bool = True
    ) -> Self:
        """Wrap dask-backed field data in chunk-level LRU caches.

        Replaces each dask-backed data variable's internal storage with a
        :class:`~parcels._chunk_cached_array.ChunkCachedArray`. Repeated
        vectorized ``.isel()`` calls then hit an in-memory LRU cache keyed by
        chunk coordinates instead of recomputing dask task graphs.

        Coordinate variables are loaded eagerly into memory (they are small 1D
        arrays) to avoid dask task-graph construction overhead on every
        ``.isel()`` call.

        Field data that is already ``ChunkCachedArray``-backed is wrapped again
        with these settings, which resets its caches.

        Parameters
        ----------
        max_cache_bytes : int, optional
            Maximum cache size in bytes, per variable. Defaults to 600 MB.
        parallel : bool, optional
            Download all missing chunks as one Dask compute batch. Defaults to True.
            Dask is limited to one internal worker per batch.
        prefetch : bool, optional
            While kernels are executed, download the next time chunk in the background. Defaults to True.
        """
        self.data = wrap_dataset(self.data, max_cache_bytes=max_cache_bytes, parallel=parallel, prefetch=prefetch)
        return self

    def _holds_chunk_cached_arrays(self) -> bool:
        return any(isinstance(self.data.variables[name]._data, ChunkCachedArray) for name in self.scalar_field_names)

    def to_dask_arrays(self) -> Self:
        """Restore ChunkCachedArray-backed field data to the dask arrays they wrap.

        Inverse of :meth:`to_chunk_cached_arrays`. Field data that is not a
        ``ChunkCachedArray`` is left unchanged, so re-invoking is safe.
        Coordinates that were loaded into memory stay loaded.
        """
        self.data = unwrap_dataset(self.data)
        return self

    def to_numpy_arrays(self) -> Self:
        """Load all field data into memory as NumPy arrays.

        Field data held in dask arrays (also those wrapped in a ``ChunkCachedArray``) is computed, and field data
        held in another array library (such as CuPy) is copied to the host.
        """
        data = unwrap_dataset(self.data)
        for name in self.scalar_field_names:
            variable = data.variables[name]
            variable.data = to_numpy(variable.data)
        self._replace_field_data(data)
        return self

    def to_cupy_arrays(self) -> Self:
        """Copy all field data to the GPU as CuPy arrays.

        Field data held in dask arrays (also those wrapped in a ``ChunkCachedArray``) is computed first.
        """
        if cast("XGrid | UxGrid", self.grid).z_interp_method is not None:
            raise NotImplementedError(
                "Time-varying vertical coordinates are not supported yet with field data held in CuPy. Keep the "
                "field data in NumPy to run this simulation on the CPU."
            )
        cupy = _import_cupy()
        data = unwrap_dataset(self.data)
        for name in self.scalar_field_names:
            variable = data.variables[name]
            values = variable.data
            if is_dask_collection(values):
                values = values.compute()
            variable.data = cupy.asarray(values)
        self._replace_field_data(data)
        return self

    @property
    def time_interval(self) -> TimeInterval | None:
        try:
            time_interval = _get_time_interval(self.data)
        except ValueError as e:
            e.add_note(
                f"Error getting time interval for:\n {self.data!r}\n\nAre you sure that the time dimension on the xarray dataset is stored as timedelta, datetime or cftime datetime objects?"
            )
            raise e
        return time_interval


def _import_cupy() -> ModuleType:
    try:
        return importlib.import_module("cupy")
    except ImportError as e:
        raise ImportError(
            "Holding field data in CuPy needs CuPy. See the GPU acceleration guide in the Parcels documentation "
            "for how to install it."
        ) from e


def preprocess_sgrid_model_data(ds: xr.Dataset) -> xr.Dataset:
    metadata: sgrid.SGrid2DMetadata = ds.sgrid.metadata

    for field_name in set(ds.data_vars) - {ds.sgrid._get_grid_topology().name}:
        ds[field_name] = _transpose_xfield_data_to_tzyx(ds[field_name], metadata)
    return ds


def preprocess_ugrid_model_data(ds: ux.UxDataset) -> ux.UxDataset:
    for field_name in list(ds.data_vars):
        ds[field_name] = _transpose_uxfield_data(ds[field_name])
    return ds


def validate_field_data(ds: xr.Dataset) -> xr.Dataset:
    return ds.fillna(0)


class StructuredModelData(ModelData):
    grid: XGrid

    def __init__(
        self,
        data: xr.Dataset,
        mesh: ptyping.TMesh,
        vector_field_components: ptyping.VectorFields,
        skip_field_data_validation: bool = False,
    ):
        if not isinstance(data, xr.Dataset):
            raise ValueError(f"Expected `data` to be an xarray.Dataset . Got {type(data)}")

        data = preprocess_sgrid_model_data(data)
        if not skip_field_data_validation:
            data = validate_field_data(data)
        grid = XGrid(data, mesh)
        if "Z" in grid.axes:
            _assert_has_positive_attribute(grid.z)

        self.data = data
        self.grid = grid
        self.vector_field_components = vector_field_components
        self.field_to_interpolator = {}
        self._fields: list[Field | VectorField] | None = None
        self.assert_valid_model_data()
        self._set_xp_from_field_data()
        if self._xp is not None and self._xp is not array_api_compat.numpy and grid.z_interp_method is not None:
            raise NotImplementedError(
                "Time-varying vertical coordinates (a 4D depth) are not supported yet with field data held in "
                f"{self._xp.__name__}. Hold the field data in NumPy (e.g. with `ds = ds.as_numpy()`) to run this "
                "simulation on the CPU."
            )

    def assert_valid_field_data(self, field_data: xr.DataArray) -> None:
        assert_all_field_dims_have_axis(field_data, self.grid.sgrid_metadata)
        _assert_has_time_coordinate(field_data)

    @property
    def scalar_field_names(self) -> list[str]:
        # Create fields from data variables, skipping grid metadata variables
        # Skip variables that are SGRID metadata (have cf_role='grid_topology')
        skip_vars = set()
        for var in self.data.data_vars:
            if self.data[var].attrs.get("cf_role") == "grid_topology":
                skip_vars.add(var)
        return list(set(self.data.data_vars) - skip_vars)

    def construct_fields(self) -> list[Field | VectorField]:
        single_fields: dict[str, Field] = {}
        vector_fields: dict[str, VectorField] = {}
        scalar_field_names = self.scalar_field_names

        for varname in set(scalar_field_names):
            single_fields[varname] = Field(str(varname), self)

        for vfield_name, components in self.vector_field_components.items():
            interp_method = self.field_to_interpolator.get(vfield_name)
            if interp_method is None:
                if _is_bgrid(self.data, self.grid.sgrid_metadata, components):
                    interp_method = BGrid_Velocity()
                elif _is_cgrid(self.data, u=components[0], v=components[1]):
                    interp_method = CGrid_Velocity()
                else:
                    interp_method = XLinear_Velocity()

            component_fields = [single_fields[name] for name in components]
            vector_fields[vfield_name] = VectorField(vfield_name, *component_fields, interp_method=interp_method)  # type:ignore[misc,arg-type]

        fields: dict[str, Field | VectorField] = {**single_fields, **vector_fields}
        return list(fields.values())

    @classmethod
    def from_sgrid_conventions(
        cls,
        ds: xr.Dataset,
        *,
        mesh: ptyping.TMesh | None = None,
        vector_fields: ptyping.VectorFields | NotSetType,
        skip_field_data_validation: bool = False,
    ) -> Self:
        ds = ds.copy()
        if mesh is None:
            mesh = _infer_mesh_from_sgrid_data(ds)

        # Ensure time dimension has axis attribute if present
        if "time" in ds.dims and "time" in ds.coords:
            if "axis" not in ds["time"].attrs:
                logger.debug(
                    "Dataset contains 'time' dimension but no 'axis' attribute. Setting 'axis' attribute to 'T'."
                )
                ds["time"].attrs["axis"] = "T"

        # Find time dimension based on axis attribute and rename to `time`
        if (time_dims := ds.cf.axes.get("T")) is not None:
            if len(time_dims) > 1:
                raise ValueError("Multiple time coordinates found in dataset. This is not supported by Parcels.")
            (time_dim,) = time_dims
            if time_dim != "time":
                logger.debug(f"Renaming time axis coordinate from {time_dim} to 'time'.")
                ds = ds.rename({time_dim: "time"})

        # if "lon" not in ds.coords or "lat" not in ds.coords:
        #     node_dimensions = sgrid.load_mappings(ds.grid.node_dimensions)
        #     ds["lon"] = ds[node_dimensions[0]]
        #     ds["lat"] = ds[node_dimensions[1]]

        assert_vertical_dimensionality(ds, allowed_dimensionality=[1, 4])
        ds.sgrid.assert_metadata_ds_consistency()

        vector_fields = resolve_vector_fields(ds, vector_fields)
        assert_valid_vector_fields(ds, vector_fields)

        model = cls(
            ds,
            mesh=mesh,
            vector_field_components=vector_fields,
            skip_field_data_validation=skip_field_data_validation,
        )
        model._fields = model.construct_fields()
        for f in model._fields:
            if isinstance(f, Field):
                f.interp_method = _select_xinterpolator(model, model.data[f.name])()
        return model


def resolve_vector_fields(ds: xr.Dataset, vector_fields: ptyping.VectorFields | NotSetType) -> ptyping.VectorFields:
    if vector_fields is NOTSET:  # i.e., the default vectorfield discovery behaviour
        return _default_vector_field_components(list(ds.data_vars))
    return vector_fields


def assert_valid_vector_fields(ds: xr.Dataset, vector_fields: ptyping.VectorFields) -> None:
    if not isinstance(vector_fields, dict):
        raise ValueError(f"vector_fields must be a dictionary. Got {type(vector_fields)=!r}.")

    for vfield_name, components in vector_fields.items():
        if not isinstance(vfield_name, str):
            raise ValueError(
                f"Invalid `vector_fields` argument. Vector field name in `vector_fields` should be a string. Got field name {vfield_name!r}."
            )
        if not (2 <= len(components) <= 3):
            raise ValueError(
                f"Invalid `vector_fields` argument. Vector fields must have either 2 or 3 components. Vector field {vfield_name} has {len(components)} components."
            )
        for c in components:
            if not isinstance(c, str):
                raise ValueError(
                    f"Invalid `vector_fields` argument. Component names must be strings. Got component name of value {c!r}."
                )

    assert_vector_field_components_in_dataset(ds, vector_fields)
    return


def assert_vertical_dimensionality(ds: xr.Dataset, allowed_dimensionality: list[int]):
    # Assert that vertical dimensions have allowed dimensionality.
    if (vertical_dims := ds.cf.axes.get("Z")) is not None:
        for vertical_dim in vertical_dims:
            ndim = max(ds[vertical_dim].ndim, 1)  # cast 0D to 1D; metadata only, so lazy data is not computed
            if ndim not in allowed_dimensionality:
                raise ValueError(
                    f"Vertical dimension {vertical_dim} has dimensionality {ndim}, but allowed dimensionality is {allowed_dimensionality}."
                )
    return


def _assert_has_positive_attribute(z: xr.DataArray) -> None:
    if "positive" not in z.attrs:
        raise ValueError(f"Vertical coordinate {z.name!r} must have a 'positive' attribute specifying 'up' or 'down'.")
    if z.attrs["positive"] not in ("up", "down"):
        raise ValueError(
            f"Vertical coordinate 'positive' attribute must be 'up' or 'down', got {z.attrs['positive']!r}"
        )


def assert_vector_field_components_in_dataset(ds: xr.Dataset, vector_fields: ptyping.VectorFields) -> None:
    for components in vector_fields.values():
        for c in components:
            if c not in ds.data_vars:
                raise ValueError(
                    f"Field component '{c}' not present in the source dataset, but is listed in {vector_fields=!r}. This component cannot be used in this mapping."
                )
    return


def create_empty_constant_field_model(mesh: SphericalMesh | FlatMesh) -> StructuredModelData:
    """Create a empty model for constant fields with the given mesh type."""
    unit = "m" if isinstance(mesh, FlatMesh) else "degrees"
    return StructuredModelData.from_sgrid_conventions(
        xr.Dataset(
            {},
            coords={
                "lat": (["lat"], [0], {"axis": "Y", "units": unit}),
                "lon": (["lon"], [0], {"axis": "X", "units": unit}),
                "ZG": (["ZG"], [0], {"axis": "Z", "positive": "up"}),
                "time": (["time"], [0], {"axis": "T"}),
            },
        ).pipe(
            sgrid._attach_sgrid_metadata,
            sgrid.SGrid2DMetadata(
                cf_role="grid_topology",
                topology_dimension=2,
                node_dimensions=("lon", "lat"),
                face_dimensions=(
                    sgrid.FaceNodePadding("XC", "lon", sgrid.Padding.LOW),
                    sgrid.FaceNodePadding("YC", "lat", sgrid.Padding.LOW),
                ),
                node_coordinates=("lon", "lat"),
            ),
        ),
        mesh=mesh,
        vector_fields={},
    )


class UnstructuredModelData(ModelData):
    def __init__(self, data: ux.UxDataset, grid: UxGrid, vector_field_components: ptyping.VectorFields):
        import uxarray as ux

        if not isinstance(data, ux.UxDataset):
            raise ValueError(f"Expected `data` to be an uxarray.UxDataset . Got {type(data)}")

        data = preprocess_ugrid_model_data(data)

        if not isinstance(grid, UxGrid):
            raise ValueError(f"Expected `grid` to be a Parcels UxGrid object. Got {type(grid)}.")

        _assert_has_positive_attribute(grid.z)

        if grid.z.ndim == 3 and not grid.z["time"].equals(data["time"]):
            raise ValueError("A time-varying (3D) z must have the same time coordinate as `data`.")

        self.data = data
        self.grid = grid
        self.vector_field_components = vector_field_components
        self.field_to_interpolator = {}
        self._fields: list[Field | VectorField] | None = None
        self._set_xp_from_field_data()
        if self._xp is not None and self._xp is not array_api_compat.numpy and grid.z_interp_method is not None:
            raise NotImplementedError(
                "Time-varying vertical coordinates (a 3D z) are not supported yet with field data held in "
                f"{self._xp.__name__}. Hold the field data in NumPy (e.g. with `ds = ds.as_numpy()`) to run this "
                "simulation on the CPU."
            )

    def construct_fields(self) -> list[Field | VectorField]:
        single_fields: dict[str, Field] = {}
        vector_fields: dict[str, VectorField] = {}
        scalar_field_names = self.scalar_field_names

        for varname in set(scalar_field_names):
            single_fields[varname] = Field(str(varname), self)

        for vfield_name, components in self.vector_field_components.items():
            interp_method = self.field_to_interpolator.get(vfield_name)
            if interp_method is None:
                interp_method = Ux_Velocity()

            component_fields = [single_fields[name] for name in components]
            vector_fields[vfield_name] = VectorField(vfield_name, *component_fields, interp_method=interp_method)  # type:ignore[misc, arg-type]

        fields: dict[str, Field | VectorField] = {**single_fields, **vector_fields}
        return list(fields.values())

    def assert_valid_field_data(self, field_data: ux.UxDataArray) -> None:
        _assert_valid_uxdataarray(field_data)
        _assert_has_time_coordinate(field_data)

    @property
    def scalar_field_names(self) -> list[str]:
        return list(self.data.data_vars)

    @classmethod
    def from_ugrid_conventions(
        cls, ds: ux.UxDataset, *, mesh: ptyping.TMesh | None = None, vector_fields: ptyping.VectorFields | NotSetType
    ):
        ds = ds.copy()
        ds_dims = list(ds.dims)
        if not all(dim in ds_dims for dim in ["time", "ZG", "ZC"]):
            raise ValueError(
                f"Dataset missing one of the required dimensions 'time', 'ZG', or 'ZC' for uxDataset. Found dimensions {ds_dims}"
            )

        if mesh is None:
            mesh = _infer_mesh_from_ugrid_data(ds)

        assert_vertical_dimensionality(ds, allowed_dimensionality=[1, 3])

        grid = UxGrid(ds.uxgrid, z=cast("ux.UxDataArray", ds.coords["ZG"]), mesh=mesh)
        ds = _discover_ux_U_and_V(ds)

        vector_fields = resolve_vector_fields(ds, vector_fields)
        assert_valid_vector_fields(ds, vector_fields)

        model = cls(ds, grid, vector_fields)
        model._fields = model.construct_fields()
        for f in model._fields:
            if isinstance(f, Field):
                interp_cls = _select_uxinterpolator(model.data[f.name])
                if interp_cls is not None:
                    f.interp_method = interp_cls()
        return model


def _infer_mesh_from_ugrid_data(ds_ugrid: ux.UxDataset) -> ptyping.TMesh:
    """Small helper to inspect UxGRID metadata and dataset metadata to determine mesh type."""
    return _infer_mesh_from_coordinates(ds_ugrid.uxgrid.node_lon, ds_ugrid.uxgrid.node_lat)


def _infer_mesh_from_sgrid_data(ds_sgrid: xr.Dataset) -> ptyping.TMesh:
    """Small helper to inspect SGRID metadata and dataset metadata to determine mesh type."""
    sgrid_metadata = ds_sgrid.sgrid.metadata

    if sgrid_metadata.node_coordinates is None:
        horizontal_dims = [d for d in sgrid_metadata.node_dimensions[:2] if d in ds_sgrid.dims]
        if horizontal_dims:
            raise ValueError(
                f"SGRID metadata has no 'node_coordinates', but the dataset has horizontal node dimensions "
                f"{horizontal_dims}. Add 'node_coordinates' to the SGRID metadata, or pass `mesh` explicitly."
            )
        # No horizontal dimensions (e.g. 0D or Z-only grids), so there is no geometry to infer from
        return FlatMesh()

    fpoint_x, fpoint_y = sgrid_metadata.node_coordinates

    return _infer_mesh_from_coordinates(ds_sgrid[fpoint_x], ds_sgrid[fpoint_y])


def _default_vector_field_components(data_vars: Sequence[Hashable]) -> ptyping.VectorFields:
    vars = set(data_vars)
    ret: ptyping.VectorFields = {}

    if {"U", "V"}.issubset(vars):
        ret["UV"] = ("U", "V")
    if {"U", "V", "W"}.issubset(vars):
        ret["UVW"] = ("U", "V", "W")
    return ret


def _discover_ux_U_and_V(ds: ux.UxDataset) -> ux.UxDataset:
    # Common variable names for U and V found in UxDatasets
    common_ux_UV = [("unod", "vnod"), ("u", "v")]
    common_ux_W = ["w"]

    if "W" not in ds:
        for common_W in common_ux_W:
            if common_W in ds:
                ds = ds.rename({common_W: "W"})
                break

    if "U" in ds and "V" in ds:
        return ds  # U and V already present
    elif "U" in ds or "V" in ds:
        raise ValueError(
            "Dataset has only one of the two variables 'U' and 'V'. Please rename the appropriate variable in your dataset to have both 'U' and 'V' for Parcels simulation."
        )

    for common_U, common_V in common_ux_UV:
        if common_U in ds:
            if common_V not in ds:
                raise ValueError(
                    f"Dataset has variable with standard name {common_U!r}, "
                    f"but not the matching variable with standard name {common_V!r}. "
                    "Please rename the appropriate variables in your dataset to have both 'U' and 'V' for Parcels simulation."
                )
            else:
                ds = ds.rename({common_U: "U", common_V: "V"})
                break

        else:
            if common_V in ds:
                raise ValueError(
                    f"Dataset has variable with standard name {common_V!r}, "
                    f"but not the matching variable with standard name {common_U!r}. "
                    "Please rename the appropriate variables in your dataset to have both 'U' and 'V' for Parcels simulation."
                )
            continue

    return ds


def _select_xinterpolator(model: StructuredModelData, da: xr.DataArray) -> type[ScalarInterpolator]:
    """Selects CGrid_Tracer for non-velocity fields at the cell centres, and XLinear for all other fields"""
    x, y = model.grid.sgrid_metadata.face_dimensions
    vector_components = {c for components in model.vector_field_components.values() for c in components}
    if da.name not in vector_components and {x.face, y.face} <= set(da.dims):
        return CGrid_Tracer
    return XLinear


def _select_uxinterpolator(da: ux.UxDataArray):
    """Selects the appropriate uxarray interpolator for a given uxarray UxDataArray"""
    supported_uxinterp_mapping = {
        # (ZC,n_face): face-center laterally, layer centers vertically — piecewise constant
        "ZC,n_face": UxConstantFaceConstantZC,
        # (ZC,n_node): node/corner laterally, layer centers vertically — barycentric lateral & piecewise constant vertical
        "ZC,n_node": UxLinearNodeConstantZC,
        # (ZC,n_edge): edge-center laterally, layer centres vertically — piecewise constant
        "ZC,n_edge": UxConstantEdgeConstantZC,
        # (ZG,n_node): node/corner laterally, layer interfaces vertically — barycentric lateral & linear vertical
        "ZG,n_node": UxLinearNodeLinearZF,
        # (ZG,n_face): face-center laterally, layer interfaces vertically — piecewise constant lateral & linear vertical
        "ZG,n_face": UxConstantFaceLinearZF,
        # (ZG,n_edge): edge-center laterally, layer interfaces vertically — piecewise constant lateral & linear vertical
        "ZG,n_edge": UxConstantEdgeLinearZF,
    }
    # Extract only spatial dimensions, neglecting time
    da_spatial_dims = tuple(d for d in da.dims if d not in ("time",))
    if len(da_spatial_dims) != 2:
        raise ValueError(
            "Fields on unstructured grids must have two spatial dimensions, one vertical (ZG or ZC) and one lateral (n_face, n_edge, or n_node)"
        )

    # Construct key (string) for mapping to interpolator
    # Find vertical and lateral tokens
    vdim = None
    ldim = None
    for d in da_spatial_dims:
        if d in ("ZG", "ZC"):
            vdim = d
        if d in ("n_face", "n_node", "n_edge"):
            ldim = d
    # Map to supported interpolators
    if vdim and ldim:
        key = f"{vdim},{ldim}"
        if key in supported_uxinterp_mapping.keys():
            return supported_uxinterp_mapping[key]

    return None


def _is_bgrid(ds: xr.Dataset, metadata: sgrid.SGrid2DMetadata, components: Sequence[str]) -> bool:
    """Check if the velocities are on a B-grid (e.g., MOM5).

    We assume that, on a B-grid:

    1. U and V are on the same dimensions (like on an A-grid);
    2. U and V are on the horizontal nodes (the corners of the cells);
    3. W is on the horizontal faces (the centres of the cells), so not at the same horizontal location as U and V;
    4. U and V are on the vertical faces (the centres of the layers), while W is on the vertical nodes.

    Checks 1 and 2 hold on both A-grids and B-grids, so we need check 3 (if W is given) or check 4 (if W isn't
    given) to tell them apart. Without W and without a vertical axis (i.e., 2D velocities), a B-grid can't be told
    apart from an A-grid; that's fine, since both then use the same bilinear interpolation.
    """
    u, v = components[0], components[1]
    u_dims, v_dims = set(ds[u].dims), set(ds[v].dims)
    x, y = metadata.face_dimensions

    uv_on_same_dims = u_dims == v_dims
    uv_on_horizontal_nodes = {x.node, y.node} <= u_dims
    if not (uv_on_same_dims and uv_on_horizontal_nodes):
        return False

    if len(components) == 3:
        w_on_horizontal_faces = {x.face, y.face} <= set(ds[components[2]].dims)
        return w_on_horizontal_faces

    if metadata.vertical_dimensions is None:
        return False  # 2D velocities; use the A-grid interpolation
    z = metadata.vertical_dimensions[0]
    uv_on_vertical_faces = z.face != z.node and z.face in u_dims
    return uv_on_vertical_faces


def _is_cgrid(ds: xr.Dataset, u: str, v: str) -> bool:
    # U and V on different dimensions means they are staggered, as on a C-grid
    return set(ds[u].dims) != set(ds[v].dims)


def _get_time_interval(data: xr.DataArray | ux.UxDataArray) -> TimeInterval | None:
    if "time" not in data or data["time"].size == 1:
        return None

    return TimeInterval(data.time.values[0], data.time.values[-1])


def _assert_valid_uxdataarray(data: ux.UxDataArray):
    """Verifies that all the required attributes are present in the xarray.DataArray or
    uxarray.UxDataArray object.
    """
    # Validate dimensions
    if not ("ZG" in data.dims or "ZC" in data.dims):
        raise ValueError(
            "Field is missing a 'ZG' or 'ZC' dimension in the field's metadata. "
            "This attribute is required for xarray.DataArray objects."
        )

    if "time" not in data.dims:
        raise ValueError(
            "Field is missing a 'time' dimension in the field's metadata. "
            "This attribute is required for xarray.DataArray objects."
        )


def _assert_has_time_coordinate(da: xr.DataArray) -> None:
    if da.shape[0] > 1:
        if "time" not in da.coords:
            raise ValueError("Field data is missing a 'time' coordinate.")
        times = da["time"].values
        if not np.all(times[1:] > times[:-1]):
            raise ValueError(f"Time dimension of {da.name} is not strictly increasing")
    return
