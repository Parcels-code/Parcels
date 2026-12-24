from __future__ import annotations

import sys
from collections.abc import Iterable
from types import ModuleType
from typing import IO, TYPE_CHECKING, Any

import array_api_compat.numpy
import cf_xarray  # noqa: F401
import xarray as xr
from typing_extensions import deprecated

import parcels._typing as ptyping
from parcels._core.field import Field, VectorField
from parcels._core.mesh import FlatMesh, SphericalMesh
from parcels._core.model import (
    ModelData,
    StructuredModelData,
    UnstructuredModelData,
    create_empty_constant_field_model,
)
from parcels._core.statuscodes import CalendarError
from parcels._core.utils.string import _assert_str_and_python_varname
from parcels._core.utils.time import TimeInterval, get_datetime_type_calendar
from parcels._core.utils.time import is_compatible as datetime_is_compatible
from parcels._python import NOTSET, NotSetType
from parcels._repr_utils import fieldset_describe, fieldset_repr
from parcels.interpolators import (
    XConstantField,
)

if TYPE_CHECKING:
    import uxarray as ux

    from parcels._core.basegrid import BaseGrid
    from parcels._typing import TimeLike
__all__ = ["FieldSet"]


class FieldSet:
    """FieldSet class that holds hydrodynamic data needed to execute particles.

    Parameters
    ----------
    models : list of ModelData
        Model data objects containing the field data and grid metadata used to
        construct this FieldSet.

    Notes
    -----
    In xarray terminology, a Dataset holds multiple DataArray objects. In
    uxarray terminology, a UxDataset holds multiple UxDataArray objects. Each
    DataArray is a field associated with its own dimensions and coordinates.

    A (Ux)Dataset object is associated with a single mesh, which can have multiple
    types of "points" (multiple "grids") (e.g. for UxDataSets, these are "face_lon",
    "face_lat", "node_lon", "node_lat", "edge_lon", "edge_lat"). Each (Ux)DataArray is
    registered to a specific set of points on the mesh.

    For UxDataset objects, each `UXDataArray.attributes` field dictionary contains
    the necessary metadata to help determine which set of points a field is registered
    to and what parent model the field is associated with. Parcels uses this metadata
    during execution for interpolation.  Each `UXDataArray.attributes` field dictionary
    must have:
    * "location" key set to "face", "node", or "edge" to define which pairing of points a field is associated with.
    * "mesh" key to define which parent model the fields are associated with (e.g. "fesom_mesh", "icon_mesh")

    """

    def __init__(self, models: list[ModelData]):
        if models == []:
            raise ValueError("List of models can't be empty.")
        for model in models:
            if not isinstance(model, ModelData):
                raise ValueError(f"Expected `model` to be a ModelData object. Got {model}")

        self.models = models
        namespace: ModuleType | None = None
        for model in models:
            if model._xp is None:
                continue
            if namespace is None:
                namespace = model._xp
            elif model._xp is not namespace:
                raise TypeError(
                    "All models of a FieldSet have to hold their field data in the same array library, but they hold it in "
                    f"{namespace.__name__} and {model._xp.__name__}."
                )
        self.constant_model: StructuredModelData | None = None
        self._fields: dict[str, Field | VectorField] | None = None
        self.reconstruct_fields()
        assert_compatible_calendars(self.fields.values())
        self.context: dict[str, float] = {}
        assert_models_have_same_mesh(self.models)
        assert_models_have_same_vertical_units(self)
        # Wrap dask-backed field data in chunk caches by default. A model that is already wrapped (e.g. one that another
        # FieldSet holds too, after `+`) keeps its caches and the settings it was wrapped with.
        for model in self.models:
            if not model._holds_chunk_cached_arrays():
                model.to_chunk_cached_arrays()

    @property
    def mesh(self) -> FlatMesh | SphericalMesh:
        """Mesh used by all models in the FieldSet."""
        return self.models[0].mesh

    @property
    def vertical_units(self) -> str | None:
        """Vertical units used by all models in the FieldSet."""
        for model in self.models:
            units = model.vertical_units
            if units is not None:
                return units
        return None

    def __setattr__(self, name, value):
        """Set field attribute by name. If context exists and name in context, raise error to prevent overwriting context variable."""
        context = self.__dict__.get("context")

        if context is not None and name in context:
            raise AttributeError(f"Cannot assign '{name}' directly. Use fieldset.context['{name}'] instead.")
        # Handle setting of attributes not in context per default
        super().__setattr__(name, value)

    @property
    def fields(self) -> dict[str, Field | VectorField]:
        """Dictionary of scalar and vector fields constructed by the models."""
        if self._fields is None:
            self.reconstruct_fields()
        assert self._fields is not None
        return self._fields

    def reconstruct_fields(self) -> None:
        """Reconstruct the Fields and VectorFields contained in the FieldSet from the models."""
        fields = []
        for model in self.models:
            fields += model.construct_fields()
        if self.constant_model is not None:
            fields += self.constant_model.construct_fields()
        self._fields = {f.name: f for f in fields}
        for field in self._fields.values():
            if isinstance(field, Field):
                field.igrid = self.gridset.index(field.grid)

    def __getattr__(self, name: str) -> Any:
        """Get the field by name. If the field is not found, check if it's a context variable."""
        if name in self.fields:
            return self.fields[name]
        elif name in self.context:
            return self.context[name]
        else:
            raise AttributeError(f"FieldSet has no attribute '{name}'")

    def __add__(self, other: FieldSet) -> FieldSet:
        if not isinstance(other, FieldSet):
            return NotImplemented
        assert_compatible_fieldsets(self, other)
        combined = FieldSet(self.models + other.models)
        combined.context = {**self.context, **other.context}
        # Carry over constant model
        if self.constant_model is not None and other.constant_model is not None:
            # Merge data variables from both constant models into one
            combined.constant_model = self.constant_model
            for name in other.constant_model.scalar_field_names:
                combined.constant_model.data[name] = other.constant_model.data[name]
        elif self.constant_model is not None or other.constant_model is not None:
            combined.constant_model = self.constant_model or other.constant_model

        combined.reconstruct_fields()
        return combined

    def __repr__(self):
        return fieldset_repr(self)

    @property
    def time_interval(self) -> TimeInterval | None:
        """Returns the valid executable time interval of the FieldSet,
        which is the overlap of the time intervals of all fields
        in the FieldSet.
        """
        time_intervals: list[TimeInterval] = []
        for model in self.models:
            time_interval = model.time_interval
            if time_interval is not None:
                time_intervals.append(time_interval)
        if len(time_intervals) == 0:  # All fields are constant fields
            return None

        overlap: TimeInterval | None = time_intervals[0]
        for time_interval in time_intervals[1:]:
            if overlap is None:
                return None
            overlap = overlap.intersection(time_interval)

        return overlap

    @deprecated(
        "FieldSet.to_windowed_arrays() is deprecated and will be removed in the next release; "
        "the WindowedArray backend no longer exists. Falling back to FieldSet.to_chunk_cached_arrays(). "
        "Call FieldSet.to_chunk_cached_arrays() directly to silence this warning.",
        category=FutureWarning,
    )
    def to_windowed_arrays(self, *, max_levels: int | None = None):
        """Deprecated: use :meth:`to_chunk_cached_arrays` instead.

        The WindowedArray backend has been removed. This method now emits a
        ``FutureWarning`` and forwards to :meth:`to_chunk_cached_arrays` with its
        default settings. It will be removed in the next release.

        Parameters
        ----------
        max_levels : int, optional
            Ignored. Accepted only so that existing calls keep working.

        Returns
        -------
        FieldSet
            ``self``, to allow chaining.
        """
        return self.to_chunk_cached_arrays()

    def to_chunk_cached_arrays(
        self, *, max_cache_bytes: int = 600_000_000, parallel: bool = True, prefetch: bool = True
    ):
        """Wrap dask-backed field data in chunk-level LRU caches.

        Replaces each dask-backed data variable's internal storage with a
        :class:`~parcels._chunk_cached_array.ChunkCachedArray`. Delegates to each
        underlying model; repeated vectorized ``.isel()`` calls then hit an
        in-memory LRU cache instead of recomputing dask task graphs. NumPy-backed
        (eager) fields are left unchanged.

        A FieldSet wraps its dask-backed field data with the default settings when
        it is created, so call this only to change the settings: field data that
        is already wrapped is wrapped again with the settings given here, which
        resets its caches.

        Parameters
        ----------
        max_cache_bytes : int, optional
            Maximum cache size in bytes, per variable. Defaults to 600 MB.
        parallel : bool, optional
            Download all missing chunks as one Dask compute batch. Defaults to True.
            Dask is limited to one internal worker per batch.
        prefetch : bool, optional
            While kernels are executed, download the next time chunk in the background. Defaults to True.

        Returns
        -------
        FieldSet
            ``self``, to allow chaining.
        """
        for model in self._models_with_constant_model():
            model.to_chunk_cached_arrays(max_cache_bytes=max_cache_bytes, parallel=parallel, prefetch=prefetch)
        return self

    def to_dask_arrays(self):
        """Restore dask-backed field data that was wrapped in chunk-level LRU caches.

        Inverse of :meth:`to_chunk_cached_arrays`, which is applied by default
        when a FieldSet is created. Use this to run with plain dask arrays,
        e.g. with a ``dask.distributed`` Client. Delegates to each underlying
        model; field data that is not a ``ChunkCachedArray`` is left unchanged,
        so re-invoking is safe.

        Returns
        -------
        FieldSet
            ``self``, to allow chaining.
        """
        for model in self._models_with_constant_model():
            model.to_dask_arrays()
        return self

    def to_numpy_arrays(self):
        """Load all field data into memory as NumPy arrays.

        Field data held in dask arrays (also those wrapped in chunk-level LRU caches by
        :meth:`to_chunk_cached_arrays`) is computed, and field data held in CuPy is copied to the host.
        All field data then has to fit in memory. Call this before creating a :class:`parcels.ParticleSet`,
        which holds its particle data in the array library of the field data.

        Returns
        -------
        FieldSet
            ``self``, to allow chaining.
        """
        for model in self._models_with_constant_model():
            model.to_numpy_arrays()
        return self

    def to_cupy_arrays(self):
        """Copy all field data to the GPU as CuPy arrays, so that simulations run on the GPU.

        Field data held in dask arrays (also those wrapped in chunk-level LRU caches by
        :meth:`to_chunk_cached_arrays`) is computed first, so all field data has to fit in the memory of the GPU.
        Call this before creating a :class:`parcels.ParticleSet`, which holds its particle data in the array
        library of the field data. Needs CuPy; see the GPU acceleration guide for how to install it.

        Returns
        -------
        FieldSet
            ``self``, to allow chaining.
        """
        for model in self._models_with_constant_model():
            model.to_cupy_arrays()
        return self

    def _models_with_constant_model(self) -> list[ModelData]:
        if self.constant_model is None:
            return list(self.models)
        return [*self.models, self.constant_model]

    def add_constant_field(self, name: str, value):
        """Wrapper function to add a Field that is constant in space,
           useful e.g. when using constant horizontal diffusivity

        Parameters
        ----------
        name : str
            Name of the :class:`parcels.field.Field` object to be added
        value :
            Value of the constant field
        """
        if self.constant_model is None:
            self.constant_model = create_empty_constant_field_model(self.mesh)

        self.constant_model.data[name] = (["time", "ZG", "lat", "lon"], self._xp.full((1, 1, 1, 1), value))
        self.constant_model._set_xp_from_field_data()

        self.reconstruct_fields()
        field = getattr(self, name)
        field.interp_method = XConstantField()
        assert_models_have_same_mesh(self.models)

    def add_context(self, name, value):
        """Add context variable to the FieldSet.

        Parameters
        ----------
        name : str
            Name of the context variable
        value :
            Value of the context variable

        """
        _assert_str_and_python_varname(name)

        if name in self.context:
            raise ValueError(f"FieldSet already has a context with name '{name}'")
        self.context[name] = value

    @property
    def _xp(self) -> ModuleType:
        """The namespace of the array library that holds field data of every model in the fieldset.

        NumPy when no model has fields.
        """
        for model in self.models:
            if model._xp is not None:
                return model._xp
        return array_api_compat.numpy

    @property
    def gridset(self) -> list[BaseGrid]:
        """List of unique grids used by fields in the FieldSet."""
        grids = []
        for field in self.fields.values():
            if field.grid not in grids:
                grids.append(field.grid)
        return grids

    @classmethod
    def from_ugrid_conventions(
        cls,
        ds: ux.UxDataset,
        mesh: SphericalMesh | None = None,
        vector_fields: ptyping.VectorFields | NotSetType = NOTSET,
    ):
        """Create a FieldSet from a Parcels compliant uxarray.UxDataset.

        This is the primary ingestion method in Parcels for structured grid datasets.

        The main requirements for a uxDataset are naming conventions for vertical grid dimensions & coordinates

          ZG - Name for coordinate and dimension for vertical positions at layer interfaces
          ZC - Name for coordinate and dimension for vertical positions at layer centers

        The ``ZG`` coordinate must have a ``positive`` attribute specifying ``"up"`` or ``"down"``.

        Parameters
        ----------
        ds : uxarray.UxDataset
            uxarray.UxDataset as obtained from the uxarray package but with appropriate named vertical dimensions
        mesh : FlatMesh or SphericalMesh, optional
            Mesh object indicating the type of mesh coordinates used during velocity interpolation, e.g.
            ``FlatMesh()`` or ``SphericalMesh(radius=...)``. Default is None, in which case the mesh type will be
            inferred from the units of the ``node_lon`` and ``node_lat`` coordinates of the grid.
        vector_fields : Mapping[str, tuple[str, ...]], optional
            Mapping of vector field names to tuples of component variable names in the dataset.
            For example, ``{"UV": ("U", "V"), "UVW": ("U", "V", "W")}``.
            If omitted (default), vector fields are auto-discovered from standard variable names (``U``/``V``/``W``).

        Returns
        -------
        FieldSet
            FieldSet object containing the fields from the dataset that can be used for a Parcels simulation.

        Notes
        -----
        See https://ugrid-conventions.github.io/ugrid-conventions/ for more information on the UGRID conventions.
        """
        model = UnstructuredModelData.from_ugrid_conventions(ds, mesh=mesh, vector_fields=vector_fields)
        return cls([model])

    @classmethod
    def from_sgrid_conventions(
        cls,
        ds: xr.Dataset,
        mesh: SphericalMesh | None = None,
        vector_fields: ptyping.VectorFields | NotSetType = NOTSET,
        skip_field_data_validation: bool = False,
    ):
        """Create a FieldSet from a dataset using SGRID convention metadata.

        This is the primary ingestion method in Parcels for structured grid datasets.

        Assumes that U, V, (and optionally W) variables are named 'U', 'V', and 'W' in the dataset.
        If a vertical axis is present, its ``depth`` coordinate must have a ``positive`` attribute
        specifying ``"up"`` or ``"down"``.

        Parameters
        ----------
        ds : xarray.Dataset
            xarray.Dataset with SGRID convention metadata.
        mesh : FlatMesh or SphericalMesh, optional
            Mesh object indicating the type of mesh coordinates used during
            velocity interpolation, e.g. ``FlatMesh()`` or ``SphericalMesh(radius=...)``.
            Default is None, in which case the mesh type will be inferred
            from the units of the dataset coordinates.
        vector_fields : Mapping[str, tuple[str, ...]], optional
            Mapping of vector field names to tuples of component variable names in the dataset.
            For example, ``{"UV": ("U", "V"), "UVW": ("U", "V", "W")}``.
            If omitted (default), vector fields are auto-discovered from standard variable names (``U``/``V``/``W``).
        skip_field_data_validation : bool, optional
            If True, skip validation of the field data. This can be useful for performance reasons, but may lead to unexpected behavior if the field data is invalid. Default is False.

        Returns
        -------
        FieldSet
            FieldSet object containing the fields from the dataset that can be used for a Parcels simulation.

        Notes
        -----
        This method uses the SGRID convention metadata to parse the grid structure
        and create appropriate Fields for a Parcels simulation. The dataset should
        contain a variable with 'cf_role' attribute set to 'grid_topology'.

        See https://sgrid.github.io/sgrid/ for more information on the SGRID conventions.
        """
        model = StructuredModelData.from_sgrid_conventions(
            ds, mesh=mesh, vector_fields=vector_fields, skip_field_data_validation=skip_field_data_validation
        )
        return cls([model])

    def describe(self, buf: IO | None = None) -> None:
        """
        Summary of a FieldSet including available Fields, associated
        interpolators, and context values.

        Parameters
        ----------
        buf : file-like, default: sys.stdout
            writable buffer
        """
        if buf is None:
            buf = sys.stdout
        assert buf is not None

        buf.write(fieldset_describe(self))


def assert_compatible_fieldsets(left: FieldSet, right: FieldSet) -> None:
    """Assert that two FieldSets can be combined without name conflicts.

    Parameters
    ----------
    left, right : FieldSet
        The two FieldSets to check.

    Raises
    ------
    ValueError
        If the FieldSets share field names or constant names.
    """
    common_fields = set(left.fields) & set(right.fields)
    if common_fields:
        raise ValueError(
            f"Cannot add FieldSets that have field names in common. Duplicate field names are: {sorted(common_fields)}"
        )

    common_context = set(left.context) & set(right.context)
    if common_context:
        raise ValueError(
            f"Cannot add FieldSets that have context value names in common. Duplicate context value names are: {sorted(common_context)}"
        )


class IncompatibleMeshesException(Exception): ...


def assert_models_have_same_mesh(models: list[ModelData]):
    if models == []:
        return

    first_mesh = None
    for i, model in enumerate(models):
        if first_mesh is None:
            first_mesh = model.mesh
            continue

        if model.mesh != first_mesh:
            raise IncompatibleMeshesException(
                f"All ModelData objects must have the same meshes. ModelData at index 0 has a mesh of {first_mesh!r} while ModelData at index {i} has mesh {model.mesh!r} "
            )


class IncompatibleVerticalUnitsException(ValueError): ...


def assert_models_have_same_vertical_units(fieldset: FieldSet):
    vertical_units: set[str | None] = {fieldset.vertical_units}
    for model in fieldset.models:
        units = model.vertical_units
        if units is not None:
            vertical_units.add(units)

    if len(vertical_units) > 1:
        raise IncompatibleVerticalUnitsException(
            f"All grids in a FieldSet must use the same vertical units. "
            f"Got {sorted(vertical_units, key=lambda unit: unit or '')!r}"
        )


def assert_compatible_calendars(fields: Iterable[Field | VectorField]):
    time_intervals = [f.time_interval for f in fields if f.time_interval is not None]

    if len(time_intervals) == 0:  # All time intervals are none
        return

    reference_datetime_object = time_intervals[0].left

    for field in fields:
        if field.time_interval is None:
            continue

        if not datetime_is_compatible(reference_datetime_object, field.time_interval.left):
            msg = _format_calendar_error_message(field, reference_datetime_object)
            raise CalendarError(msg)


def _datetime_to_msg(example_datetime: TimeLike) -> str:
    datetime_type, calendar = get_datetime_type_calendar(example_datetime)
    msg = str(datetime_type)
    if calendar is not None:
        msg += f" with cftime calendar {calendar}'"
    return msg


def _format_calendar_error_message(field: Field | VectorField, reference_datetime: TimeLike) -> str:
    return f"Expected field {field.name!r} to have calendar compatible with datetime object {_datetime_to_msg(reference_datetime)}. Got field with calendar {_datetime_to_msg(field.time_interval.left)}. Have you considered using xarray to update the time dimension of the dataset to have a compatible calendar?"
