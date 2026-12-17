from collections.abc import Hashable, Sequence
from functools import cached_property
from typing import Any, Literal, cast, overload

import array_api_compat.numpy
import numpy as np
import numpy.typing as npt
import xarray as xr
from dask import is_dask_collection

import parcels._sgrid as sgrid
import parcels._typing as ptyping
from parcels._chunk_cached_array import ChunkCachedArray
from parcels._core.basegrid import BaseGrid
from parcels._core.index_search import _search_1d_array, _search_1d_columns, _search_indices_curvilinear_2d
from parcels._core.mesh import BaseMesh, is_spherical
from parcels._core.utils.array_backend import array_namespace
from parcels._sgrid.accessor import _get_dim_to_axis_mapping, get_dim_position
from parcels.interpolators import VerticalCoordinateInterpolator, XVerticalCoordinateConstant, XVerticalCoordinateLinear

_FIELD_DATA_ORDERING: tuple[ptyping.XgcmAxisDirection, ...] = ("T", "Z", "Y", "X")
_XGRID_AXES_ORDERING: tuple[ptyping.XgridAxis, ...] = ("Z", "Y", "X")


def get_cell_count_along_dim(ds: xr.Dataset, fnp: sgrid.FaceNodePadding) -> int:
    if fnp.node in ds.dims:
        n_nodes = ds.sizes[fnp.node]
    else:
        n_nodes = sgrid.get_n_nodes(ds.sizes[fnp.face], fnp.padding)

    # N nodes define N - 1 searchable intervals; a singleton axis still uses index 0.
    return max(1, n_nodes - 1)


def get_time(ds: xr.Dataset, time_dim: str) -> npt.NDArray:
    return ds[time_dim].values


def _get_xgrid_axes(metadata: sgrid.SGrid2DMetadata, ds_dims: set[str]) -> list[ptyping.XgridAxis]:
    dim_to_axis = _get_dim_to_axis_mapping(metadata)
    present = {axis for dim, axis in dim_to_axis.items() if dim in ds_dims}
    return sorted(present, key=_XGRID_AXES_ORDERING.index)


def assert_all_field_dims_have_axis(da: xr.DataArray, metadata: sgrid.SGrid2DMetadata) -> None:
    mock_dim_to_axis = {f"mock{ax}": ax for ax in _FIELD_DATA_ORDERING}
    dim_to_axis = _get_dim_to_axis_mapping(metadata) | {"time": "T"} | mock_dim_to_axis
    ax_dims = [(dim_to_axis.get(str(dim)), str(dim)) for dim in da.dims]

    for ax, dim_name in ax_dims:
        if ax is None:
            raise ValueError(
                f'Dimension "{dim_name}" has no axis attribute. '
                f'HINT: You may want to add an {{"axis": A}} to your DataSet["{dim_name}"], where A is one of "X", "Y", "Z" or "T"'
            )

    seen_axes: dict[str, str] = {}
    for ax, dim_name in ax_dims:
        assert ax is not None
        if ax in seen_axes:
            raise ValueError(
                f"Two dimensions ({dim_name!r} and {seen_axes[ax]!r}) provide values in the axis direction {ax!r}. "
                "This is not possible, a field cannot have two dimensions on a single axis."
            )
        seen_axes[ax] = dim_name
    assert len(ax_dims) <= 4, (
        "The input dataset appears to have more than 4 dimensions after conversion. Execution should never reach this point. Please file an issue sharing more about your input dataset."
    )
    return


def _transpose_xfield_data_to_tzyx(da: xr.DataArray, sgrid_metadata: sgrid.SGrid2DMetadata) -> xr.DataArray:
    """
    Transpose a DataArray of any shape into a 4D array of order TZYX. Uses SGRID metadata to determine
    the axes, and inserts mock dimensions of size 1 for any axes not present in the DataArray.
    """
    dim_to_axis = _get_dim_to_axis_mapping(sgrid_metadata) | {"time": "T"}

    # filter to only dims in da
    dim_to_axis = {dim: axis for dim, axis in dim_to_axis.items() if dim in da.dims}

    if dim_to_axis == {}:
        # Assuming its a 1D constant field (hence has no axes)
        assert da.shape == (1, 1, 1, 1)
        return da.rename({old_dim: f"mock{axis}" for old_dim, axis in zip(da.dims, _FIELD_DATA_ORDERING, strict=True)})

    # All dimensions must be associated with an axis in the grid
    if set(dim_to_axis) != set(da.dims):
        dims_not_on_grid = set(da.dims) - set(dim_to_axis)
        raise ValueError(
            f"DataArray {da.name!r} with dims {da.dims} has dimensions {dims_not_on_grid} that are not associated with a direction on the provided grid."
        )

    axes_not_in_field = set(_FIELD_DATA_ORDERING).difference(set(dim_to_axis.values()))

    mock_dims_to_create = {}
    for ax in axes_not_in_field:
        mock_dims_to_create[f"mock{ax}"] = 1
        dim_to_axis[f"mock{ax}"] = ax

    if mock_dims_to_create:
        da = da.expand_dims(mock_dims_to_create, create_index_for_new_dim=False)
        da = da.assign_coords({dim: (dim, [0], {"axis": dim_to_axis[dim]}) for dim in mock_dims_to_create})

    ax_dims = sorted(dim_to_axis.items(), key=lambda x: _FIELD_DATA_ORDERING.index(x[1]))

    return da.transpose(*[ax_dim[0] for ax_dim in ax_dims])


class XGrid(BaseGrid):
    """Class representing a structured grid in Parcels.

    This class provides methods and properties required for indexing and interpolating on a structured grid.
    Grid topology is derived directly from SGRID metadata attached to the dataset.

    Parameters
    ----------
    model_data : xarray.Dataset
        SGRID-compliant dataset containing grid and field metadata.
    mesh : FlatMesh or SphericalMesh
        Mesh used for coordinate calculations.

    Notes
    -----
    Assumptions:
    - If using Parcels in the context of a spatially periodic simulation, the provided grid already has a halo

    """

    def __init__(self, model_data: xr.Dataset, mesh: ptyping.TMesh):
        if not isinstance(mesh, BaseMesh):
            raise TypeError(f"mesh must be a FlatMesh or SphericalMesh object. Got {mesh=!r}")
        self.sgrid_metadata = model_data.sgrid.metadata
        self._ds = model_data
        self.mesh = mesh
        self._spatialhash = None
        self._z_interp_method: VerticalCoordinateInterpolator | None = None
        ds = model_data

        axes = self.axes
        if len(set(axes) & {"X", "Y"}) > 0:  # TODO also support grids with only lon or lat (see #2054)
            if self.sgrid_metadata.node_coordinates is None:
                raise ValueError("SGRID metadata must define 'node_coordinates' for a grid with horizontal axes.")
            x_coordinate_name, y_coordinate_name = self.sgrid_metadata.node_coordinates
            missing_coordinates = [name for name in (x_coordinate_name, y_coordinate_name) if name not in ds]
            if missing_coordinates:
                raise ValueError(
                    f"SGRID metadata references node coordinates {missing_coordinates}, which are not present in the dataset."
                )
            ds = ds.set_coords([x_coordinate_name, y_coordinate_name])
            assert_valid_lat_lon(ds[y_coordinate_name], ds[x_coordinate_name], self.sgrid_metadata)

        self._ds = ds

        if "Z" in axes:
            if "vertical_dimensions_dim1" in ds:
                self._z_coord = ds["vertical_dimensions_dim1"]
            elif "ZG" in ds:
                self._z_coord = ds["ZG"]
            else:
                raise ValueError(
                    "No vertical coordinate found in the dataset. Expected 'vertical_dimensions_dim1' or 'ZG'."
                )

            if self._z_coord.ndim not in (1, 4):
                raise ValueError(f"ZG must be a 1D or 4D array of vertical coordinates, got {self._z_coord.ndim}D")
            if self._z_coord.ndim == 4:
                self._init_time_varying_z()
            else:
                assert_valid_z(self._z_coord)

    def _init_time_varying_z(self) -> None:
        """Checks the dims of a time-varying (4D) ZG and assigns its default z_interp_method."""
        assert self.sgrid_metadata.vertical_dimensions is not None
        vertical_dim = self.sgrid_metadata.vertical_dimensions[0].node

        fnp_x, fnp_y = self.sgrid_metadata.face_dimensions
        face_registered_dims = ("time", vertical_dim, fnp_y.face, fnp_x.face)
        node_registered_dims = ("time", vertical_dim, fnp_y.node, fnp_x.node)

        if set(self.z.dims) not in (set(face_registered_dims), set(node_registered_dims)):
            raise ValueError(
                f"A 4D ZG must have dims {face_registered_dims} (cell centres) or {node_registered_dims} "
                f"(cell corners), in any order, got {self.z.dims}"
            )

        self._z_coord = _transpose_xfield_data_to_tzyx(self.z, self.sgrid_metadata)

        if is_dask_collection(self._z_coord.data):
            self._z_coord.variable._data = cast(
                Any,
                ChunkCachedArray(self._z_coord.data, max_cache_bytes=600_000_000, array_module=array_api_compat.numpy),
            )

        self.z_interp_method = XVerticalCoordinateLinear()

    # def __repr__(self):
    #     return xgrid_repr(self)

    @property
    def axes(self) -> list[ptyping.XgridAxis]:
        return _get_xgrid_axes(self.sgrid_metadata, {str(dim) for dim in self._ds.dims})

    @property
    def z_interp_method(self) -> VerticalCoordinateInterpolator | None:
        """The ``VerticalCoordinateInterpolator`` used during the particle search to build each particle's z column.
        Unlike a field's ``interp_method``, it is shared by every field on this grid.
        """
        return self._z_interp_method

    @z_interp_method.setter
    def z_interp_method(self, value: VerticalCoordinateInterpolator):
        if not isinstance(value, VerticalCoordinateInterpolator):
            raise ValueError(f"z_interp_method must be a `VerticalCoordinateInterpolator` object. Got {type(value)=!r}")
        if self.z.ndim != 4:
            raise ValueError("z_interp_method can only be set on a grid with a time-varying (4D) z")
        fnp_x, fnp_y = self.sgrid_metadata.face_dimensions
        cell_centre_dims = (fnp_y.face, fnp_x.face)
        if isinstance(value, XVerticalCoordinateConstant) and self.z.dims[-2:] != cell_centre_dims:
            raise ValueError(
                f"XVerticalCoordinateConstant needs ZC on the cell centres {cell_centre_dims}, got dims {self.z.dims}"
            )
        self._z_interp_method = value

    @property
    def lon(self):
        """Longitude coordinate values for the structured grid."""
        if "X" not in self.axes:
            return np.zeros(1)
        x_coordinate_name = self.sgrid_metadata.node_coordinates[0]
        # ensure lon is loaded into memory for dask-backed datasets, as it is used in the search method
        if is_dask_collection(self._ds[x_coordinate_name].data):
            self._ds[x_coordinate_name].load()
        return self._ds[x_coordinate_name].values

    @property
    def lat(self):
        """Latitude coordinate values for the structured grid."""
        if "Y" not in self.axes:
            return np.zeros(1)
        y_coordinate_name = self.sgrid_metadata.node_coordinates[1]
        # ensure lat is loaded into memory for dask-backed datasets, as it is used in the search method
        if is_dask_collection(self._ds[y_coordinate_name].data):
            self._ds[y_coordinate_name].load()
        return self._ds[y_coordinate_name].values

    @property
    def z(self):
        """Vertical coordinate array for the structured grid."""
        if "Z" not in self.axes:
            return np.zeros(1)
        # Only load 1D z for dask-backed datasets
        if self._z_coord.ndim == 1 and is_dask_collection(self._z_coord.data):
            self._z_coord.load()
        return self._z_coord

    @property
    def depth_positive_direction(self) -> str:
        """Direction of positive vertical coordinates."""
        if "Z" not in self.axes:
            return "up"
        return self.z.attrs["positive"]

    @property
    def _datetimes(self):
        if "time" not in self._ds.dims:
            return np.zeros(1)
        return get_time(self._ds, "time")

    @property
    def time(self):
        """Grid time coordinate converted to floating-point seconds."""
        return self._datetimes.astype(np.float64) / 1e9

    @property
    def deg2m(self) -> float:
        """Metres per degree of arc for this grid's mesh."""
        if is_spherical(self.mesh):
            return self.mesh.deg2m
        return 1.0

    @cached_property
    def xdim(self) -> int:
        """Number of grid points along the X axis."""
        return self.get_axis_dim("X")

    @cached_property
    def ydim(self) -> int:
        """Number of grid points along the Y axis."""
        return self.get_axis_dim("Y")

    @cached_property
    def zdim(self) -> int:
        """Number of grid points along the Z axis."""
        return self.get_axis_dim("Z")

    @overload
    def get_axis_dim(self, axis: Literal["X"]) -> int: ...

    @overload
    def get_axis_dim(self, axis: Literal["Y"]) -> int: ...

    @overload
    def get_axis_dim(self, axis: Literal["Z"]) -> int: ...

    @overload
    def get_axis_dim(self, axis: str) -> int: ...

    def get_axis_dim(self, axis: str) -> int:
        if axis not in self.axes:
            raise ValueError(f"Axis {axis!r} is not part of this grid. Available axes: {self.axes}")

        fnp_x, fnp_y = self.sgrid_metadata.face_dimensions
        if axis == "X":
            return get_cell_count_along_dim(self._ds, fnp_x)
        if axis == "Y":
            return get_cell_count_along_dim(self._ds, fnp_y)
        # axis == "Z"
        assert self.sgrid_metadata.vertical_dimensions is not None
        return get_cell_count_along_dim(self._ds, self.sgrid_metadata.vertical_dimensions[0])

    def localise(
        self, position: dict[ptyping.XgridAxis, dict[str, np.ndarray]], dims: list[str]
    ) -> dict[str, dict[str, np.ndarray]]:
        """
        Uses the grid context (i.e., the staggering of the grid) to convert a position relative
        to the f-points in the grid to a position relative to the staggered grid the array
        of interest is defined on.

        Uses dimensions of the DataArray to determine the staggered grid.

        WARNING: This API is unstable and subject to change in future versions.

        Parameters
        ----------
        position : dict
            A mapping of the axis to a dict with the arrays ``"index"`` and ``"bcoord"`` (barycentric
            coordinate) for the f-points in the grid, as returned by ``search``.
        dims : list[str]
            A list of dimension names that the DataArray is defined on. This is used to determine
            the staggering of the grid and which axis each dimension corresponds to.

        Returns
        -------
        dict[str, dict[str, np.ndarray]]
            A mapping of the dimension names to a dict with the arrays ``"index"`` and ``"bcoord"`` for
            the staggered grid the DataArray is defined on.

        Examples
        --------
        >>> position = {
        ...     "X": {"index": np.array([5]), "bcoord": np.array([0.51])},
        ...     "Y": {"index": np.array([10]), "bcoord": np.array([0.25])},
        ...     "Z": {"index": np.array([3]), "bcoord": np.array([0.75])},
        ... }
        >>> dims = ["time", "ZG", "YC", "XC"]
        >>> grid.localise(position, dims)
        {'ZG': {'index': array([3]), 'bcoord': array([0.75])}, 'YC': {'index': array([9]), 'bcoord': array([0.75])}, 'XC': {'index': array([5]), 'bcoord': array([0.01])}}
        """
        dim_to_axis = _get_dim_to_axis_mapping(self.sgrid_metadata)
        axis_to_var = {dim_to_axis[dim]: dim for dim in dims if dim in dim_to_axis}
        var_positions = {
            axis: get_dim_position(self.sgrid_metadata, dim)
            for axis, dim in axis_to_var.items()
            if axis in ("X", "Y", "Z")
        }
        return {
            axis_to_var[axis]: _convert_center_pos_to_fpoint(
                index=pos["index"],
                bcoord=pos["bcoord"],
                position=var_positions[axis],
                f_point_position=self._fpoint_info[axis],
            )
            for axis, pos in position.items()
            if axis in axis_to_var
        }

    # Copies, in the array library of the field data, of the arrays that searches use with particle data
    @cached_property
    def _xp_lon(self):
        assert self._xp is not None
        return self._xp.asarray(self.lon)

    @cached_property
    def _xp_lat(self):
        assert self._xp is not None
        return self._xp.asarray(self.lat)

    @cached_property
    def _xp_z(self):
        assert self._xp is not None
        return self._xp.asarray(self.z.values)

    def search(
        self,
        z: np.ndarray,
        y: np.ndarray,
        x: np.ndarray,
        ei: np.ndarray | None = None,
        ti: np.ndarray | None = None,
        tau: np.ndarray | None = None,
    ) -> dict[str, dict[str, np.ndarray]]:
        ds = self._ds
        x_coordinates: xr.DataArray | None = None
        if self.sgrid_metadata.node_coordinates is not None:
            x_coordinate_name, _ = self.sgrid_metadata.node_coordinates
            x_coordinates = ds[x_coordinate_name]

        xp = array_namespace(x)
        yi: np.ndarray | None
        xi: np.ndarray | None
        eta: np.ndarray
        xsi: np.ndarray
        if "X" not in self.axes or x_coordinates is None or x_coordinates.ndim == 1:
            if "Y" in self.axes:
                y_position = _search_1d_array(self._xp_lat, y)
                yi = y_position["index"]
                eta = y_position["bcoord"]
            else:
                yi, eta = xp.zeros(y.shape, dtype=int), xp.zeros(y.shape, dtype=float)

            if "X" in self.axes:
                x_position = _search_1d_array(self._xp_lon, x)
                xi = x_position["index"]
                xsi = x_position["bcoord"]
            else:
                xi, xsi = xp.zeros(x.shape, dtype=int), xp.zeros(x.shape, dtype=float)
        elif x_coordinates is not None and x_coordinates.ndim == 2:
            yi = None
            xi = None
            if ei is not None:
                axis_indices = self.unravel_index(ei)
                xi = axis_indices.get("X")
                yi = axis_indices.get("Y")

            horizontal = _search_indices_curvilinear_2d(self, y, x, yi, xi)
            yi = horizontal["Y"]["index"]
            eta = horizontal["Y"]["bcoord"]
            xi = horizontal["X"]["index"]
            xsi = horizontal["X"]["bcoord"]
        else:
            raise NotImplementedError("Searching in >2D lon/lat arrays is not implemented yet.")

        if "Z" in self.axes and self.z.ndim == 4:
            zi, zeta = self._search_time_varying_z(z, ti, tau, yi, eta, xi, xsi)
        elif "Z" in self.axes:
            z_position = _search_1d_array(self._xp_z, z)
            zi = z_position["index"]
            zeta = z_position["bcoord"]
        else:
            zi, zeta = xp.zeros(z.shape, dtype=int), xp.zeros(z.shape, dtype=float)

        assert yi is not None
        assert xi is not None
        return {
            "Z": {"index": zi, "bcoord": zeta},
            "Y": {"index": yi, "bcoord": eta},
            "X": {"index": xi, "bcoord": xsi},
        }

    def _search_time_varying_z(
        self,
        z: np.ndarray,
        ti: np.ndarray | None,
        tau: np.ndarray | None,
        yi: np.ndarray | None,
        eta: np.ndarray,
        xi: np.ndarray | None,
        xsi: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Vertical search of each particle in the z column built by the grid's z_interp_method."""
        assert yi is not None
        assert xi is not None
        found = (yi >= 0) & (xi >= 0)
        ti_array = np.asarray(ti if ti is not None else 0)
        tau_array = np.asarray(tau if tau is not None else 0.0)
        grid_positions = {
            "T": {
                "index": np.broadcast_to(ti_array, yi.shape)[found],
                "bcoord": np.broadcast_to(tau_array, yi.shape)[found],
            },
            "Y": {"index": yi[found], "bcoord": eta[found]},
            "X": {"index": xi[found], "bcoord": xsi[found]},
        }

        # Particles outside the grid are given a NaN z column for vertical searching
        columns = np.full((yi.size, self.z.shape[1]), np.nan)
        assert self.z_interp_method is not None
        columns[found] = self.z_interp_method.columns(grid_positions, self)
        z_position = _search_1d_columns(columns, z)
        zi = z_position["index"]
        zeta = z_position["bcoord"]

        # Particles outside the grid are given a 0 vertical index and a NaN vertical barycentric coordinate
        return np.where(found, zi, 0), np.where(found, zeta, np.nan)

    @cached_property
    def _fpoint_info(self) -> dict[ptyping.XgridAxis, sgrid.Padding]:
        """Returns a mapping of the spatial axes in the Grid to their Padding values (node positions)."""
        metadata = self.sgrid_metadata
        fnp_x, fnp_y = metadata.face_dimensions
        result: dict[ptyping.XgridAxis, sgrid.Padding] = {}
        axes = self.axes
        if "X" in axes:
            result["X"] = fnp_x.padding
        if "Y" in axes:
            result["Y"] = fnp_y.padding
        if "Z" in axes and metadata.vertical_dimensions:
            result["Z"] = metadata.vertical_dimensions[0].padding
        return result

    def get_axis_dim_mapping(self, dims: Sequence[Hashable]) -> dict[ptyping.XgridAxis, str]:
        """
        Maps xarray dimension names to their corresponding axis (X, Y, Z).

        WARNING: This API is unstable and subject to change in future versions.

        Parameters
        ----------
        dims : Sequence[Hashable]
            Sequence of xarray dimension names

        Returns
        -------
        dict[_XGRID_AXES, str]
            Dictionary mapping axes (X, Y, Z) to their corresponding dimension names

        Examples
        --------
        >>> grid.get_axis_dim_mapping(["time", "lat", "lon"])
        {'Y': 'lat', 'X': 'lon'}

        Notes
        -----
        Only returns mappings for spatial axes (X, Y, Z) that are present in the grid.
        """
        dim_to_axis = _get_dim_to_axis_mapping(self.sgrid_metadata)
        result = {}
        for dim in dims:
            axis = dim_to_axis.get(str(dim))
            if axis in self.axes:
                result[axis] = str(dim)
        return result


def get_axis_from_dim_name(metadata: sgrid.SGrid2DMetadata, dim: Hashable) -> ptyping.XgcmAxisDirection | None:
    """For a given dimension name in a grid, returns the direction axis it is on."""
    dim_to_axis = _get_dim_to_axis_mapping(metadata) | {"time": "T"}
    return cast(ptyping.XgcmAxisDirection | None, dim_to_axis.get(str(dim)))


def assert_all_dimensions_correspond_with_axis(da: xr.DataArray, metadata: sgrid.SGrid2DMetadata) -> None:
    dim_to_axis = _get_dim_to_axis_mapping(metadata)
    for dim in da.dims:
        if dim not in dim_to_axis:
            raise ValueError(
                f"Dimension {dim!r} for DataArray {da.name!r} with dims {da.dims} is not associated with a direction on the provided grid."
            )


def assert_valid_lat_lon(da_lat, da_lon, metadata: sgrid.SGrid2DMetadata):
    """
    Asserts that the provided longitude and latitude DataArrays are defined appropriately
    on the F points to match the internal representation in Parcels.

    - Longitude and latitude must be 1D or 2D (both must have the same dimensionality)
    - Both are defined on the node points (i.e., not the face/center)
    - If 1D:
      - Longitude is associated with the X axis
      - Latitude is associated with the Y axis
    - If 2D:
      - Lon and lat are defined on the same dimensions
      - Lon and lat are transposed such they're Y, X
    """
    assert_all_dimensions_correspond_with_axis(da_lon, metadata)
    assert_all_dimensions_correspond_with_axis(da_lat, metadata)

    for dim in da_lon.dims:
        if get_dim_position(metadata, dim) == "face":
            raise ValueError(
                f"Longitude DataArray {da_lon.name!r} with dims {da_lon.dims} is defined on the faces of the grid, but must be defined on the F nodes."
            )
    for dim in da_lat.dims:
        if get_dim_position(metadata, dim) == "face":
            raise ValueError(
                f"Latitude DataArray {da_lat.name!r} with dims {da_lat.dims} is defined on the faces of the grid, but must be defined on the F nodes."
            )

    if da_lon.ndim != da_lat.ndim:
        raise ValueError(
            f"Longitude DataArray {da_lon.name!r} with dims {da_lon.dims} and Latitude DataArray {da_lat.name!r} with dims {da_lat.dims} have different dimensionalities."
        )
    if da_lon.ndim not in (1, 2):
        raise ValueError(
            f"Longitude DataArray {da_lon.name!r} with dims {da_lon.dims} and Latitude DataArray {da_lat.name!r} with dims {da_lat.dims} must be 1D or 2D."
        )

    dim_to_axis = _get_dim_to_axis_mapping(metadata)

    if da_lon.ndim == 1:
        if dim_to_axis.get(da_lon.dims[0]) != "X":
            raise ValueError(
                f"Longitude DataArray {da_lon.name!r} with dims {da_lon.dims} is not associated with the X axis."
            )
        if dim_to_axis.get(da_lat.dims[0]) != "Y":
            raise ValueError(
                f"Latitude DataArray {da_lat.name!r} with dims {da_lat.dims} is not associated with the Y axis."
            )

        if not np.all(np.diff(da_lon.values) > 0):
            raise ValueError(
                f"Longitude DataArray {da_lon.name!r} with dims {da_lon.dims} must be strictly increasing."
            )
        if not np.all(np.diff(da_lat.values) > 0):
            raise ValueError(f"Latitude DataArray {da_lat.name!r} with dims {da_lat.dims} must be strictly increasing.")

    if da_lon.ndim == 2:
        if da_lon.dims != da_lat.dims:
            raise ValueError(
                f"Longitude DataArray {da_lon.name!r} with dims {da_lon.dims} and Latitude DataArray {da_lat.name!r} with dims {da_lat.dims} must be defined on the same dimensions."
            )

        lon_axes = [dim_to_axis.get(dim) for dim in da_lon.dims]
        if lon_axes != ["Y", "X"]:
            raise ValueError(
                f"Longitude DataArray {da_lon.name!r} with dims {da_lon.dims} and Latitude DataArray {da_lat.name!r} with dims {da_lat.dims} must be defined on the X and Y axes and transposed to have dimensions in order of Y, X."
            )


def assert_valid_z(da_z):
    if not np.all(np.diff(da_z.values) > 0):
        raise ValueError(
            f"ZG DataArray {da_z.name!r} with dims {da_z.dims} must be strictly increasing. "
            f'HINT: you may be able to use ds.reindex to flip z - e.g., ds = ds.reindex({da_z.name}=ds["{da_z.name}"][::-1])'
        )


def _convert_center_pos_to_fpoint(
    *,
    index: np.ndarray,
    bcoord: np.ndarray,
    position: ptyping.GridPosition,
    f_point_position: sgrid.Padding,
) -> dict[str, np.ndarray]:
    """Converts a physical position relative to the cell edges defined in the grid to be relative to the face center.

    This is used to "localise" a position to be relative to the staggered grid at which the field is defined, so that
    it can be easily interpolated.

    This also handles different model input cell edges and centers are staggered in different directions (e.g., with NEMO and MITgcm).
    """
    if position != "face":  # Data is already defined on the F nodes
        return {"index": index, "bcoord": bcoord}

    bcoord = bcoord - 0.5
    wrapped = bcoord < 0
    bcoord = np.where(wrapped, bcoord + 1.0, bcoord)
    index = np.where(wrapped, index - 1, index)

    # Correct relative to the f-point position
    # Padding.BOTH was "inner", Padding.LOW was "right" in xgcm vocabulary
    if f_point_position in (sgrid.Padding.BOTH, sgrid.Padding.LOW):
        index = index + 1

    return {"index": index, "bcoord": bcoord}
