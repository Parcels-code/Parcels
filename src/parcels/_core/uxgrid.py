from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import numpy as np
import numpy.typing as npt
from dask import is_dask_collection

from parcels._chunk_cached_array import ChunkCachedArray
from parcels._core.basegrid import BaseGrid
from parcels._core.index_search import GRID_SEARCH_ERROR, _search_1d_array, _search_1d_columns, uxgrid_point_in_cell
from parcels._core.mesh import BaseMesh, TMesh, is_spherical
from parcels._core.utils.array_backend import array_namespace
from parcels._repr_utils import uxgrid_repr
from parcels.interpolators import (
    UxVerticalCoordinateConstantFace,
    UxVerticalCoordinateLinearNode,
    VerticalCoordinateInterpolator,
)

if TYPE_CHECKING:
    import uxarray as ux

_UXGRID_AXES = Literal["Z", "FACE"]


def _transpose_uxfield_data(da: ux.UxDataArray) -> ux.UxDataArray:
    """Transpose a DataArray on a UxGrid to the order (time, vertical, lateral) that the Ux interpolators assume."""
    dim_to_position = {"time": 0, "ZG": 1, "ZC": 1, "n_node": 2, "n_face": 2, "n_edge": 2}

    dims_not_on_grid = set(da.dims) - set(dim_to_position)
    if dims_not_on_grid:
        raise ValueError(
            f"DataArray {da.name!r} with dims {da.dims} has dimensions {dims_not_on_grid} that are not on a UxGrid."
        )

    return da.transpose(*sorted(da.dims, key=lambda dim: dim_to_position[str(dim)]))


class UxGrid(BaseGrid):
    """Extension of uxarray.Grid that supports search and interpolation.

    Parameters
    ----------
    grid : uxarray.Grid
        Triangular unstructured grid.
    z : uxarray.UxDataArray
        Vertical coordinate array.
    mesh : FlatMesh or SphericalMesh
        Mesh used for coordinate calculations.
    """

    def __init__(self, grid: ux.grid.Grid, z: ux.UxDataArray, mesh: TMesh) -> None:
        """
        Initializes the UxGrid with a uxarray grid and vertical coordinate array.

        Parameters
        ----------
        grid : ux.grid.Grid
            The uxarray grid object containing the unstructured grid data.
        z : ux.UxDataArray
            Vertical coordinates (depths) of the layer interface heights (not the mid-layer depths). Either a 1D array,
            constant in time and space (flat bottom topography, no moving vertical grid), or a 3D array with dims
            ("time", "ZG", "n_node") or ("time", "ZG", "n_face") in any order, varying in time and across the mesh nodes
            or faces.
        mesh : FlatMesh or SphericalMesh
            The mesh of the grid, e.g. ``FlatMesh()`` or ``SphericalMesh(radius=...)``.
        """
        if not isinstance(mesh, BaseMesh):
            raise TypeError(f"mesh must be a FlatMesh or SphericalMesh object. Got {mesh=!r}")
        import uxarray as ux

        if grid.n_max_face_nodes > 3:
            raise ValueError("Provided ux.grid.Grid must contain only triangular cells (n_max_face_nodes=3)")
        self.uxgrid = grid
        if not isinstance(z, ux.UxDataArray):
            raise TypeError("z must be an instance of ux.UxDataArray")
        if z.ndim not in (1, 3):
            raise ValueError(f"z must be a 1D or 3D array of vertical coordinates, got {z.ndim}D")

        self._z_coord = z
        self.mesh = mesh
        self._spatialhash = None
        self._z_interp_method: VerticalCoordinateInterpolator | None = None
        if z.ndim == 3:
            self._init_time_varying_z()
        if is_dask_collection(self.uxgrid.face_node_connectivity.data):
            self.uxgrid.face_node_connectivity.load()

    def __repr__(self) -> str:
        return uxgrid_repr(self)

    def _init_time_varying_z(self) -> None:
        """Checks the dims of a time-varying (3D) z and assigns its default z_interp_method."""
        z = self.z

        if set(z.dims) not in ({"time", "ZG", "n_node"}, {"time", "ZG", "n_face"}):
            raise ValueError(
                f"A 3D z must have dims ('time', 'ZG', 'n_node') or ('time', 'ZG', 'n_face'), in any order, "
                f"got {z.dims}"
            )

        self._z_coord = _transpose_uxfield_data(self._z_coord)

        if is_dask_collection(self.z.data):
            self.z.variable._data = cast(Any, ChunkCachedArray(self.z.data, max_cache_bytes=600_000_000))

        if self.z.dims[-1] == "n_node":
            self.z_interp_method = UxVerticalCoordinateLinearNode()
        else:
            self.z_interp_method = UxVerticalCoordinateConstantFace()

    @property
    def z(self):
        """Vertical coordinate array for this grid."""
        # Only load 1D z for dask-backed datasets
        if self._z_coord.ndim == 1 and is_dask_collection(self._z_coord.data):
            self._z_coord.load()
        return self._z_coord

    @property
    def depth_positive_direction(self) -> str:
        """Direction of positive vertical coordinates."""
        return self.z.attrs["positive"]

    @property
    def axes(self) -> list[_UXGRID_AXES]:
        return ["Z", "FACE"]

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
        if self.z.ndim != 3:
            raise ValueError("z_interp_method can only be set on a grid with a time-varying (3D) z")
        if isinstance(value, UxVerticalCoordinateLinearNode) and self.z.dims[-1] != "n_node":
            raise ValueError(f"UxVerticalCoordinateLinearNode needs z on the mesh nodes, got dims {self.z.dims}")
        if isinstance(value, UxVerticalCoordinateConstantFace) and self.z.dims[-1] != "n_face":
            raise ValueError(f"UxVerticalCoordinateConstantFace needs z on the mesh faces, got dims {self.z.dims}")
        self._z_interp_method = value

    @overload
    def get_axis_dim(self, axis: Literal["Z"]) -> int: ...

    @overload
    def get_axis_dim(self, axis: Literal["FACE"]) -> int: ...

    @overload
    def get_axis_dim(self, axis: str) -> int: ...

    def get_axis_dim(self, axis: str) -> int:
        if axis not in self.axes:
            raise ValueError(f"Axis {axis!r} is not part of this grid. Available axes: {self.axes}")

        if axis == "Z":
            if self.z.ndim == 3:
                return self.z.sizes["ZG"]
            return len(self.z.values)
        if axis == "FACE":
            return self.uxgrid.n_face
        raise ValueError(f"Unsupported axis {axis!r}")

    @property
    def deg2m(self) -> float:
        """Metres per arcdegree for this grid's mesh."""
        if is_spherical(self.mesh):
            return self.mesh.deg2m
        return 1.0

    # Copies, in the array library of the field data, of the arrays that searches and interpolators use with
    # particle data
    @cached_property
    def _xp_z(self):
        assert self._xp is not None
        return self._xp.asarray(self.z.values)

    @cached_property
    def _xp_face_node_connectivity(self):
        assert self._xp is not None
        return self._xp.asarray(self.uxgrid.face_node_connectivity.values)

    @cached_property
    def _xp_face_edge_connectivity(self):
        assert self._xp is not None
        return self._xp.asarray(self.uxgrid.face_edge_connectivity.values)

    @cached_property
    def _xp_node_x(self):
        assert self._xp is not None
        return self._xp.asarray(self.uxgrid.node_x.values)

    @cached_property
    def _xp_node_y(self):
        assert self._xp is not None
        return self._xp.asarray(self.uxgrid.node_y.values)

    @cached_property
    def _xp_node_z(self):
        assert self._xp is not None
        return self._xp.asarray(self.uxgrid.node_z.values)

    @cached_property
    def _xp_node_lon(self):
        assert self._xp is not None
        return self._xp.asarray(self.uxgrid.node_lon.values)

    @cached_property
    def _xp_node_lat(self):
        assert self._xp is not None
        return self._xp.asarray(self.uxgrid.node_lat.values)

    def search(
        self,
        z: npt.NDArray[Any],
        y: npt.NDArray[Any],
        x: npt.NDArray[Any],
        ei: np.ndarray | None = None,
        ti: npt.NDArray[Any] | None = None,
        tau: npt.NDArray[Any] | None = None,
        tol: float = 1e-6,
    ) -> dict[str, dict[str, npt.NDArray[Any]]]:
        """
        Search for the grid cell (face) and vertical layer that contains the given points.

        Parameters
        ----------
        z : float or np.ndarray
            The vertical coordinate(s) (depth) of the point(s).
        y : float or np.ndarray
            The latitude(s) of the point(s).
        x : float or np.ndarray
            The longitude(s) of the point(s).
        ei : np.ndarray, optional
            Precomputed horizontal indices (face indices) for the points.

            TO BE IMPLEMENTED : If provided, we'll check
            if the points are within the faces specified by these indices. For cells where the particles
            are not found, a nearest neighbor search will be performed. As a last resort, the spatial hash will be used.
        ti : np.ndarray, optional
            Time index of each point, as returned by ``_search_time_index``. Required when z is 3D; selects the
            earlier of the two z snapshots (``ti`` and ``ti + 1``) that are linearly interpolated with ``tau``.
        tau : np.ndarray, optional
            Barycentric time coordinate of each point, as returned by ``_search_time_index``. Required when z is 3D;
            used for linear interpolation of the z coordinate for the construction of a particle's column.
        tol : float, optional
            Tolerance for barycentric coordinate checks. Default is 1e-6.
        """
        xp = array_namespace(x)
        x = xp.asarray(x, dtype=np.float32)
        y = xp.asarray(y, dtype=np.float32)
        z = xp.asarray(z, dtype=np.float32)

        if np.any(ei):
            assert ei is not None
            indices = self.unravel_index(ei)
            fi = indices.get("FACE")
            assert fi is not None
            is_in_cell, coords = uxgrid_point_in_cell(self, y, x, fi, fi)
            y_check = y[is_in_cell == 0]
            x_check = x[is_in_cell == 0]
            zero_indices = np.where(is_in_cell == 0)[0]
        else:
            # Otherwise, we need to check all points
            fi = xp.full(len(y), GRID_SEARCH_ERROR, dtype=np.int32)
            y_check = y
            x_check = x
            coords = -1.0 * xp.ones((len(y), 3), dtype=np.float32)
            zero_indices = xp.arange(len(y))

        if len(zero_indices) > 0:
            _, face_ids_q, coords_q = self.get_spatial_hash().query(y_check, x_check)
            coords[zero_indices, :] = coords_q
            fi[zero_indices] = face_ids_q

        if self.z.ndim == 3:
            zi, zeta = self._search_time_varying_z(z, ti, tau, fi, coords)
        else:
            z_position = _search_1d_array(self._xp_z, z)
            zi = z_position["index"]
            zeta = z_position["bcoord"]

        return {"Z": {"index": zi, "bcoord": zeta}, "FACE": {"index": fi, "bcoord": coords}}

    def _search_time_varying_z(
        self,
        z: npt.NDArray[Any],
        ti: npt.NDArray[Any] | None,
        tau: npt.NDArray[Any] | None,
        fi: npt.NDArray[Any],
        coords: npt.NDArray[Any],
    ) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
        """Vertical search of each particle in the z column built by the grid's z_interp_method."""
        found = fi >= 0
        ti_array = np.asarray(ti if ti is not None else 0)
        tau_array = np.asarray(tau if tau is not None else 0.0)
        grid_positions = {
            "T": {
                "index": np.broadcast_to(ti_array, fi.shape)[found],
                "bcoord": np.broadcast_to(tau_array, fi.shape)[found],
            },
            "FACE": {"index": fi[found], "bcoord": coords[found]},
        }

        # Particles outside the mesh are given a NaN z column for vertical searching
        columns = np.full((fi.size, self.z.sizes["ZG"]), np.nan)
        assert self.z_interp_method is not None
        columns[found] = self.z_interp_method.columns(grid_positions, self)
        z_position = _search_1d_columns(columns, z)
        zi = z_position["index"]
        zeta = z_position["bcoord"]

        # Particles outside the mesh are given a 0 vertical index and a NaN vertical barycentric coordinate
        return np.where(found, zi, 0), np.where(found, zeta, np.nan)
