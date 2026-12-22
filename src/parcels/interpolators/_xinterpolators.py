"""Collection of pre-built interpolation kernels for structured grids."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
import xarray as xr
from dask import is_dask_collection

import parcels._core.utils.interpolation as i_u
import parcels._sgrid as sgrid
import parcels._typing as ptyping
from parcels._core.utils.array_backend import array_namespace
from parcels._sgrid.accessor import get_dim_position
from parcels.interpolators._base import ScalarInterpolator, VectorInterpolator, VerticalCoordinateInterpolator

if TYPE_CHECKING:
    from parcels._core.field import Field, VectorField
    from parcels._core.xgrid import XGrid

_CORNER_AXES: tuple[ptyping.XgcmAxisDirection, ...] = ("T", "Z", "Y", "X")


def fast_unique(array):
    min_vals = np.min(array, axis=1)
    array -= min_vals.reshape(-1, 1)
    max_vals = np.max(array, axis=1)
    mult = [1]
    summed_idx = np.zeros(array.shape[1], dtype=np.int64)
    for i_dim in range(len(max_vals)):
        summed_idx += mult[-1]*array[i_dim]
        mult.append(mult[-1]*(max_vals[i_dim]+1))
    unq_summed, inverse = np.unique(summed_idx, sorted=False, return_inverse=True)
    unq_array = []
    for i_dim in range(len(max_vals)):
        unq_array.append(np.mod(unq_summed, mult[i_dim+1]) // mult[i_dim])
    unq_array = np.concat(unq_array).reshape(array.shape[0], -1)
    return unq_array + min_vals.reshape(-1, 1), inverse


def _gather_corners(
    data: xr.DataArray,
    axis_dim: dict[ptyping.XgridAxis, str],
    levels: dict[ptyping.XgcmAxisDirection, tuple[np.ndarray, ...]],
    npart: int,
) -> np.ndarray:
    """Gather field data at the corners bracketing each particle.

    The gather is the outer product over ``_CORNER_AXES``, with each axis
    contributing one or two levels and the particle index innermost. The local
    variable ``shape`` states that layout, and is used both to build the index
    arrays and to reshape the result.

    Parameters
    ----------
    data : xr.DataArray
        Field data, with dimensions ordered ``(time, Z, Y, X)``.
    axis_dim : dict
        Maps ``"X"``, ``"Y"`` and ``"Z"`` to dimension names. The ``"T"``
        dimension is always named ``"time"``.
    levels : dict
        Maps every axis in ``_CORNER_AXES`` to the per-particle index arrays of
        its corner levels, e.g. ``{"T": (ti,), "Z": (zi,), "Y": (yi, yi + 1),
        "X": (xi, xi + 1)}``. An axis bracketed by a single level is given a
        one-tuple. If the field has no dimension for an axis, that axis still
        contributes to the output shape, but is not indexed, so its corners
        repeat.
    npart : int
        Number of particles.

    Returns
    -------
    np.ndarray
        Array of shape ``(*counts, npart)``, where ``counts[i]`` is the number
        of levels gathered on ``_CORNER_AXES[i]``.
    """
    dims = {axis: ("time" if axis == "T" else axis_dim.get(axis)) for axis in _CORNER_AXES}
    counts = tuple(len(levels[axis]) for axis in _CORNER_AXES)
    shape = (*counts, npart)

    selection_dict = {}
    flat_dims = []
    true_dims = []
    for i, axis in enumerate(_CORNER_AXES):
        if dims[axis] is not None and dims[axis] in data.dims:
            stacked = np.stack(np.broadcast_arrays(*levels[axis]))  # (n_levels, npart)
            # Put the level axis in slot i of the corner grid, spread it over the
            # other slots, and flatten. This is the inverse of the reshape below.
            other_slots = tuple(j for j in range(len(_CORNER_AXES)) if j != i)
            in_slot_i = np.expand_dims(stacked, other_slots)
            selection_dict[dims[axis]] = xr.Variable("points", np.broadcast_to(in_slot_i, shape).reshape(-1))
            if counts[i] == 1:
                flat_dims.append(dims[axis])
            else:
                true_dims.append(dims[axis])

    # TODO: fix lat/lon being hardcoded for 2 dimensional particle positions
    # start = datetime.now()
    new_array = np.concat([selection_dict[dim].values for dim in true_dims]).reshape(len(true_dims), -1)
    # lat, lon = selection_dict["lat"].values, selection_dict["lon"].values
    # print("convert_to_numpy", (datetime.now()-start).total_seconds())
    # new_array = np.concat((lat, lon)).reshape(2, -1)

    # max_lon = np.max(lon)
    # new_ids = lat*(max_lon+1) + lon
    # print("concat", new_ids.shape, (datetime.now()-start).total_seconds())
    # old_unique_corner_ids, inverse = np.unique(new_array, return_inverse=True, axis=1)
    unique_corner_ids, inverse = fast_unique(new_array)

    new_selection_dict = {k: v[:unique_corner_ids.shape[1]] for k, v in selection_dict.items() if k in flat_dims}
    new_selection_dict.update({
        key: xr.Variable("points", unique_corner_ids[i_key])
        for i_key, key in enumerate(true_dims)
        # "lat": xr.Variable("points", unique_corner_ids[0]),
        # "lon": xr.Variable("points", unique_corner_ids[1]),
    })
    # print(new_selection_dict)
    new_data = data.variable.isel(new_selection_dict).data
    # print("select", (datetime.now()-start).total_seconds())

    broadcasted_data = new_data[inverse].reshape(*counts, -1)
    # print("revert shape", (datetime.now()-start).total_seconds())

    old_data = data.variable.isel(selection_dict).data.reshape(shape)
    print(broadcasted_data.shape, old_data.shape)
    print(levels)
    assert np.all(broadcasted_data == old_data)
    # raise ValueError()
    return broadcasted_data
    # return data.variable.isel(selection_dict).data.reshape(shape)


def _get_corner_data_Agrid(
    data: xr.DataArray,
    ti: np.ndarray,
    zi: np.ndarray,
    yi: np.ndarray,
    xi: np.ndarray,
    lenT: int,  # noqa: N803
    lenZ: int,  # noqa: N803
    npart: int,
    axis_dim: dict[ptyping.XgridAxis, str],
) -> np.ndarray:
    """Helper function to get the corner data for a given A-grid field and position."""
    levels: dict[ptyping.XgcmAxisDirection, tuple[np.ndarray, ...]] = {
        "T": (ti,) if lenT == 1 else (ti, np.clip(ti + 1, 0, data.shape[0] - 1)),
        "Z": (zi,) if lenZ == 1 else (zi, np.clip(zi + 1, 0, data.shape[1] - 1)),
        "Y": (yi, np.clip(yi + 1, 0, data.shape[2] - 1)),
        "X": (xi, np.clip(xi + 1, 0, data.shape[3] - 1)),
    }
    return _gather_corners(data, axis_dim, levels, npart)


def _get_offsets_dictionary(grid: XGrid) -> dict[ptyping.CfAxisSpatial, Literal[1, 0]]:
    offsets: dict[ptyping.CfAxisSpatial, Literal[1, 0]] = {}
    metadata = grid.sgrid_metadata
    horizontal_axes: tuple[ptyping.CfAxisSpatial, ...] = ("X", "Y")
    for fnp, axis in zip(metadata.face_dimensions, horizontal_axes, strict=False):
        offsets[axis] = 1 if (fnp.padding == sgrid.Padding.LOW or fnp.padding == sgrid.Padding.BOTH) else 0
    if metadata.vertical_dimensions is not None:
        fnp_z = metadata.vertical_dimensions[0]
        offsets["Z"] = 1 if (fnp_z.padding == sgrid.Padding.LOW or fnp_z.padding == sgrid.Padding.BOTH) else 0
    else:
        offsets["Z"] = 0
    return offsets


class XLinear(ScalarInterpolator):
    """Trilinear interpolation on a regular grid."""

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        field: Field,
        corner_data: np.ndarray | None = None,
    ):
        """Interpolate a field trilinearly on a regular grid.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        field : Field
            Scalar field to interpolate.
        corner_data : np.ndarray | None, optional
            Precomputed corner data for the interpolation.
            If None, it will be computed internally. Default is None.
        """
        xi, xsi = grid_positions["X"]["index"], grid_positions["X"]["bcoord"]
        yi, eta = grid_positions["Y"]["index"], grid_positions["Y"]["bcoord"]
        zi, zeta = grid_positions["Z"]["index"], grid_positions["Z"]["bcoord"]
        ti, tau = grid_positions["T"]["index"], grid_positions["T"]["bcoord"]

        lenT = 2 if np.any(tau > 0) else 1
        lenZ = 2 if np.any(zeta > 0) else 1

        if corner_data is None:
            axis_dim = field.grid.get_axis_dim_mapping(field.data.dims)
            corner_data = _get_corner_data_Agrid(field.data, ti, zi, yi, xi, lenT, lenZ, len(xsi), axis_dim)

        if lenT == 2:
            tau = tau[np.newaxis, :]
            corner_data = corner_data[0, :] * (1 - tau) + corner_data[1, :] * tau
        else:
            corner_data = corner_data[0, :]

        if lenZ == 2:
            zeta = zeta[np.newaxis, :]
            corner_data = corner_data[0, :] * (1 - zeta) + corner_data[1, :] * zeta
        else:
            corner_data = corner_data[0, :]

        value = (
            (1 - xsi) * (1 - eta) * corner_data[0, 0, :]
            + xsi * (1 - eta) * corner_data[0, 1, :]
            + (1 - xsi) * eta * corner_data[1, 0, :]
            + xsi * eta * corner_data[1, 1, :]
        )
        return value.compute() if is_dask_collection(value) else value


class XConstantField(ScalarInterpolator):
    """Returns the single value of a Constant Field (with a size=(1,1,1,1) array)."""

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        field: Field,
    ):
        """Interpolate a constant scalar field.

        Parameters
        ----------
        particle_positions : dict
            Particle positions used to construct the output shape.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        field : Field
            Constant scalar field to interpolate.
        """
        return field.data[0, 0, 0, 0].data * np.ones_like(particle_positions["x"])


class XLinear_Velocity(VectorInterpolator):  # noqa:  N801
    """Trilinear interpolation on a regular grid for VectorFields of velocity."""

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        vectorfield: VectorField,
    ):
        """Interpolate a velocity VectorField trilinearly.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        vectorfield : VectorField
            Velocity field to interpolate.
        """
        _xlinear = XLinear()
        u = _xlinear.interp(particle_positions, grid_positions, vectorfield.U)
        v = _xlinear.interp(particle_positions, grid_positions, vectorfield.V)
        if vectorfield.grid.mesh.is_spherical():
            u /= vectorfield.grid.deg2m * np.cos(np.deg2rad(particle_positions["y"]))
            v /= vectorfield.grid.deg2m

        if vectorfield.W:
            w = _xlinear.interp(particle_positions, grid_positions, vectorfield.W)
        else:
            w = np.zeros_like(u)
        return u, v, w


class CGrid_Velocity(VectorInterpolator):  # noqa:  N801
    """
    Interpolation kernel for velocity fields on a C-Grid.
    Following Delandmeter and Van Sebille (2019), velocity fields should be interpolated
    only in the direction of the grid cell faces.
    """

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        vectorfield: VectorField,
    ):
        """Interpolate velocity fields on a C-grid.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        vectorfield : VectorField
            Velocity field to interpolate.
        """
        xi, xsi = grid_positions["X"]["index"], grid_positions["X"]["bcoord"]
        yi, eta = grid_positions["Y"]["index"], grid_positions["Y"]["bcoord"]
        zi, zeta = grid_positions["Z"]["index"], grid_positions["Z"]["bcoord"]
        ti, tau = grid_positions["T"]["index"], grid_positions["T"]["bcoord"]

        U = vectorfield.U.data
        V = vectorfield.V.data
        grid = vectorfield.grid
        offsets = _get_offsets_dictionary(grid)
        lenT = 2 if np.any(tau > 0) else 1

        xp = array_namespace(xi)
        lon, lat = grid._xp_lon, grid._xp_lat
        if lon.ndim == 1:
            px = xp.stack([lon[xi], lon[xi + 1], lon[xi + 1], lon[xi]])
            py = xp.stack([lat[yi], lat[yi], lat[yi + 1], lat[yi + 1]])
        else:
            px = xp.stack([lon[yi, xi], lon[yi, xi + 1], lon[yi + 1, xi + 1], lon[yi + 1, xi]])
            py = xp.stack([lat[yi, xi], lat[yi, xi + 1], lat[yi + 1, xi + 1], lat[yi + 1, xi]])

        if grid.mesh.is_spherical():
            px = ((px + 180.0) % 360.0) - 180.0
            px[1:] = np.where(px[1:] - px[0] > 180, px[1:] - 360, px[1:])
            px[1:] = np.where(-px[1:] + px[0] > 180, px[1:] + 360, px[1:])
        c1 = i_u._geodetic_distance(
            py[0],
            py[1],
            px[0],
            px[1],
            grid.mesh,
            np.einsum("ij,ji->i", i_u.phi2D_lin(np.zeros_like(xsi), xsi), py),
            grid.deg2m,
        )
        c2 = i_u._geodetic_distance(
            py[1],
            py[2],
            px[1],
            px[2],
            grid.mesh,
            np.einsum("ij,ji->i", i_u.phi2D_lin(eta, np.ones_like(eta)), py),
            grid.deg2m,
        )
        c3 = i_u._geodetic_distance(
            py[2],
            py[3],
            px[2],
            px[3],
            grid.mesh,
            np.einsum("ij,ji->i", i_u.phi2D_lin(np.ones_like(xsi), xsi), py),
            grid.deg2m,
        )
        c4 = i_u._geodetic_distance(
            py[3],
            py[0],
            px[3],
            px[0],
            grid.mesh,
            np.einsum("ij,ji->i", i_u.phi2D_lin(eta, np.zeros_like(eta)), py),
            grid.deg2m,
        )

        npart = len(xsi)
        t_levels = (ti,) if lenT == 1 else (ti, np.clip(ti + 1, 0, U.shape[0] - 1))

        def _compute_corner_data(data, y_levels, x_levels, z_levels=None) -> np.ndarray:
            """Gather the two bracketing face values and reduce over time if needed.

            Exactly one of the Z, Y and X axes contributes the two corners. The
            other two contribute a single level each.
            """
            levels: dict[ptyping.XgcmAxisDirection, tuple[np.ndarray, ...]] = {
                "T": t_levels,
                "Z": z_levels if z_levels is not None else (zi,),
                "Y": y_levels,
                "X": x_levels,
            }
            axis_dim = grid.get_axis_dim_mapping(data.dims)
            corner_data = _gather_corners(data, axis_dim, levels, npart).reshape(lenT, 2, npart)

            if lenT == 2:
                tau_full = tau[np.newaxis, :]
                corner_data = corner_data[0, :] * (1 - tau_full) + corner_data[1, :] * tau_full
            else:
                corner_data = corner_data[0, :]
            return corner_data

        # Compute U velocity: the two corners are the X faces
        yi_o = np.clip(yi + offsets["Y"], 0, U.shape[2] - 1)
        xi_1 = np.clip(xi + 1, 0, U.shape[3] - 1)
        corner_data = _compute_corner_data(U, y_levels=(yi_o,), x_levels=(xi, xi_1))

        U0 = corner_data[0, :] * c4
        U1 = corner_data[1, :] * c2
        Uvel = (1 - xsi) * U0 + xsi * U1

        # Compute V velocity: the two corners are the Y faces
        yi_1 = np.clip(yi + 1, 0, V.shape[2] - 1)
        xi_o = np.clip(xi + offsets["X"], 0, V.shape[3] - 1)
        corner_data = _compute_corner_data(V, y_levels=(yi, yi_1), x_levels=(xi_o,))

        V0 = corner_data[0, :] * c1
        V1 = corner_data[1, :] * c3
        Vvel = (1 - eta) * V0 + eta * V1

        if grid.mesh.is_spherical():
            jac = i_u._compute_jacobian_determinant(py, px, eta, xsi) * grid.deg2m
        else:
            jac = i_u._compute_jacobian_determinant(py, px, eta, xsi)

        u = (
            (-(1 - eta) * Uvel - (1 - xsi) * Vvel) * px[0]
            + ((1 - eta) * Uvel - xsi * Vvel) * px[1]
            + (eta * Uvel + xsi * Vvel) * px[2]
            + (-eta * Uvel + (1 - xsi) * Vvel) * px[3]
        ) / jac
        v = (
            (-(1 - eta) * Uvel - (1 - xsi) * Vvel) * py[0]
            + ((1 - eta) * Uvel - xsi * Vvel) * py[1]
            + (eta * Uvel + xsi * Vvel) * py[2]
            + (-eta * Uvel + (1 - xsi) * Vvel) * py[3]
        ) / jac
        if is_dask_collection(u):
            u = u.compute()
            v = v.compute()

        if grid.mesh.is_spherical():
            conversion = grid.deg2m * np.cos(np.deg2rad(particle_positions["y"]))
            u /= conversion
            v /= conversion

        if vectorfield.W:
            W = vectorfield.W.data

            # Compute W velocity: the two corners are the Z faces
            yi_o = np.clip(yi + offsets["Y"], 0, W.shape[2] - 1)
            xi_o = np.clip(xi + offsets["X"], 0, W.shape[3] - 1)
            zi_0 = np.clip(zi + offsets["Z"], 0, W.shape[1] - 1)
            zi_1 = np.clip(zi + offsets["Z"] + 1, 0, W.shape[1] - 1)
            corner_data = _compute_corner_data(W, y_levels=(yi_o,), x_levels=(xi_o,), z_levels=(zi_0, zi_1))

            w = corner_data[0, :] * (1 - zeta) + corner_data[1, :] * zeta
            if is_dask_collection(w):
                w = w.compute()
        else:
            w = np.zeros_like(u)

        return (u, v, w)


class BGrid_Velocity(VectorInterpolator):  # noqa:  N801
    """
    Interpolation kernel for velocity fields on a B-Grid (e.g., MOM5).
    Following Delandmeter and Van Sebille (2019), the horizontal velocities U and V, which are on the corners of
    the cells, are interpolated bilinearly in the horizontal, using their values at the vertical level of the cell
    (so they don't change with depth within a cell). The vertical velocity W, which is on the tops and bottoms of the
    cells, is interpolated linearly in the vertical (so it doesn't change in the horizontal within a cell).
    """

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        vectorfield: VectorField,
    ):
        """Interpolate velocity fields on a B-grid.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        vectorfield : VectorField
            Velocity field to interpolate.
        """
        xi, xsi = grid_positions["X"]["index"], grid_positions["X"]["bcoord"]
        yi, eta = grid_positions["Y"]["index"], grid_positions["Y"]["bcoord"]
        zi, zeta = grid_positions["Z"]["index"], grid_positions["Z"]["bcoord"]
        ti, tau = grid_positions["T"]["index"], grid_positions["T"]["bcoord"]

        grid = vectorfield.grid
        offsets = _get_offsets_dictionary(grid)
        lenT = 2 if np.any(tau > 0) else 1
        npart = len(xsi)

        def _gather(data, level_spec):
            """Gather the corners of the given levels, and interpolate linearly in time.

            Returns an array with shape (Z, Y, X, npart), with the number of levels given along each axis.
            """
            levels: dict[ptyping.XgcmAxisDirection, tuple[np.ndarray, ...]] = {
                "T": (ti,) if lenT == 1 else (ti, np.clip(ti + 1, 0, data.shape[0] - 1)),
                **level_spec,
            }
            corner_data = _gather_corners(data, grid.get_axis_dim_mapping(data.dims), levels, npart)
            if lenT == 2:
                return corner_data[0] * (1 - tau) + corner_data[1] * tau
            return corner_data[0]

        def _horizontal_velocity(data):
            """Bilinear between the four corners of the cell, at the vertical level of the cell."""
            corner_data = _gather(
                data,
                {
                    "Z": (np.clip(zi + offsets["Z"], 0, data.shape[1] - 1),),
                    "Y": (yi, np.clip(yi + 1, 0, data.shape[2] - 1)),
                    "X": (xi, np.clip(xi + 1, 0, data.shape[3] - 1)),
                },
            )  # shape (1, 2, 2, npart)
            return (
                (1 - xsi) * (1 - eta) * corner_data[0, 0, 0, :]
                + xsi * (1 - eta) * corner_data[0, 0, 1, :]
                + (1 - xsi) * eta * corner_data[0, 1, 0, :]
                + xsi * eta * corner_data[0, 1, 1, :]
            )

        u = _horizontal_velocity(vectorfield.U.data)
        v = _horizontal_velocity(vectorfield.V.data)
        if is_dask_collection(u):
            u = u.compute()
            v = v.compute()

        if grid.mesh.is_spherical():
            u = u / (grid.deg2m * np.cos(np.deg2rad(particle_positions["y"])))
            v = v / grid.deg2m

        if vectorfield.W:
            # W: linear between the top and the bottom of the cell, at the centre of the cell in the horizontal
            W = vectorfield.W.data
            corner_data = _gather(
                W,
                {
                    "Z": (zi, np.clip(zi + 1, 0, W.shape[1] - 1)),
                    "Y": (np.clip(yi + offsets["Y"], 0, W.shape[2] - 1),),
                    "X": (np.clip(xi + offsets["X"], 0, W.shape[3] - 1),),
                },
            )  # shape (2, 1, 1, npart)
            w = (1 - zeta) * corner_data[0, 0, 0, :] + zeta * corner_data[1, 0, 0, :]
            if is_dask_collection(w):
                w = w.compute()
        else:
            w = np.zeros_like(u)

        return (u, v, w)


class CGrid_Tracer(ScalarInterpolator):  # noqa:  N801
    """
    Interpolation kernel for tracer fields on a C-Grid.
    Following Delandmeter and Van Sebille (2019), tracer fields should be interpolated
    constant over the grid cell.
    """

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        field: Field,
    ):
        """Interpolation kernel for tracer fields on a C-Grid.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        field : Field
            Tracer field to interpolate.
        """
        xi = grid_positions["X"]["index"]
        yi = grid_positions["Y"]["index"]
        zi = grid_positions["Z"]["index"]
        ti = grid_positions["T"]["index"]
        tau = grid_positions["T"]["bcoord"]

        axis_dim = field.grid.get_axis_dim_mapping(field.data.dims)
        data = field.data

        offsets = _get_offsets_dictionary(field.grid)
        zi = np.clip(zi + offsets["Z"], 0, data.shape[1] - 1)
        yi = np.clip(yi + offsets["Y"], 0, data.shape[2] - 1)
        xi = np.clip(xi + offsets["X"], 0, data.shape[3] - 1)

        lenT = 2 if np.any(tau > 0) else 1
        npart = len(xi)

        levels: dict[ptyping.XgcmAxisDirection, tuple[np.ndarray, ...]] = {
            "T": (ti,) if lenT == 1 else (ti, np.clip(ti + 1, 0, data.shape[0] - 1)),
            "Z": (zi,),
            "Y": (yi,),
            "X": (xi,),
        }
        value = _gather_corners(data, axis_dim, levels, npart).reshape(lenT, npart)

        if lenT == 2:
            value = value[0, :] * (1 - tau) + value[1, :] * tau
        else:
            value = value[0, :]

        if is_dask_collection(value):
            value = cast(Any, value).compute()
        return cast(np.ndarray, value)


def _Spatialslip(
    particle_positions: dict[str, float | np.ndarray],
    grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
    vectorfield: VectorField,
    a: float,
    b: float,
):
    """Helper function for spatial boundary condition interpolation for velocity fields."""
    xi, xsi = grid_positions["X"]["index"], grid_positions["X"]["bcoord"]
    yi, eta = grid_positions["Y"]["index"], grid_positions["Y"]["bcoord"]
    zi, zeta = grid_positions["Z"]["index"], grid_positions["Z"]["bcoord"]
    ti, tau = grid_positions["T"]["index"], grid_positions["T"]["bcoord"]

    axis_dim = vectorfield.U.grid.get_axis_dim_mapping(vectorfield.U.data.dims)
    lenT = 2 if np.any(tau > 0) else 1
    lenZ = 2 if np.any(zeta > 0) else 1
    npart = len(xsi)

    corner_dataU = _get_corner_data_Agrid(vectorfield.U.data, ti, zi, yi, xi, lenT, lenZ, npart, axis_dim)
    corner_dataV = _get_corner_data_Agrid(vectorfield.V.data, ti, zi, yi, xi, lenT, lenZ, npart, axis_dim)
    corner_dataW = None
    if vectorfield.W:
        axis_dimW = vectorfield.W.grid.get_axis_dim_mapping(vectorfield.W.data.dims)
        corner_dataW = _get_corner_data_Agrid(vectorfield.W.data, ti, zi, yi, xi, lenT, lenZ, npart, axis_dimW)

    _xlinear = XLinear()
    u = _xlinear.interp(particle_positions, grid_positions, vectorfield.U, corner_dataU)
    v = _xlinear.interp(particle_positions, grid_positions, vectorfield.V, corner_dataV)
    if vectorfield.W:
        corner_dataW = _get_corner_data_Agrid(vectorfield.W.data, ti, zi, yi, xi, lenT, lenZ, npart, axis_dim)
        w = _xlinear.interp(particle_positions, grid_positions, vectorfield.W, corner_dataW)

    def is_land(ti: int, zi: int, yi: int, xi: int):
        uval = corner_dataU[ti, zi, yi, xi, :]
        vval = corner_dataV[ti, zi, yi, xi, :]
        wval = None if corner_dataW is None else corner_dataW[ti, zi, yi, xi, :]
        land_check = np.isclose(uval, 0.0) & np.isclose(vval, 0.0)
        if wval is not None:
            land_check = land_check & np.isclose(wval, 0.0)
        return np.where(land_check, True, False)

    if is_dask_collection(u):
        u = u.compute()
        v = v.compute()
        if vectorfield.W:
            w = w.compute()

    f_u = np.ones_like(xsi)
    if lenZ == 1:
        land = is_land(0, 0, 0, 0) & is_land(0, 0, 0, 1) & (eta > 0)
    else:
        land = is_land(0, 0, 0, 0) & is_land(0, 0, 0, 1) & is_land(0, 1, 0, 0) & is_land(0, 1, 0, 1) & (eta > 0)
    f_u[land] = f_u[land] * (a + b * eta[land]) / eta[land]

    if lenZ == 1:
        land = is_land(0, 0, 1, 0) & is_land(0, 0, 1, 1) & (eta < 1)
    else:
        land = is_land(0, 0, 1, 0) & is_land(0, 0, 1, 1) & is_land(0, 1, 1, 0) & is_land(0, 1, 1, 1) & (eta < 1)
    f_u[land] = f_u[land] * (1 - b * eta[land]) / (1 - eta[land])

    if lenZ == 2:
        land = is_land(0, 1, 0, 0) & is_land(0, 1, 0, 1) & is_land(0, 1, 1, 0) & is_land(0, 1, 1, 1) & (zeta < 1)
        f_u[land] = f_u[land] * (1 - b * zeta[land]) / (1 - zeta[land])

    u = u * f_u

    f_v = np.ones_like(eta)
    if lenZ == 1:
        land = is_land(0, 0, 0, 0) & is_land(0, 0, 1, 0) & (xsi > 0)
    else:
        land = is_land(0, 0, 0, 0) & is_land(0, 0, 1, 0) & is_land(0, 1, 0, 0) & is_land(0, 1, 1, 0) & (xsi > 0)
    f_v[land] = f_v[land] * (a + b * xsi[land]) / xsi[land]

    if lenZ == 1:
        land = is_land(0, 0, 0, 1) & is_land(0, 0, 1, 1) & (xsi < 1)
    else:
        land = is_land(0, 0, 0, 1) & is_land(0, 0, 1, 1) & is_land(0, 1, 0, 1) & is_land(0, 1, 1, 1) & (xsi < 1)
    f_v[land] = f_v[land] * (1 - b * xsi[land]) / (1 - xsi[land])

    if lenZ == 2:
        land = is_land(0, 1, 0, 0) & is_land(0, 1, 0, 1) & is_land(0, 1, 1, 0) & is_land(0, 1, 1, 1) & (zeta < 1)
        f_v[land] = f_v[land] * (1 - b * zeta[land]) / (1 - zeta[land])

    v = v * f_v

    if vectorfield.grid.mesh.is_spherical():
        deg2m = vectorfield.grid.deg2m
        u /= deg2m * np.cos(np.deg2rad(particle_positions["y"]))
        v /= deg2m

    if vectorfield.W:
        f_w = np.ones_like(zeta)
        last_z = lenZ - 1
        land = (
            is_land(0, 0, 0, 0) & is_land(0, 0, 0, 1) & is_land(0, last_z, 0, 0) & is_land(0, last_z, 0, 1) & (eta > 0)
        )
        f_w[land] = f_w[land] * (a + b * eta[land]) / eta[land]

        land = (
            is_land(0, 0, 1, 0) & is_land(0, 0, 1, 1) & is_land(0, last_z, 1, 0) & is_land(0, last_z, 1, 1) & (eta < 1)
        )
        f_w[land] = f_w[land] * (1 - b * eta[land]) / (1 - eta[land])

        land = (
            is_land(0, 0, 0, 0) & is_land(0, 0, 1, 0) & is_land(0, last_z, 0, 0) & is_land(0, last_z, 1, 0) & (xsi > 0)
        )
        f_w[land] = f_w[land] * (a + b * xsi[land]) / xsi[land]

        land = (
            is_land(0, 0, 0, 1) & is_land(0, 0, 1, 1) & is_land(0, last_z, 0, 1) & is_land(0, last_z, 1, 1) & (xsi < 1)
        )
        f_w[land] = f_w[land] * (1 - b * xsi[land]) / (1 - xsi[land])
        w = w * f_w
    else:
        w = np.zeros_like(u)

    return u, v, w


class XFreeslip(VectorInterpolator):
    """Free-slip boundary condition interpolation for velocity fields."""

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        vectorfield: VectorField,
    ):
        """Interpolate velocity fields with a free-slip boundary condition.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        vectorfield : VectorField
            Velocity field to interpolate.
        """
        return _Spatialslip(particle_positions, grid_positions, vectorfield, a=1.0, b=0.0)


class XPartialslip(VectorInterpolator):
    """Partial-slip boundary condition interpolation for velocity fields."""

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        vectorfield: VectorField,
    ):
        """Interpolate velocity fields with a partial-slip boundary condition.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        vectorfield : VectorField
            Velocity field to interpolate.
        """
        return _Spatialslip(particle_positions, grid_positions, vectorfield, a=0.5, b=0.5)


class XNearest(ScalarInterpolator):
    """
    Nearest-Neighbour spatial interpolation on a regular grid.
    Note that this still uses linear interpolation in time.
    """

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        field: Field,
    ):
        """Interpolate a field using nearest-neighbour spatial interpolation.

        Time is interpolated linearly.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        field : Field
            Scalar field to interpolate.
        """
        xi, xsi = grid_positions["X"]["index"], grid_positions["X"]["bcoord"]
        yi, eta = grid_positions["Y"]["index"], grid_positions["Y"]["bcoord"]
        zi, zeta = grid_positions["Z"]["index"], grid_positions["Z"]["bcoord"]
        ti, tau = grid_positions["T"]["index"], grid_positions["T"]["bcoord"]

        axis_dim = field.grid.get_axis_dim_mapping(field.data.dims)
        data = field.data

        lenT = 2 if np.any(tau > 0) else 1

        # Spatial coordinates: left if barycentric < 0.5, otherwise right
        zi_1 = np.clip(zi + 1, 0, data.shape[1] - 1)
        zi_full = np.where(zeta <= 0.5, zi, zi_1)

        yi_1 = np.clip(yi + 1, 0, data.shape[2] - 1)
        yi_full = np.where(eta <= 0.5, yi, yi_1)

        xi_1 = np.clip(xi + 1, 0, data.shape[3] - 1)
        xi_full = np.where(xsi <= 0.5, xi, xi_1)

        levels: dict[ptyping.XgcmAxisDirection, tuple[np.ndarray, ...]] = {
            "T": (ti,) if lenT == 1 else (ti, np.clip(ti + 1, 0, data.shape[0] - 1)),
            "Z": (zi_full,),
            "Y": (yi_full,),
            "X": (xi_full,),
        }
        corner_data = _gather_corners(data, axis_dim, levels, len(xsi))[:, 0, 0, 0]

        if lenT == 2:
            value = corner_data[0] * (1 - tau) + corner_data[1] * tau
        else:
            value = corner_data[0]
        return value.compute() if is_dask_collection(value) else value


class XLinearInvdistLandTracer(ScalarInterpolator):
    """Linear spatial interpolation on a regular grid, where points on land are not used."""

    def interp(
        self,
        particle_positions: dict[str, float | np.ndarray],
        grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]],
        field: Field,
    ):
        """Interpolate tracer data using inverse-distance weighting on land.

        Parameters
        ----------
        particle_positions : dict
            Particle positions and associated particle data.
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        field : Field
            Tracer field to interpolate.
        """
        values = XLinear().interp(particle_positions, grid_positions, field)

        xi, xsi = grid_positions["X"]["index"], grid_positions["X"]["bcoord"]
        yi, eta = grid_positions["Y"]["index"], grid_positions["Y"]["bcoord"]
        zi, zeta = grid_positions["Z"]["index"], grid_positions["Z"]["bcoord"]
        ti, tau = grid_positions["T"]["index"], grid_positions["T"]["bcoord"]

        axis_dim = field.grid.get_axis_dim_mapping(field.data.dims)
        lenT = 2 if np.any(tau > 0) else 1
        lenZ = 2 if np.any(zeta > 0) else 1

        corner_data = _get_corner_data_Agrid(field.data, ti, zi, yi, xi, lenT, lenZ, len(xsi), axis_dim)

        land_mask = np.isclose(corner_data, 0.0)
        nb_land = np.sum(land_mask, axis=(0, 1, 2, 3))

        if np.any(nb_land):
            all_land_mask = nb_land == 4 * lenZ * lenT
            values[all_land_mask] = 0.0

            some_land = np.logical_and(nb_land > 0, nb_land < 4 * lenZ * lenT)
            if np.any(some_land):
                xp = array_namespace(xsi)
                i_grid = xp.arange(2)[None, None, None, :, None]
                j_grid = xp.arange(2)[None, None, :, None, None]
                eta_b = eta[None, None, None, None, :]
                xsi_b = xsi[None, None, None, None, :]

                dist2 = (eta_b - j_grid) ** 2 + (xsi_b - i_grid) ** 2

                valid_mask = ~land_mask
                # Normal inverse-distance weighting
                inv_dist = 1.0 / dist2
                weighted = np.where(valid_mask, corner_data * inv_dist, 0.0)

                val = np.sum(weighted, axis=(0, 1, 2, 3))
                w_sum = np.sum(np.where(valid_mask, inv_dist, 0.0), axis=(0, 1, 2, 3))

                values[some_land] = val[some_land] / w_sum[some_land]

                # If a particle hits exactly one of the 8 corner points, extract it
                exact_mask = (dist2 == 0) & valid_mask
                exact_vals = np.sum(np.where(exact_mask, corner_data, 0.0), axis=(0, 1, 2, 3))
                has_exact = np.any(exact_mask, axis=(0, 1, 2, 3))

                exact_particles = some_land & has_exact
                values[exact_particles] = exact_vals[exact_particles]

        return values.compute() if is_dask_collection(values) else values


class XVerticalCoordinateConstant(VerticalCoordinateInterpolator):
    """Piecewise constant over the grid cell (face registered z), linear in time.

    Each particle uses the z column at the centre of its cell, so z is discontinuous between cells.
    """

    def columns(
        self, grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]], grid: XGrid
    ) -> np.ndarray:
        """Return piecewise-constant face-registered vertical coordinates.

        Parameters
        ----------
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        grid : XGrid
            Structured grid containing the time-varying vertical coordinate.
        """
        # Search indices are cells (indexed by their lower node). Point each particle exactly (bcoord 0) at its cell's
        # face, so XNearest picks that single column.
        offsets = _get_offsets_dictionary(grid)
        yi, xi = grid_positions["Y"]["index"], grid_positions["X"]["index"]
        cell_centre_positions = {
            "T": grid_positions["T"],
            "Y": {"index": yi + offsets["Y"], "bcoord": np.zeros(np.shape(yi))},
            "X": {"index": xi + offsets["X"], "bcoord": np.zeros(np.shape(xi))},
        }
        return self._columns_from_scalar(XNearest(), cell_centre_positions, grid)


def _position_between_cell_centres(face_index: np.ndarray, bcoord: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Moves an index/barycentric coordinate combination back by half a cell in index space.

    The grid search gives positions relative to the nodes, but face registered data lives at the cell centres, half a
    cell further along. Shifting back by half a cell gives the position relative to the cell centres, so node based
    interpolators (e.g. XLinear) can interpolate face registered data. Positions before the first cell centre are
    clamped onto it. ``face_index`` is the particle's cell in face indices, i.e. the search index plus the padding
    offset from ``_get_offsets_dictionary``.
    """
    upper_half = bcoord >= 0.5
    lower_face = np.where(upper_half, face_index, face_index - 1)
    centre_bcoord = np.where(upper_half, bcoord - 0.5, bcoord + 0.5)
    below_first_centre = lower_face < 0
    return np.where(below_first_centre, 0, lower_face), np.where(below_first_centre, 0.0, centre_bcoord)


class XVerticalCoordinateLinear(VerticalCoordinateInterpolator):
    """Bilinear between the surrounding z columns (face or node registered z), linear in time.

    Node registered z is interpolated from the corners of the particle's cell. Face registered z is interpolated from
    the four cell centres around the particle. Both are continuous in space. Beyond the outermost cell centres z is
    constant.
    """

    def columns(
        self, grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]], grid: XGrid
    ) -> np.ndarray:
        """Return bilinearly interpolated vertical coordinates.

        Parameters
        ----------
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        grid : XGrid
            Structured grid containing the time-varying vertical coordinate.
        """
        if get_dim_position(grid.sgrid_metadata, grid.z.dims[-1]) == "face":
            offsets = _get_offsets_dictionary(grid)
            yi, eta = _position_between_cell_centres(
                grid_positions["Y"]["index"] + offsets["Y"], grid_positions["Y"]["bcoord"]
            )
            xi, xsi = _position_between_cell_centres(
                grid_positions["X"]["index"] + offsets["X"], grid_positions["X"]["bcoord"]
            )
            grid_positions = {
                "T": grid_positions["T"],
                "Y": {"index": yi, "bcoord": eta},
                "X": {"index": xi, "bcoord": xsi},
            }
        return self._columns_from_scalar(XLinear(), grid_positions, grid)


class XVerticalCoordinateNearest(VerticalCoordinateInterpolator):
    """Nearest z column (face or node registered z), linear in time.

    For node registered z this is the nearest corner of the particle's cell. For face registered z the nearest cell
    centre is the particle's own cell, so this is the same as XVerticalCoordinateConstant.
    """

    def columns(
        self, grid_positions: dict[Literal["T", "X", "Y", "Z"], dict[str, np.ndarray]], grid: XGrid
    ) -> np.ndarray:
        """Return the nearest vertical-coordinate column.

        Parameters
        ----------
        grid_positions : dict
            Grid indices and barycentric coordinates for each particle.
        grid : XGrid
            Structured grid containing the time-varying vertical coordinate.
        """
        if get_dim_position(grid.sgrid_metadata, grid.z.dims[-1]) == "face":
            return XVerticalCoordinateConstant().columns(grid_positions, grid)
        return self._columns_from_scalar(XNearest(), grid_positions, grid)
