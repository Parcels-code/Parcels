from __future__ import annotations

import types
import warnings
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from parcels._core.basegrid import GridType
from parcels._core.statuscodes import (
    StatusCode,
    _raise_field_interpolation_error,
    _raise_field_out_of_bound_error,
    _raise_field_out_of_bound_surface_error,
    _raise_general_error,
    _raise_grid_searching_error,
    _raise_outside_time_interval_error,
)
from parcels._core.utils.kernel_linting import validate_kernel
from parcels._core.warnings import FieldEvalWarning, KernelWarning
from parcels.kernels import (
    AdvectionAnalytical,
    AdvectionRK45,
)

if TYPE_CHECKING:
    from parcels._core.particleset import ParticleSet

KernelFunction = Callable[[Any, Any], Any]


ErrorsToThrow: dict[int, Callable[..., Any]] = {
    StatusCode.ErrorOutsideTimeInterval: _raise_outside_time_interval_error,
    StatusCode.ErrorOutOfBounds: _raise_field_out_of_bound_error,
    StatusCode.ErrorThroughSurface: _raise_field_out_of_bound_surface_error,
    StatusCode.ErrorInterpolation: _raise_field_interpolation_error,
    StatusCode.ErrorGridSearching: _raise_grid_searching_error,
    StatusCode.Error: _raise_general_error,
}


def _clip_dt_to_endtime(dt, time_to_endtime, compute_time_direction):
    """Clip dt so that particles do not step beyond the endtime, in the direction of integration.

    Returns
    -------
    clipped_dt :
        The clipped timestep array.
    dt_to_restore :
        List of (indices, values) pairs with the original dt of each newly clipped
        particle, so the caller can restore them after the step.
    """
    if compute_time_direction == 1:
        clipped_dt = np.maximum(np.minimum(dt, time_to_endtime), 0)
    else:
        clipped_dt = np.minimum(np.maximum(dt, -time_to_endtime), 0)

    newly_clipped = clipped_dt != dt
    indices = np.flatnonzero(newly_clipped)
    dt_to_restore = [(indices, dt[indices].copy())] if indices.size else []

    return clipped_dt, dt_to_restore


class Kernel:
    """Kernel object that encapsulates auto-generated code.

    Parameters
    ----------
    kernels :
        list of Kernel functions
    fieldset : parcels.Fieldset
        FieldSet object providing the field information (possibly None)
    pclass :
        pclass object for the kernel particle

    Notes
    -----
    A Kernel is either created from a <function ...> object
    or an ast.FunctionDef object.
    """

    def __init__(
        self,
        kernels: Sequence[KernelFunction],
        pset: ParticleSet,
    ):
        if not isinstance(kernels, list):
            raise ValueError(f"kernels must be a list. Got {kernels=!r}")

        for f in kernels:
            if not isinstance(f, types.FunctionType):
                raise TypeError(f"Argument `kernels` should be a function or list of functions. Got {type(f)}")
            validate_kernel(f)

        if len(kernels) == 0:
            raise ValueError("List of `kernels` should have at least one function.")

        self._fieldset = pset.fieldset
        self._pclass = pset._pclass
        self._pset = pset

        for f in kernels:
            self.assert_is_compatible(f)

        self._kernels: list[KernelFunction] = list(kernels)

    @property
    def pclass(self):
        return self._pclass

    @property
    def fieldset(self):
        return self._fieldset

    def _position_update(self, particles, fieldset):
        particles.x += particles.dx
        particles.y += particles.dy
        particles.z += particles.dz
        particles.t += particles.dt

        particles.dx = 0
        particles.dy = 0
        particles.dz = 0

        if hasattr(self.fieldset, "RK45_tol"):
            # Update dt in case it's increased in RK45 kernel
            particles.dt = particles.next_dt

    def assert_is_compatible(self, kernel):
        """
        Checks the integrity of the fieldset with the kernels.

        This function is to be called from the derived class when setting up the 'kernel'.
        """
        if self.fieldset is not None:
            if kernel is AdvectionAnalytical:
                if self._fieldset.U.interp_method != "cgrid_velocity":
                    raise NotImplementedError("Analytical Advection only works with C-grids")
                if self._fieldset.U.grid._gtype not in [GridType.CurvilinearZGrid, GridType.RectilinearZGrid]:
                    raise NotImplementedError("Analytical Advection only works with Z-grids in the vertical")
            elif kernel is AdvectionRK45:
                if not hasattr(self.fieldset, "RK45_tol"):
                    warnings.warn(
                        "Setting RK45 tolerance to 10 m. Use fieldset.add_context('RK45_tol', [distance]) to change.",
                        KernelWarning,
                        stacklevel=2,
                    )
                    self.fieldset.add_context("RK45_tol", 10)
                if self.fieldset.U.grid.mesh.is_spherical():
                    self.fieldset.context["RK45_tol"] = self.fieldset.RK45_tol / self.fieldset.U.grid.deg2m
                if not hasattr(self.fieldset, "RK45_min_dt"):
                    warnings.warn(
                        "Setting RK45 minimum timestep to 1 s. Use fieldset.add_context('RK45_min_dt', [timestep]) to change.",
                        KernelWarning,
                        stacklevel=2,
                    )
                    self.fieldset.add_context("RK45_min_dt", 1)
                if not hasattr(self.fieldset, "RK45_max_dt"):
                    warnings.warn(
                        "Setting RK45 maximum timestep to 1 day. Use fieldset.add_context('RK45_max_dt', [timestep]) to change.",
                        KernelWarning,
                        stacklevel=2,
                    )
                    self.fieldset.add_context("RK45_max_dt", 60 * 60 * 24)

    def merge(self, kernel: Kernel) -> Kernel:
        if not isinstance(kernel, type(self)):
            raise TypeError(f"Cannot merge {type(kernel)} with {type(self)}. Both should be of type {type(self)}.")

        assert self.fieldset == kernel.fieldset, "Cannot merge kernels with different fieldsets"
        assert self.pclass == kernel.pclass, "Cannot merge kernels with different particle types"

        return type(self)(
            self._kernels + kernel._kernels,
            self._pset,
        )

    def execute(self, pset, endtime, progress_callback: Callable[[float], None] | None = None):
        """Execute this Kernel over a ParticleSet for several timesteps.

        Parameters
        ----------
        pset :
            object of (sub-)type ParticleSet
        endtime :
            endtime of this overall kernel evaluation step
        progress_callback :
            Optional callback to report the current integration time as particles advance.
        """
        if len(pset) == 0:
            return StatusCode.StopAllExecution

        sign_dt = np.sign(pset.dt[0])
        if np.any(np.sign(pset.dt) != sign_dt):
            raise ValueError("All particle timesteps must have the same sign dt")

        pset._data["state"][:] = StatusCode.Success
        preserve_particle_dt = not hasattr(self.fieldset, "RK45_tol")

        while (len(pset) > 0) and np.any((pset.state == StatusCode.Success) | (pset.state == StatusCode.Repeat)):
            time_to_endtime = sign_dt * (endtime - pset.t)

            evaluate_particles = (pset.state == StatusCode.Success) & (time_to_endtime >= 0)
            if not np.any(evaluate_particles):
                return StatusCode.Success

            # adapt dt to end exactly on endtime
            pset.dt, dt_to_restore = _clip_dt_to_endtime(pset.dt, time_to_endtime, sign_dt)

            particles_to_evaluate = pset if np.all(evaluate_particles) else pset[evaluate_particles]

            # run kernels for all particles that need to be evaluated
            for f in self._kernels:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FieldEvalWarning)

                    f(particles_to_evaluate, self._fieldset)

                    # check for particles that have to be repeated
                    repeat_particles = pset.state == StatusCode.Repeat
                    while np.any(repeat_particles):
                        f(pset[repeat_particles], self._fieldset)
                        repeat_particles = pset.state == StatusCode.Repeat

                # a kernel may have changed dt; keep it from stepping past endtime in the next kernel
                pset.dt, newly_clipped = _clip_dt_to_endtime(pset.dt, time_to_endtime, sign_dt)
                dt_to_restore.extend(newly_clipped)

            # apply position/time update only to particles still in a normal state
            # (particles that signalled Stop*/Delete/errors should not have time/position advanced)
            update_particles = evaluate_particles & (pset.state == StatusCode.Success)
            if np.any(update_particles):
                pset.dt, newly_clipped = _clip_dt_to_endtime(pset.dt, time_to_endtime, sign_dt)
                dt_to_restore.extend(newly_clipped)
                particles_to_update = pset if np.all(update_particles) else pset[update_particles]
                self._position_update(particles_to_update, self._fieldset)

            if progress_callback is not None:
                current_time = np.min(pset.t) if sign_dt > 0 else np.max(pset.t)
                progress_callback(float(current_time))

            # Set particle state for particles that reached endtime
            particles_endofloop = (pset.state == StatusCode.Success) & (pset.t == endtime)
            pset[particles_endofloop].state = StatusCode.EndofLoop

            if preserve_particle_dt:
                for indices, values in dt_to_restore:
                    pset.dt[indices] = values

            # delete particles that signalled deletion
            indices = np.flatnonzero(pset.state == StatusCode.Delete)
            if len(indices) > 0:
                pset.remove_indices(indices)

            # check and throw errors
            if np.any(pset.state == StatusCode.StopAllExecution):
                return StatusCode.StopAllExecution

            for error_code, error_func in ErrorsToThrow.items():
                if np.any(pset.state == error_code):
                    inds = pset.state == error_code
                    if error_code == StatusCode.ErrorOutsideTimeInterval:
                        error_func(pset[inds].t)
                    else:
                        error_func(pset[inds].z, pset[inds].y, pset[inds].x)

        return pset
