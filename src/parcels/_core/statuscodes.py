"""Handling of Errors and particle status codes"""

__all__ = [
    "AllParcelsErrorCodes",
    "CalendarError",
    "FieldOutOfBoundError",
    "FieldSamplingError",
    "OutsideTimeInterval",
    "StatusCode",
    "_raise_field_interpolation_error",
    "_raise_field_out_of_bound_error",
    "_raise_field_out_of_bound_surface_error",
    "_raise_general_error",
    "_raise_grid_searching_error",
    "_raise_outside_time_interval_error",
]


class StatusCode:
    """Class defining the status codes for particles.state."""

    Success = 0
    EndofLoop = 1
    Repeat = 20
    Delete = 30
    StopExecution = 40
    StopAllExecution = 41
    Error = 50
    ErrorInterpolation = 51
    ErrorGridSearching = 52
    ErrorOutOfBounds = 60
    ErrorThroughSurface = 61
    ErrorOutsideTimeInterval = 70


def _print_particle_info(particles):
    return f"{len(particles)} particle(s):\n" + "\n".join(
        f"particle_id: {particles[i].particle_id:d} at (t={particles[i].t}, z={particles[i].z}, "
        f"y={particles[i].y}, x={particles[i].x})"
        for i in range(len(particles))
    )


class FieldInterpolationError(RuntimeError):
    """Utility error class to propagate NaN field interpolation."""

    pass


def _raise_field_interpolation_error(particles):
    raise FieldInterpolationError(f"Field interpolation returned NaN for {_print_particle_info(particles)}")


class FieldOutOfBoundError(RuntimeError):
    """Utility error class to propagate out-of-bound field sampling."""

    pass


def _raise_field_out_of_bound_error(particles):
    raise FieldOutOfBoundError(f"Field sampled out-of-bound for {_print_particle_info(particles)}")


class FieldOutOfBoundSurfaceError(RuntimeError):
    """Utility error class to propagate out-of-bound field sampling at the surface."""

    pass


def _raise_field_out_of_bound_surface_error(particles) -> None:
    raise FieldOutOfBoundSurfaceError(
        f"Field sampled out-of-bound at the surface for {_print_particle_info(particles)}"
    )


class FieldSamplingError(RuntimeError):
    """Utility error class to propagate field sampling errors."""

    pass


class GridSearchingError(RuntimeError):
    """Utility error class to propagate grid searching errors."""

    pass


def _raise_grid_searching_error(particles):
    raise GridSearchingError(f"Grid searching failed for {_print_particle_info(particles)}")


class CalendarError(ValueError):
    """Exception raised when the calendar of a field is not compatible with the rest of the Fields. The user should ensure that they only add fields to a FieldSet that have compatible CFtime calendars."""


class GeneralError(RuntimeError):
    """Utility error class to propagate general errors."""

    pass


def _raise_general_error(particles):
    raise GeneralError(f"General error occurred for {_print_particle_info(particles)}")


class OutsideTimeInterval(RuntimeError):
    """Error raised when particles are sampled outside the fieldset time domain.

    Parameters
    ----------
    time : float or numpy.datetime64
        Time requested for field sampling.
    """

    def __init__(self, time):
        message = f"Particles sampled outside time domain at time {time}."
        super().__init__(message)


def _raise_outside_time_interval_error(particles):
    raise OutsideTimeInterval(particles.t)


AllParcelsErrorCodes: dict[type[Exception], int] = {
    FieldInterpolationError: StatusCode.ErrorInterpolation,
    FieldOutOfBoundError: StatusCode.ErrorOutOfBounds,
    FieldOutOfBoundSurfaceError: StatusCode.ErrorThroughSurface,
    GridSearchingError: StatusCode.ErrorGridSearching,
    OutsideTimeInterval: StatusCode.ErrorOutsideTimeInterval,
    GeneralError: StatusCode.Error,
}
