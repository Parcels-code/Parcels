"""Collection of pre-built advection kernels."""

import numpy as np

from parcels._core.particle import Variable
from parcels._core.statuscodes import StatusCode
from parcels.kernels._integration import RK2, RK4

__all__ = [
    "AdvectionEE",
    "AdvectionRK2",
    "AdvectionRK2_3D",
    "AdvectionRK4",
    "AdvectionRK4_3D",
    "AdvectionRK45",
]


def rhs_uv(fieldset, t, z, y, x, particles):
    return fieldset.UV[t, z, y, x, particles]


def rhs_uvw(fieldset, t, z, y, x, particles):
    return fieldset.UVW[t, z, y, x, particles]


def AdvectionRK2(particles, fieldset):  # pragma: no cover
    """Advect particles in 2D with second-order Runge-Kutta integration.

    Parameters
    ----------
    particles : ParticleSet
        Particles to update.
    fieldset : FieldSet
        FieldSet containing the velocity fields.
    """
    u, v = RK2(particles, fieldset, rhs_uv)
    particles.dx += u * particles.dt
    particles.dy += v * particles.dt


def AdvectionRK2_3D(particles, fieldset):  # pragma: no cover
    """Advect particles in 3D with second-order Runge-Kutta integration.

    Parameters
    ----------
    particles : ParticleSet
        Particles to update.
    fieldset : FieldSet
        FieldSet containing the velocity fields.
    """
    u, v, w = RK2(particles, fieldset, rhs_uvw)
    particles.dx += u * particles.dt
    particles.dy += v * particles.dt
    particles.dz += w * particles.dt


def AdvectionRK4(particles, fieldset):  # pragma: no cover
    """Advect particles in 2D with fourth-order Runge-Kutta integration.

    Parameters
    ----------
    particles : ParticleSet
        Particles to update.
    fieldset : FieldSet
        FieldSet containing the velocity fields.
    """
    u, v = RK4(particles, fieldset, rhs_uv)
    particles.dx += u * particles.dt
    particles.dy += v * particles.dt


def AdvectionRK4_3D(particles, fieldset):  # pragma: no cover
    """Advect particles in 3D with fourth-order Runge-Kutta integration.

    Parameters
    ----------
    particles : ParticleSet
        Particles to update.
    fieldset : FieldSet
        FieldSet containing the velocity fields.
    """
    u, v, w = RK4(particles, fieldset, rhs_uvw)
    particles.dx += u * particles.dt
    particles.dy += v * particles.dt
    particles.dz += w * particles.dt


def AdvectionEE(particles, fieldset):  # pragma: no cover
    """Advect particles in 2D with explicit Euler integration.

    Parameters
    ----------
    particles : ParticleSet
        Particles to update.
    fieldset : FieldSet
        FieldSet containing the velocity fields.
    """
    (u1, v1) = fieldset.UV[particles]
    particles.dx += u1 * particles.dt
    particles.dy += v1 * particles.dt


def AdvectionRK45(particles, fieldset):  # pragma: no cover
    """Advection of particles using adaptive Runge-Kutta 4/5 integration.

    Note that this kernel requires a FieldSet with constants 'RK45_tol' (in meters),
    'RK45_min_dt' (in seconds) and 'RK45_max_dt' (in seconds).

    Time-step dt is halved if error is larger than fieldset.RK45_tol,
    and doubled if error is smaller than 1/10th of tolerance.

    Parameters
    ----------
    particles : ParticleSet
        Particles to update.
    fieldset : FieldSet
        FieldSet containing the velocity fields and RK45 tolerances.
    """
    if "next_dt" not in particles._data.keys():
        particles.add_variable(Variable("next_dt", dtype=np.float32, initial=particles.dt, to_write=False))

    sign_dt = np.sign(particles.dt)

    c = [1.0 / 4.0, 3.0 / 8.0, 12.0 / 13.0, 1.0, 1.0 / 2.0]
    A = [
        [1.0 / 4.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 32.0, 9.0 / 32.0, 0.0, 0.0, 0.0],
        [1932.0 / 2197.0, -7200.0 / 2197.0, 7296.0 / 2197.0, 0.0, 0.0],
        [439.0 / 216.0, -8.0, 3680.0 / 513.0, -845.0 / 4104.0, 0.0],
        [-8.0 / 27.0, 2.0, -3544.0 / 2565.0, 1859.0 / 4104.0, -11.0 / 40.0],
    ]
    b4 = [25.0 / 216.0, 0.0, 1408.0 / 2565.0, 2197.0 / 4104.0, -1.0 / 5.0]
    b5 = [16.0 / 135.0, 0.0, 6656.0 / 12825.0, 28561.0 / 56430.0, -9.0 / 50.0, 2.0 / 55.0]

    (u1, v1) = fieldset.UV[particles]
    x1 = particles.x + u1 * A[0][0] * particles.dt
    y1 = particles.y + v1 * A[0][0] * particles.dt
    (u2, v2) = fieldset.UV[particles.t + c[0] * particles.dt, particles.z, y1, x1, particles]
    x2 = particles.x + (u1 * A[1][0] + u2 * A[1][1]) * particles.dt
    y2 = particles.y + (v1 * A[1][0] + v2 * A[1][1]) * particles.dt
    (u3, v3) = fieldset.UV[particles.t + c[1] * particles.dt, particles.z, y2, x2, particles]
    x3 = particles.x + (u1 * A[2][0] + u2 * A[2][1] + u3 * A[2][2]) * particles.dt
    y3 = particles.y + (v1 * A[2][0] + v2 * A[2][1] + v3 * A[2][2]) * particles.dt
    (u4, v4) = fieldset.UV[particles.t + c[2] * particles.dt, particles.z, y3, x3, particles]
    x4 = particles.x + (u1 * A[3][0] + u2 * A[3][1] + u3 * A[3][2] + u4 * A[3][3]) * particles.dt
    y4 = particles.y + (v1 * A[3][0] + v2 * A[3][1] + v3 * A[3][2] + v4 * A[3][3]) * particles.dt
    (u5, v5) = fieldset.UV[particles.t + c[3] * particles.dt, particles.z, y4, x4, particles]
    x5 = particles.x + (u1 * A[4][0] + u2 * A[4][1] + u3 * A[4][2] + u4 * A[4][3] + u5 * A[4][4]) * particles.dt
    y5 = particles.y + (v1 * A[4][0] + v2 * A[4][1] + v3 * A[4][2] + v4 * A[4][3] + v5 * A[4][4]) * particles.dt
    (u6, v6) = fieldset.UV[particles.t + c[4] * particles.dt, particles.z, y5, x5, particles]

    x_4th = (u1 * b4[0] + u2 * b4[1] + u3 * b4[2] + u4 * b4[3] + u5 * b4[4]) * particles.dt
    y_4th = (v1 * b4[0] + v2 * b4[1] + v3 * b4[2] + v4 * b4[3] + v5 * b4[4]) * particles.dt
    x_5th = (u1 * b5[0] + u2 * b5[1] + u3 * b5[2] + u4 * b5[3] + u5 * b5[4] + u6 * b5[5]) * particles.dt
    y_5th = (v1 * b5[0] + v2 * b5[1] + v3 * b5[2] + v4 * b5[3] + v5 * b5[4] + v6 * b5[5]) * particles.dt

    kappa = np.sqrt(np.pow(x_5th - x_4th, 2) + np.pow(y_5th - y_4th, 2))

    good_particles = (kappa <= fieldset.RK45_tol) | (np.fabs(particles.dt) <= np.fabs(fieldset.RK45_min_dt))
    particles.dx += np.where(good_particles, x_5th, 0)
    particles.dy += np.where(good_particles, y_5th, 0)

    increase_dt_particles = (
        good_particles
        & (kappa <= fieldset.RK45_tol / 10)
        & (np.fabs(particles.dt * 2) <= np.fabs(fieldset.RK45_max_dt))
    )
    particles.next_dt = np.where(increase_dt_particles, particles.dt * 2, particles.dt)
    particles.next_dt = np.where(
        np.abs(particles.next_dt) > np.abs(fieldset.RK45_max_dt),
        fieldset.RK45_max_dt * sign_dt,
        particles.next_dt,
    )
    particles.state = np.where(good_particles, StatusCode.Success, particles.state)

    repeat_particles = np.invert(good_particles)
    particles.dt = np.where(repeat_particles, particles.dt / 2, particles.dt)
    particles.dt = np.where(
        np.abs(particles.dt) < np.abs(fieldset.RK45_min_dt),
        fieldset.RK45_min_dt * sign_dt,
        particles.dt,
    )
    particles.state = np.where(repeat_particles, StatusCode.Repeat, particles.state)
