from __future__ import annotations

import operator
from copy import copy
from typing import Any

import numpy as np

from parcels._compat import _attrgetter_helper
from parcels._core.mesh import FlatMesh, SphericalMesh
from parcels._core.statuscodes import StatusCode
from parcels._core.utils.array_backend import array_namespace
from parcels._core.utils.string import _assert_str_and_python_varname
from parcels._repr_utils import particleclass_repr, variable_repr

__all__ = ["Particle", "ParticleClass", "Variable"]
_TO_WRITE_OPTIONS = [True, False]
_DEFAULT_MESH = SphericalMesh()


class Variable:
    """Descriptor class that delegates data access to particle data.

    Parameters
    ----------
    name : str
        Variable name as used within kernels
    dtype :
        Data type (numpy.dtype) of the variable
    initial :
        Initial value of the variable. Note that this can also be a Field object,
        which will then be sampled at the location of the particle
    to_write : bool, optional
        Controls whether Variable is written to output file.
    attrs : dict, optional
        Attributes to be stored with the variable when written to file. This can include metadata such as units, long_name, etc.
    """

    def __init__(
        self,
        name,
        dtype: np.dtype[Any] | type[np.generic] = np.float32,
        initial=0,
        to_write: bool = True,
        attrs: dict | None = None,
    ):
        _assert_str_and_python_varname(name)

        try:
            dtype = np.dtype(dtype)
        except (TypeError, ValueError) as e:
            raise TypeError(f"Variable dtype must be a valid numpy dtype. Got {dtype=!r}") from e

        if to_write not in _TO_WRITE_OPTIONS:
            raise ValueError(f"to_write must be one of {_TO_WRITE_OPTIONS!r}. Got {to_write=!r}")

        if attrs is None:
            attrs = {}

        if not to_write:
            if attrs != {}:
                raise ValueError(f"Attributes cannot be set if {to_write=!r}.")

        self._name = name
        self.dtype = dtype
        self.initial = initial
        self.to_write = to_write
        self.attrs = attrs

    @property
    def name(self):
        """Name of the particle variable."""
        return self._name

    def __repr__(self):
        return variable_repr(self)


class ParticleClass:
    """Define a class of particles. This is used to generate the particle data which is then used in the simulation.

    Parameters
    ----------
    variables : list[Variable]
        List of Variable objects that define the particle's attributes.

    """

    def __init__(self, variables: list[Variable]):
        if not isinstance(variables, list):
            raise TypeError(f"Expected list of Variable objects, got {type(variables)}")
        if not all(isinstance(var, Variable) for var in variables):
            raise ValueError(f"All items in variables must be instances of Variable. Got {variables=!r}")

        self.variables = variables

    def __repr__(self):
        return particleclass_repr(self)

    def add_variable(self, variable: Variable | list[Variable]):
        """Add a new variable to the Particle class. This returns a new Particle class with the added variable(s).

        Parameters
        ----------
        variable : Variable or list[Variable]
            Variable or list of Variables to be added to the Particle class.
            If a list is provided, all variables will be added to the class.
        """
        if isinstance(variable, Variable):
            variable = [variable]

        for var in variable:
            if not isinstance(var, Variable):
                raise TypeError(f"Expected Variable, got {type(var)}")

        _assert_no_duplicate_variable_names(existing_vars=self.variables, new_vars=variable)

        return ParticleClass(variables=self.variables + variable)


def _assert_no_duplicate_variable_names(*, existing_vars: list[Variable], new_vars: list[Variable]):
    existing_names = {var.name for var in existing_vars}
    for var in new_vars:
        if var.name in existing_names:
            raise ValueError(f"Variable name already exists: {var.name}")
        existing_names.add(var.name)


def _get_spatial_units(mesh: SphericalMesh | FlatMesh) -> dict[str, str]:
    if isinstance(mesh, SphericalMesh):
        return {"x": "degrees_east", "lon": "degrees_east", "y": "degrees_north", "lat": "degrees_north"}
    if isinstance(mesh, FlatMesh):
        return {"x": "m", "lon": "m", "y": "m", "lat": "m"}
    raise TypeError(f"Unknown mesh type: {type(mesh).__name__}")


def _particle_class_with_mesh(
    particle: ParticleClass,
    mesh: SphericalMesh | FlatMesh,
    z_units: str | None = None,
) -> ParticleClass:
    units = _get_spatial_units(mesh)
    if z_units is not None:
        units["z"] = z_units
    variables = []
    for var in particle.variables:
        if var.to_write and var.name in units:
            var = copy(var)
            var.attrs = {**var.attrs, "units": units[var.name]}
        variables.append(var)
    return ParticleClass(variables=variables)


def get_default_particle(
    spatial_dtype: type[np.float32] | type[np.float64],
    mesh: SphericalMesh | FlatMesh = _DEFAULT_MESH,
) -> ParticleClass:
    if spatial_dtype not in [np.float32, np.float64]:
        raise ValueError(f"spatial_dtype must be np.float32 or np.float64. Got {spatial_dtype=!r}")

    spatial_units = _get_spatial_units(mesh)

    return ParticleClass(
        variables=[
            Variable(
                "t",
                dtype=np.float64,
                attrs={
                    "standard_name": "time",
                    "units": "seconds",
                    "axis": "T",
                },  # "units" and "calendar" gets updated/set if working with cftime time domain
            ),
            Variable(
                "z",
                dtype=spatial_dtype,
                attrs={"standard_name": "vertical coordinate", "units": "m", "positive": "down"},
            ),
            Variable(
                "y",
                dtype=spatial_dtype,
                attrs={
                    "standard_name": "latitude",
                    "units": spatial_units["y"],
                    "axis": "Y",
                },
            ),
            Variable(
                "x",
                dtype=spatial_dtype,
                attrs={
                    "standard_name": "longitude",
                    "units": spatial_units["x"],
                    "axis": "X",
                },
            ),
            Variable("dz", dtype=spatial_dtype, to_write=False),
            Variable("dy", dtype=spatial_dtype, to_write=False),
            Variable("dx", dtype=spatial_dtype, to_write=False),
            Variable(
                "particle_id",
                dtype=np.int64,
                attrs={
                    "long_name": "Unique identifier for each particle",
                    "cf_role": "trajectory_id",
                },
            ),
            Variable("dt", dtype=np.float64, initial=1.0, to_write=False),
            Variable("state", dtype=np.int32, initial=StatusCode.Success, to_write=False),
        ]
    )


Particle = get_default_particle(np.float32)
"""The default Particle used in Parcels simulations."""


def create_particle_data(
    *,
    pclass: ParticleClass,
    nparticles: int,
    ngrids: int,
    initial: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    if initial is None:
        initial = {}

    variables = {var.name: var for var in pclass.variables}

    assert "ei" not in initial, "'ei' is for internal use, and is unique since is only non 1D array"

    dtypes = {var.name: var.dtype for var in variables.values()}

    for var_name in initial:
        if var_name not in variables:
            raise ValueError(f"Variable {var_name} is not defined in the ParticleClass.")

        values = initial[var_name]
        if values.shape != (nparticles,):
            raise ValueError(f"Initial value for {var_name} must have shape ({nparticles},). Got {values.shape=}")

        initial[var_name] = values.astype(dtypes[var_name])

    data = {"ei": np.zeros((nparticles, ngrids), dtype=np.int32), **initial}

    vars_to_create = {k: v for k, v in variables.items() if k not in data}

    for var in vars_to_create.values():
        _create_variable_data(var=var, nparticles=nparticles, data=data)
    return data


def _create_variable_data(*, var: Variable, nparticles: int, data: dict[str, np.ndarray]):
    if isinstance(var.initial, operator.attrgetter):
        name_to_copy = var.initial(_attrgetter_helper)
        data[var.name] = data[name_to_copy].copy()
    else:
        data[var.name] = array_namespace(*data.values()).full(
            shape=(nparticles,),
            fill_value=var.initial,
            dtype=var.dtype,
        )
