"""
Typing support for Parcels.

This module contains type aliases used throughout Parcels as well as functions that are
used for runtime parameter validation (to ensure users are only using the right params).

"""

import os
from datetime import datetime
from typing import Literal

import numpy as np
from cftime import datetime as cftime_datetime

from parcels._core.mesh import TMesh  # noqa: F401
from parcels._sgrid.core import Padding

PathLike = str | os.PathLike
VectorType = Literal["3D", "2D"] | None  # corresponds with `vector_type`
TimeLike = datetime | cftime_datetime | np.datetime64

CfAxisSpatial = Literal["X", "Y", "Z"]
XgridAxis = CfAxisSpatial
XgcmAxisDirection = CfAxisSpatial | Literal["T"]
ParticlePositions = dict[str, float | np.ndarray]
GridPositionData = dict[str, np.ndarray]
GridPositions = dict[XgcmAxisDirection, GridPositionData]
UxGridPositions = dict[Literal["T", "Z", "FACE"], GridPositionData]
CfAxis = XgcmAxisDirection
GridPosition = Literal["face"] | Padding
VectorFields = dict[str, tuple[str, str] | tuple[str, str, str]]


def _is_xarray_object(obj):  # with no imports
    try:
        return "xarray.core" in obj.__module__
    except AttributeError:
        return False
