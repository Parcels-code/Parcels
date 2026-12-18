import numpy as np
import pytest

import parcels
from parcels._core.statuscodes import FieldOutOfBoundError
from parcels._datasets.structured.generated import simple_UV_dataset


@pytest.mark.parametrize("offset", [-200, 200])
def test_sampling_outside_grid_on_either_side_raises(offset):
    fieldset = parcels.FieldSet.from_sgrid_conventions(simple_UV_dataset())

    def sample_outside(particles, fieldset):
        fieldset.UV[particles.t, particles.z, particles.y, particles.x + offset, particles]

    one_sec = np.timedelta64(1, "s")
    pset = parcels.ParticleSet(fieldset, x=[0], y=[0], z=[0])
    with pytest.raises(FieldOutOfBoundError):
        pset.execute(sample_outside, runtime=one_sec, dt=one_sec, verbose_progress=False)
