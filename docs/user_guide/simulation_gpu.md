# 📖 Running Parcels on a GPU

Parcels currently supports GPU acceleration of particle trajectory computations through CuPy. In order to use GPU acceleration, ensure that the data variables of your xarray or uxarray dataset are held in [CuPy](https://cupy.dev) arrays.
Once you do this, Parcels will recognise that your data is in CuPy arrays, and will store particle data in CuPy as well, therefore the entire simulation (finding the particles on the grid, interpolating the fields and running the kernels)
will be performed on the GPU.

## Requirements

Parcels does not install or manage GPU software. To run on a GPU, you need a working installation of CuPy for your GPU:

- for NVIDIA GPUs, CuPy built for the CUDA version that your driver supports;
- for AMD GPUs, CuPy built for the ROCm version installed on your system.

See the [CuPy installation guide](https://docs.cupy.dev/en/stable/install.html) for both. Check that CuPy works on its own before using it with Parcels, for example with

```bash
python -c "import cupy; print(cupy.arange(3).sum())"
```

Parcels uses CuPy only through NumPy's dispatch protocols, so it has no CUDA or ROCm requirements of its own beyond those of CuPy. It has been tested with:

| GPU         | Platform  | CuPy |
| ----------- | --------- | ---- |
| NVIDIA V100 | CUDA 12.9 | 14.2 |
| AMD MI210   | ROCm 7.0  | 14.2 |

Other GPUs and versions that CuPy supports are expected to work, but have not been tested.

In our benchmarks, Parcels has run faster with CUDA on an NVIDIA GPU than with ROCm on AMD GPUs, which is likely due to more optimised host to device copies.

## Moving the field data to the GPU

Holding your xarray or uxarray data variables on a GPU is as easy as copying directly into CuPy:
```{code-block} python
import cupy
import parcels

for name in ("U", "V"): # include any other relevant variables from your dataset here!
    ds[name] = ds[name].copy(data=cupy.asarray(ds[name].values))

fieldset = parcels.FieldSet.from_sgrid_conventions(ds)
pset = parcels.ParticleSet(fieldset, x=lon, y=lat)  # the particle data is now held in CuPy as well
pset.execute(parcels.kernels.AdvectionRK2, runtime=runtime, dt=dt) # this pset.execute now runs on the GPU!
```

The same works for a uxarray dataset and {py:func}`parcels.FieldSet.from_ugrid_conventions`.

Since `ds[name].values` loads the whole variable, all field data has to fit in the memory of the GPU. We are currently working on expanding Parcels backends to integrate with GPU acceleration, which would allow you to run
GPU-accelerated simulations on field data larger than GPU memory. Note that this also means that simulations that call {py:meth}`parcels.FieldSet.to_chunk_cached_arrays` are not GPU accelerated. Similarly, a {py:class}`parcels.FieldSet`
with fields held in both NumPy and CuPy is not supported. Particle output is written as usual. Parcels copies the particle data to the host when it writes to a {py:class}`parcels.ParticleFile`.

## When to use a GPU

The advantage of using a GPU is that it computes the updates of all particles in a time step at the same time, at the cost of small host to device copies. As a result, GPU acceleration is most effective for simulations with large particle counts.
For small particle counts, running purely on the CPU with NumPy is likely faster. During performance testing on our systems, we found that the GPU typically becomes faster somewhere between 1e4 and 1e5 particles (Figure 1). Timing a short
run on your own setup is the most reliable way to understand whether GPU acceleration makes a difference for your simulation setup.

## Limitations

- Time-varying vertical coordinates (a 4D `depth` on structured grids, a 3D `z` on unstructured grids) are not supported with field data held in CuPy.
