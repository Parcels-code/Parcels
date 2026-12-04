# 📖 Running Parcels on a GPU

Parcels computes in the array library that the field data is held in. If the data variables of your xarray or uxarray dataset are held in [CuPy](https://cupy.dev) arrays, Parcels holds the particle data in CuPy as well, and the whole simulation (finding the particles on the grid, interpolating the fields and running the kernels) runs on the GPU. Apart from moving the field data to the GPU, a script does not change.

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

In our benchmarks, Parcels has run faster with CUDA on an NVIDIA GPU than with ROCm on AMD GPUs, even though the AMD GPUs were more recent. Part of the difference is that copying field data from host memory to the GPU takes longer with ROCm.

## Moving the field data to the GPU

Hold the data variables of the fields in CuPy arrays before you create the FieldSet:

```{code-block} python
import cupy
import parcels

for name in ("U", "V"):
    ds[name] = ds[name].copy(data=cupy.asarray(ds[name].values))

fieldset = parcels.FieldSet.from_sgrid_conventions(ds)
pset = parcels.ParticleSet(fieldset, x=lon, y=lat)  # the particle data is held in CuPy as well
pset.execute(parcels.kernels.AdvectionRK2, runtime=runtime, dt=dt)
```

The same works for a uxarray dataset and {py:func}`parcels.FieldSet.from_ugrid_conventions`.

Since `ds[name].values` loads the whole variable, all field data has to fit in the memory of the GPU. Hold every field of a FieldSet in CuPy: a FieldSet that combines fields held in NumPy with fields held in CuPy is not supported. The Parcels Backends on the [performance page](simulation_performance.md) (ChunkCachedArray and WindowedArray) hold field data in NumPy, so a FieldSet that uses them runs on the CPU.

Particle output is written as usual. Parcels copies the particle data to the host when it writes to a {py:class}`parcels.ParticleFile`.

## When to use a GPU

A GPU computes all particles of a time step at once, so it pays off for simulations with many particles. With few particles a CPU is often faster. Timing a short run of your own setup on both is the most reliable way to choose.

## Limitations

- Time-varying vertical coordinates (a 4D `depth` on structured grids, a 3D `z` on unstructured grids) are not supported with field data held in CuPy.
- Array libraries that do not implement NumPy's dispatch protocols, such as PyTorch and JAX, are not supported.
- On AMD GPUs, we have seen intermittent wrong particle values in simulations where only some of the particles are computed at a time step, for example when particles are released at different times or deleted during the run. The cause has not been found. Simulations in which all particles are computed at every time step have given correct results.
