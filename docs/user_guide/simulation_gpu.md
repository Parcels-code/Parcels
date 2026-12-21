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

| GPU         | Platform                    | CuPy Version |
| ----------- | --------------------------- | ------------ |
| NVIDIA V100 | CUDA 12.0, 12.2, 12.4, 12.9 | 14.2         |
| NVIDIA V100 | CUDA 12.6                   | 14.1         |
| NVIDIA A100 | CUDA 12.9                   | 14.2         |
| AMD MI210   | ROCm 7.0, 7.2               | 14.2         |
| AMD MI210   | ROCm 7.1                    | 14.1         |
| AMD MI300A  | ROCm 7.0, 7.2               | 14.2         |
| AMD MI300A  | ROCm 7.1                    | 14.1         |

Parcels needs CuPy 14.1 or newer. Other GPUs and versions of CUDA and ROCm that CuPy supports are expected to work, but have not been tested.

## Moving the field data to the GPU

Moving the field data of a {py:class}`parcels.FieldSet` to the GPU is one call to {py:meth}`parcels.FieldSet.to_cupy_arrays`, before you create the {py:class}`parcels.ParticleSet`:

```{code-block} python
import parcels

fieldset = parcels.FieldSet.from_sgrid_conventions(ds)
fieldset.to_cupy_arrays()
pset = parcels.ParticleSet(fieldset, x=lon, y=lat)
# the particle data is now held in CuPy
# so this pset.execute runs on the GPU!
pset.execute(parcels.kernels.AdvectionRK2, runtime=runtime, dt=dt)
```

The same works for a uxarray dataset and {py:func}`parcels.FieldSet.from_ugrid_conventions`.

{py:meth}`~parcels.FieldSet.to_cupy_arrays` loads the whole of every field, so all field data has to fit in the memory of the GPU. We are currently working on expanding Parcels backends to integrate with GPU acceleration, which would allow you to run
GPU-accelerated simulations on field data larger than GPU memory. Until then, only field data held in CuPy is GPU accelerated. Dask-backed field data (for example from `xarray.open_mfdataset`), which a {py:class}`parcels.FieldSet`
wraps in chunk caches by default, runs on the CPU until you call {py:meth}`~parcels.FieldSet.to_cupy_arrays`. {py:meth}`parcels.FieldSet.to_numpy_arrays` moves the field data back to the CPU. A {py:class}`parcels.FieldSet` with fields held in both NumPy and CuPy is not supported. Particle output is written as usual. Parcels copies the particle data to the host when it writes to a {py:class}`parcels.ParticleFile`.

## When to use a GPU

The advantage of using a GPU is that it computes the updates of all particles in a time step at the same time, at the cost of host-to-device copies. As a result, GPU acceleration is most effective for simulations with large particle counts.
For small particle counts, running purely on the CPU with NumPy is likely faster. During performance testing on our systems, we found that the GPU typically becomes faster somewhere between 1e4 and 1e5 particles (Figure 1). Timing a short
run on your own setup is the most reliable way to understand whether GPU acceleration makes a difference for your simulation.

```{figure} ../_static/simulation_gpu_compute_time.png
:alt: Compute time against the number of particles, for NumPy on one CPU core and for CuPy on an NVIDIA V100, an NVIDIA A100 and an AMD MI300A
:width: 80%

Figure 1: Compute time of a one-day simulation with {py:obj}`parcels.kernels.AdvectionRK2_3D` (96 time steps of 15 minutes) on a curvilinear C-grid ocean model with 768 × 424 cells and 50 depth levels, against the number of particles. Compute time leaves out the time spent reading field data from disk. NumPy ran on one core of an AMD EPYC (Zen 4) CPU.
```

| Particles | NumPy, 1 CPU core | CuPy, NVIDIA V100 | CuPy, NVIDIA A100 | CuPy, AMD MI300A |
| --------- | ----------------- | ----------------- | ----------------- | ---------------- |
| 10³       | 2.84 s            | 6.31 s (0.45×)    | 6.08 s (0.47×)    | 4.56 s (0.62×)   |
| 10⁴       | 6.19 s            | 6.51 s (0.95×)    | 6.20 s (1.0×)     | 4.60 s (1.3×)    |
| 10⁵       | 36.7 s            | 6.54 s (5.6×)     | 6.23 s (5.9×)     | 5.02 s (7.3×)    |
| 10⁶       | 430 s             | 11.8 s (37×)      | 9.06 s (48×)      | 10.9 s (39×)     |
| 10⁷       | 6,184 s           | –                 | 52.4 s (118×)     | 78.4 s (79×)     |

The NVIDIA V100 only has 16 GB of GPU memory so it cannot fit the 10⁷ simulation.

## Limitations

- Time-varying vertical coordinates (a 4D `depth` on structured grids, a 3D `z` on unstructured grids) are not supported with field data held in CuPy.
