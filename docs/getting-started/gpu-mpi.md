# GPUs, CPUs and MPI

## Device and precision

One build holds the CUDA GPU backend and the OpenMP CPU backend; the device
and the precision are chosen at run time:

```python
import lattiflow

sim = lattiflow.Solver((256, 256, 128), tau=0.6,
                       device="gpu",          # "cpu", "gpu" or "auto"
                       precision="single")    # or "double" (default)
print(sim.backend, lattiflow.gpu_available())
```

For small grids on the CPU, use few threads
(`lattiflow.initialize(num_threads=8)` or `LATTIFLOW_NUM_THREADS=8`).

```{include} ../../readme.md
:relative-images:
:relative-docs: docs/
:start-after: "has one page per source file with flowcharts and debugging tips."
:end-before: "## Validation"
```

The [GPU and CPU guide](../gpu-guide.md) explains the memory layout, the
bandwidth limit, transfers between host and device, profiling and tuning.

## MPI (several CPUs or GPUs)

```{include} ../../readme.md
:relative-images:
:relative-docs: docs/
:start-after: "### MPI (several CPUs or GPUs)"
:end-before: "**Boundary tips**"
```
