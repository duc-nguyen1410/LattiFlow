# Installation

`pip install lattiflow` installs the CPU build without compiling anything on
Linux and WSL2 (see [Install](../index.md#install) on the front page). This
page builds LattiFlow from source, which a GPU needs and which is tuned for
your machine.

```{image} ../pictures/install_ways.png
:alt: A choice of three: pip for newcomers and small cases; when that is too slow, a build for the GPU if there is an NVIDIA GPU in the computer, else a build for the processor; each with what it needs and its commands
:width: 100%
:target: ../_images/install_ways.png
```

*The way on the left is on the front page; this page explains the other two. The times are
for the library alone (step 2 below). Click the picture to enlarge it.*

Linux or WSL2 on Windows; no `sudo` needed.

**You need:** Linux or WSL2 on Windows, an NVIDIA GPU with its driver (on WSL
the normal Windows driver is enough; without a GPU see
[the CPU-only build](installation.md#without-a-gpu-the-cpu-only-build)), `git`, and
[Miniforge](https://github.com/conda-forge/miniforge) installed in
`~/miniforge3` (the scripts look for it there). If you don't have Miniforge yet:

```bash
curl -L -O "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh -b -p ~/miniforge3
~/miniforge3/bin/conda init bash      # then open a new terminal
```

0. **Get the code.**
   ```bash
   cd ~
   git clone https://github.com/duc-nguyen1410/LattiFlow.git
   cd LattiFlow
   ```
   On WSL, clone into the Linux home as above, not under `/mnt/c` or `/mnt/d`: builds
   on the Windows drive are much slower. On our workstation, linking one test program
   took 62 s on `/mnt/d` and 0.7 s in the Linux file system.
1. **One-time setup.** Creates the `LattiFlow` conda env
   (GCC 12, CMake, CUDA `nvcc`, Python tools), downloads Kokkos 5.1.0 and
   builds it with CUDA + OpenMP into the env. The script reads the type of the
   GPU with `nvidia-smi`, so the command is the same for every NVIDIA card from
   the GTX 10xx to the RTX 50xx (CUDA 12.4; 12.8 for the RTX 50xx). Tested on an
   RTX 2000 Ada. To build for a GPU that is not in this computer, set
   `KOKKOS_ARCH`, e.g. `KOKKOS_ARCH=AMPERE86 bash scripts/setup_wsl_env.sh` for an RTX 30xx
   ([list of names](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html)).
   ```bash
   bash scripts/setup_wsl_env.sh
   ```
2. **Build and test.**
   ```bash
   bash scripts/build.sh                     # build + all tests
   bash scripts/build.sh release --no-test   # build only
   ```
   The first GPU build takes long. The solver kernels are split into many small files,
   which compile in parallel on all cores: with 32 compilers on 32 cores of a server (AMD EPYC
   7H12) the library took 13 minutes and used up to 22 GB of memory, 0.7 GB per compiler.
   Later builds compile only what changed.

   If you do not need refined grids in 3D, leave them out: the refined solver for D3Q19
   and D3Q27 is a quarter of a GPU build and 40 % of a CPU-only one (the library of the
   CPU-only build below took 10 instead of 17 minutes on 4 cores without it).
   `scripts/build.sh` takes no CMake options,
   so set the option once before it; the choice stays in `build/release`:
   ```bash
   conda activate LattiFlow
   unset CFLAGS CXXFLAGS CPPFLAGS   # conda's flags would replace the build's own
   cmake --preset release -DLATTIFLOW_REFINED_3D=OFF
   bash scripts/build.sh release --no-test
   ```
   For the CPU-only build use `cmake --preset cpu -DLATTIFLOW_REFINED_3D=OFF` and
   `bash scripts/build.sh cpu --no-test` instead of the last two lines.
   Creating a 3D refined solver in such a build raises an error that names the option;
   configure with `-DLATTIFLOW_REFINED_3D=ON` and build again to add it.

   If you work in 2D only, compile the 2D lattice alone: configure in the same way with
   `-DLATTIFLOW_LATTICES=D2Q9`. With 16 compilers at once the library then
   took 3 minutes, with or without the GPU part. The other names are `D3Q19` and
   `D3Q27`; give several as `"D2Q9;D3Q19"`. A solver with a lattice that is not in the build raises
   an error that names the option.

   The build has double precision only, the choice for research runs. For
   `precision="single"` configure in the same way with `-DLATTIFLOW_SINGLE_PRECISION=ON`,
   which doubles the number of kernel files.

   The refined solver is built for blocks of 16 cells, the default. For `block_size=32` or
   `64` configure in the same way with `-DLATTIFLOW_BLOCK_SIZES="16;32;64"`; the build then
   takes longer. The pip packages have blocks of 16 cells and both precisions.

   The script raises the stack limit (`ulimit -s unlimited`): the CUDA
   compilers need more than the default 8 MB for the kernel files and otherwise
   crash with "internal compiler error: Segmentation fault" at random places.
   Do the same if you run `cmake --build` yourself.
3. **Run.**
   ```bash
   export OMP_PROC_BIND=spread OMP_PLACES=threads
   ./build/release/lattiflow_run --lattice D2Q9 --device gpu --size 2048 --steps 2000
   ./build/release/lattiflow_run --dim 3 --device gpu --size 256   # D3Q19
   ./build/release/lattiflow_run --dim 3 --device gpu --size 256 --walls      # with walls
   ./build/release/lattiflow_cavity --re 100 --n 128 --device gpu                     # vs Ghia
   ```
   `--dim 3` picks D3Q19; use `--lattice D3Q27` for the 27-velocity set.
   `lattiflow_run` prints the speed in MLUPS (million lattice updates per second)
   plus mass and accuracy checks.
4. **Install the Python package** (into the `LattiFlow` env) and run an example:
   ```bash
   bash scripts/install_python.sh        # or: bash scripts/install_python.sh -e  (editable)
   conda activate LattiFlow
   python examples/cylinder.py --device gpu   # saves cylinder.png
   ```

## Without a GPU: the CPU-only build

A build made as above needs a GPU when it runs, also for `device="cpu"`
(Kokkos starts the CUDA backend it was built with). On a machine without one
(laptop, cluster login node, CI runner) use the CPU-only build instead. It
needs neither a GPU nor the CUDA toolkit:

```bash
bash scripts/setup_wsl_env.sh --cpu   # replaces step 1: no CUDA packages; Kokkos with OpenMP only
bash scripts/build.sh cpu             # replaces step 2: builds build/cpu and runs its tests
./build/cpu/lattiflow_run --lattice D2Q9 --device cpu --size 512 --steps 500
conda activate LattiFlow
PYTHONPATH=build/cpu/python python examples/cylinder.py --device cpu --cells 16 --time 10
```

`setup_wsl_env.sh --cpu` puts this Kokkos in
`~/.cache/lattiflow-build/kokkos-cpu`, outside the conda env, so on a machine
that has both, the GPU build above is not affected. In the CPU-only build
`lattiflow.gpu_available()` is false, `device="auto"` means the CPU, and
`device="gpu"` raises an error that says the build has no GPU support.
`scripts/install_python.sh` installs the GPU build only; use the Python
package of the CPU-only build through `PYTHONPATH` as above.

Next: the [quick start](quickstart.md).
