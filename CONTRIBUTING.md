# Contributing

How to build LattiFlow from source, test a change and send it. The commands
run from the repository root on Linux or on WSL2 under Windows.

## Get the code and build it

You need `git` and [Miniforge](https://github.com/conda-forge/miniforge)
installed in `~/miniforge3` (the scripts look for it there). No `sudo` is
needed. [Installation](docs/getting-started/installation.md) explains each step.

```bash
git clone https://github.com/duc-nguyen1410/LattiFlow.git
cd LattiFlow
git checkout development
```

**Without a GPU (CPU-only build).** Needs neither a GPU nor the CUDA toolkit:

```bash
bash scripts/setup_wsl_env.sh --cpu   # one-time: conda env "LattiFlow", Kokkos with OpenMP
bash scripts/build.sh cpu             # configures, builds build/cpu and runs its tests
```

**With an NVIDIA GPU.** Kokkos is built with CUDA and OpenMP:

```bash
bash scripts/setup_wsl_env.sh             # one-time: conda env "LattiFlow", CUDA compiler, Kokkos
bash scripts/build.sh                     # builds build/release and runs all tests
bash scripts/build.sh release --no-test   # build only
```

The first GPU build takes long: about 13 minutes on 32 cores of a server, with the kernel files
compiled in parallel. Later builds compile only what changed.

The setup script finds the type of the GPU itself; to build for another one set
`KOKKOS_ARCH` as the installation page describes. The presets `cpu`, `release`, `debug` and `mpi`
are defined in `CMakePresets.json`; `scripts/build.sh <preset>` uses them.

## Run the tests

`scripts/build.sh` runs the tests after the build. The tests take the Python package from the build folder,
and the build copies it there: after a change of a `.py` file, build again. To run them again:

```bash
conda activate LattiFlow
ctest --preset cpu                 # every C++ suite and the Python tests, CPU-only build
ctest --preset cpu -LE long        # the short set: without the seven suites labelled "long"
ctest --preset release             # the same with the GPU build
PYTHONPATH=build/cpu/python python -m pytest -q python/tests   # the Python tests alone
```

With the GPU build use `PYTHONPATH=build/release/python`. The Python tests that
need a GPU are skipped in a CPU-only build, and pytest lists them.

The C++ suites are the files `tests/test_*.cpp`, listed in `CMakeLists.txt`;
the Python tests are in `python/tests/`. The suites labelled `long` are
`boundaries`, `refined`, `refined_3d`, `refined_ibm`, `refined_curved`, `geometry` and `ibm`. Continuous
integration runs the short set and the Python tests on CPUs; it
has no GPU. A change to the C++ kernels must therefore also be tested with the
GPU build when a GPU is available. If you have none, say so in the pull request.
The MPI build and what continuous integration covers are described in
[Build, test and continuous integration](docs/developer/contributing.md).

## Build the documentation

The site is built with Sphinx from `docs/`
([Building this site](docs/README-site.md)); Python 3.12 or newer is needed.
The strict build fails on any warning, as the `docs` workflow does:

```bash
python3 -m venv ~/venvs/lattiflow-docs
source ~/venvs/lattiflow-docs/bin/activate
pip install -r docs/requirements.txt
sphinx-build -b html -E -W --keep-going docs build/site
```

Open `build/site/index.html`. A new page must be listed in a `toctree`.

## Branches and versions

- Work goes to the branch `development`: open pull requests against it.
- `main` holds the released version; the documentation site is published from it.
- Patch releases (0.N.n) contain fixes only. Planned work (new features, changed
  defaults) goes into the next minor version. See entries 20 and 21 of the
  [decision log](docs/decisions.md).

## What a change must contain

- A test that fails without the change and passes with it.
- A line in `CHANGELOG.md` under "Unreleased", in the fitting group (Added,
  Changed, Fixed). Say so when results change, and by how much.
- Documentation for every new public call: a docstring, and the guide or usage
  page of the feature.
- An entry in the [decision log](docs/decisions.md) when a default was chosen.
- Public API changes by addition only: existing calls, arguments and names keep
  working.
- Tolerances and pinned values in tests are not loosened to make a test pass.
  If a reference value has to change, explain why in the pull request and in
  the changelog.

## Where things are

[Reading the code](docs/code-guide.md) explains how the source is organised and
what happens in one time step. [Project layout](docs/developer/project-layout.md)
lists the files and folders. The steps of a release are in the
[release checklist](docs/release-checklist.md).

## Report a bug

Open an issue at <https://github.com/duc-nguyen1410/LattiFlow/issues> and include:

- the version: `python -c "import lattiflow; print(lattiflow.__version__)"`,
  and how it was installed (pip, or from source with the commit);
- the device (`cpu` or `gpu`, with the GPU model), the precision and the
  operating system;
- the lattice (D2Q9, D3Q19 or D3Q27) and the collision operator;
- a short script that shows the problem, with the output you got and the output
  you expected. Check [Known issues and limits](docs/known-issues.md) first.
