# Build, test and continuous integration

This page states how to build and test a change. The source is
at <https://github.com/duc-nguyen1410/LattiFlow>.

## Build and test

After the one-time setup of the
[installation](../getting-started/installation.md), from the repository root:

```bash
bash scripts/build.sh                     # build + all tests (the first GPU build takes about 13 minutes on 32 cores)
bash scripts/build.sh release --no-test   # build only
```

`ctest` runs the C++ suites and the Python tests. MPI is paused ([MPI guide](../mpi-guide.md)). To continue
this part, build and test it with:

```bash
bash scripts/build.sh mpi --no-test          # preset "mpi": -DLATTIFLOW_ENABLE_MPI=ON, in build/mpi
conda activate LattiFlow
ctest --test-dir build/mpi -R mpi --output-on-failure
```

**Continuous integration.** On every push to `development` and `main` and on every pull request to
them, the workflow `.github/workflows/ci.yml` builds LattiFlow without a GPU (4 CPUs) and runs the
short C++ suites (`ctest -LE long`) and the Python tests, in two jobs at the same time. Another job installs the
package and runs the teaching notebooks. The job with the MPI tests (1, 2 and 4 ranks) runs only when the workflow is started by hand.
A run takes about an hour. It has no GPU job, because the runners have no GPU: the
Python tests that need a GPU are skipped there, and pytest lists them. The seven long suites
(`boundaries`, `refined`, `refined_3d`, `refined_ibm`, `refined_curved`, `geometry`, `ibm`, CTest label `long`), all GPU cases and
the examples at full length run only on a developer's machine: run the full `ctest` there before a release.
The Python tests run most of the examples with short settings.

## Where things are

[Reading the code](../code-guide.md) explains how the source is organised;
[Algorithms, file by file](../algorithms/README.md) has one page per source
file. The documentation is built as described in
[Building this site](../README-site.md).
