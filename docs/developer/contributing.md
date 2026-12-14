# Contributing

This page is a stub: it states how to build and test a change. The source is
at <https://github.com/duc-nguyen1410/LattiFlow>.

## Build and test

After the one-time setup of the
[installation](../getting-started/installation.md), from the repository root:

```bash
bash scripts/build.sh                     # build + all tests (about 20 minutes)
bash scripts/build.sh release --no-test   # build only
```

`ctest` runs the C++ suites and the Python tests. The MPI build and its tests:

```bash
bash scripts/build.sh mpi --no-test          # preset "mpi": -DLATTIFLOW_ENABLE_MPI=ON, in build/mpi
conda activate LattiFlow
ctest --test-dir build/mpi -R mpi --output-on-failure
```

## Where things are

[Reading the code](../code-guide.md) explains how the source is organised;
[Algorithms, file by file](../algorithms/README.md) has one page per source
file. The documentation is built as described in
[Building this site](../README-site.md).
