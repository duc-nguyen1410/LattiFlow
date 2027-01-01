# How to cite LattiFlow

There is no paper on LattiFlow yet. If you use it in your work, please cite the software. Each version since 0.5.0 is
archived on [Zenodo](https://doi.org/10.5281/zenodo.25783574), a public archive that gives it a DOI.

## The reference

Nguyen, V. D. (2027). *LattiFlow: fluid flow simulation from Python with the lattice Boltzmann method, on CPUs and
GPUs* (version 0.6.0). Zenodo. <https://doi.org/10.5281/zenodo.25783574>

The same for BibTeX:

```bibtex
@software{lattiflow,
  author    = {Nguyen, Van Duc},
  title     = {{LattiFlow}: fluid flow simulation from {Python} with the
               lattice {Boltzmann} method, on {CPUs} and {GPUs}},
  year      = {2027},
  version   = {0.6.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25783574}
}
```

Put in the version that you used. This command prints it:

```bash
python -c "import lattiflow; print(lattiflow.__version__)"
```

## Which DOI

- 10.5281/zenodo.25783574 stands for all versions. It always leads to the newest one.
- Each version also has a DOI of its own. The [Zenodo page](https://doi.org/10.5281/zenodo.25783574) lists them under "Versions". Take that one if your
  readers must find exactly the version you used.

## The methods behind a result

LattiFlow uses published methods. The page Methods [lists the papers](../methods.md#20-references) they come from, and
most [examples](../examples/index.md) name the published results they are compared with. If your work depends on one
of them, cite that paper too.
