# Release checklist

The steps of a release, in order. They follow the workflow
`.github/workflows/release.yml`, `CHANGELOG.md` and the version policy of the
[decision log](decisions.md) (entries 20, 21 and 28). A step marked
"to confirm" is not fixed by a file of the repository.

The commands use the version number as a shell variable. Set it first:

```bash
VERSION=X.Y.Z   # the version to release
```

## 1. Decide what the version contains

- A patch release (0.N.n) contains fixes only. Planned work goes into the next
  minor version (decision 20).
- A patch release is made from a branch `release-0.N` (for example
  `release-0.1`) that starts at the tag of the last release of that series and
  takes only the fixes. `development` collects the work towards the next minor
  version under "Unreleased", so a patch release is not cut from it. Afterwards
  merge the release branch back into `development`.

## 2. Tests on CPU and GPU

Continuous integration (`ci.yml`) runs only the short C++ suites and the Python
tests, on CPUs. Before a release run the full set, with the
seven long suites, on a developer's machine, for both builds
(setup: [Contributing](contributing.md)):

```bash
bash scripts/build.sh cpu   # CPU-only build in build/cpu, then every test
bash scripts/build.sh       # GPU build in build/release, then every test
```

MPI is paused ([MPI guide](mpi-guide.md)): a release needs no MPI tests.

Check that the `ci` and `docs` workflows are green on the commit to release.

## 3. Version number, in three places

| File | Line |
|---|---|
| `pyproject.toml` | `version = "..."` under `[project]` |
| `CMakeLists.txt` | `VERSION ...` in the `project(...)` call |
| `python/lattiflow/__init__.py` | `__version__ = "..."` |

`docs/conf.py` reads the version from `pyproject.toml`, so the site needs no
edit. Check that no place was missed:

```bash
grep -n "version = \"$VERSION\"" pyproject.toml
grep -n "VERSION $VERSION" CMakeLists.txt
grep -n "__version__ = \"$VERSION\"" python/lattiflow/__init__.py
```

Each command must print one line.

## 4. Changelog

In `CHANGELOG.md`, give the entries of the release a heading with the version
and the date, in the form of the earlier ones (`## 0.1.2 (2026-12-15)`), and
leave an "Unreleased" heading above it for the work that follows. Where the
text of other pages names a version ("From version ..."), check it is right.

Commit the version and the changelog, push, and wait for `ci` and `docs`.

## 5. Rehearsal: the release workflow without upload

On GitHub: Actions > release > Run workflow, on the branch of the release,
with "Upload to PyPI" left off. Or with the GitHub command line tool:

```bash
gh workflow run release.yml --ref "$(git branch --show-current)"
gh run watch
```

The run builds the source package (`python -m build --sdist`, `twine check`),
the Linux wheels (Python 3.10, 3.11, and 3.12 with the stable ABI, which
serves 3.12 and newer) and the Windows wheel (Python 3.12 and newer). Each
wheel job runs `pytest python/tests` on the wheel it built. All three jobs
must pass: the upload needs the Windows wheel too (decision 28). Without
"publish" nothing is uploaded.

## 6. Tag

The tag is `v` followed by the version, on the commit that passed the rehearsal:

```bash
git tag -a "v$VERSION" -m "LattiFlow $VERSION"
git push origin "v$VERSION"
```

## 7. Upload to PyPI

Upload the files that the rehearsal has built and tested. `RUN` is the number of
that run (`gh run list --workflow release.yml`):

```bash
gh workflow run release.yml --ref "$(git branch --show-current)" -f publish=true -f from_run=$RUN
gh run watch
```

The job `pypi-from-run` first checks that this run passed and that the tag of the
version is on its commit. Without `publish=true` it only makes these checks.

The older way builds and tests everything a second time before the upload. For it,
start the workflow on the tag, without `from_run`:

```bash
gh workflow run release.yml --ref "v$VERSION" -f publish=true
gh run watch
```

The upload uses trusted publishing (no token): on pypi.org the project
`lattiflow` has a trusted publisher with this repository, the workflow
`release.yml` and the environment `pypi`. A version uploaded to PyPI cannot be
uploaded again: a mistake found afterwards needs a new version number.

## 8. Check the install from PyPI

On Linux (or WSL2), in a fresh environment:

```bash
python3 -m venv /tmp/lattiflow-check
source /tmp/lattiflow-check/bin/activate
pip install "lattiflow==$VERSION"
python -c "import lattiflow; print(lattiflow.__version__)"
```

On Windows itself (PowerShell, Python 3.12 or newer; put the version in):

```powershell
py -m venv $env:TEMP\lattiflow-check
& $env:TEMP\lattiflow-check\Scripts\Activate.ps1
pip install lattiflow==X.Y.Z
python -c "import lattiflow; print(lattiflow.__version__)"
```

Both must print the new version, and pip must have installed a wheel, not
compiled the source package (the pip output names a `.whl` file). Then run the
first simulation of the [quick start](getting-started/quickstart.md) with
`device="cpu"`.

## 9. Move `main`

The site is published from `main` by the `docs` workflow, and the readme and
the PyPI page link to files on `main`. Move `main` to the released commit and
push it:

```bash
git checkout main
git merge --ff-only "v$VERSION"
git push origin main
```

To confirm: what to do when `main` cannot be fast-forwarded to the tag (for
example a patch release made while `main` already shows later work).

Check that the `docs` workflow ran on `main` and that
<https://duc-nguyen1410.github.io/LattiFlow/> shows the new version.

## 10. conda-forge

The conda-forge recipe is not in this repository. The package was submitted
and is under review ([Install](index.md#install)). To confirm: once it is
accepted, each release needs the version and the checksum of the source
package from PyPI updated in the recipe of the feedstock; until then there is
nothing to do in this step.

## After the release

- Open the next "Unreleased" section in `CHANGELOG.md` if step 4 did not.
- To confirm: whether `docs/Lattiflow_documentation.pdf` is rebuilt at a
  release (decision 14 says the PDF is rebuilt at a release only, and that
  whether it stays tracked was left open).
