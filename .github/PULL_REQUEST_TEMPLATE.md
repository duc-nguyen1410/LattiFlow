**What this changes, and why**


**How it was tested** (commands, device, result)


**Checklist** (see `CONTRIBUTING.md`)

- [ ] The pull request targets `development`.
- [ ] A test fails without the change and passes with it.
- [ ] `ctest --preset cpu` (or at least `ctest --preset cpu -LE long`) and `pytest python/tests` pass.
- [ ] C++ kernels changed: also tested with the GPU build (`ctest --preset release`), or stated here that no GPU was available.
- [ ] `CHANGELOG.md` has a line under "Unreleased"; it says so if results change.
- [ ] Every new public call is documented (docstring and guide or usage page).
- [ ] A default was chosen: there is an entry in `docs/decisions.md`.
- [ ] The public API changes by addition only: existing calls still work.
- [ ] No tolerance or pinned value in a test was loosened to make it pass.
- [ ] Docs changed: `sphinx-build -b html -E -W --keep-going docs build/site` passes.
