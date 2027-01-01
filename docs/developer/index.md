# Developer

- [Contributing](../contributing.md): how to get the code, build it, test a
  change and send it; what a change must contain; how to report a bug.
- [Build, test and continuous integration](contributing.md): the MPI build and
  what continuous integration covers.
- [Release checklist](../release-checklist.md): the steps of a release.
- Architecture: [Reading the code](../code-guide.md) explains how the source is
  organised and what happens in one time step;
  [Algorithms, file by file](../algorithms/README.md) has one page per source
  file with flowcharts and debugging tips.
- [Project layout](project-layout.md): the files and folders of the repository.
- [Building this site](../README-site.md), and [the home page](../home/README.md)
  with its scripts and clips.

## Records

The search of this site leaves these pages out, and also the release checklist and the pages on the site
itself:

- [Decision log](../decisions.md): the decisions on scope and design.
- [Feature catalogue](../feature-catalogue.md): for each feature, the test or script that validates it.
- [Baseline](../baseline.md): test counts and run times of the present code.
- [Design notes: compressible flow](../compressible/design.md): literature, model choice and prototype.

```{toctree}
:caption: Contribute
:hidden:
:maxdepth: 1

Contributing <../contributing>
Build, test and continuous integration <contributing>
Project layout <project-layout>
Release checklist <../release-checklist>
Building this site <../README-site>
The home page <../home/README>
```

```{toctree}
:caption: Records
:hidden:
:maxdepth: 1

Decision log <../decisions>
Feature catalogue <../feature-catalogue>
Baseline <../baseline>
Design notes: compressible flow <../compressible/design>
```
