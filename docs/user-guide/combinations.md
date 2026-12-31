# What works together

Most features of LattiFlow work together in one run. This page shows the pairs that do
not. It is made from the same table in the code that writes the error messages.

## At a glance

Look for one feature in a row and the other one in a column. An empty field means that
the two work together.

- **✕** They do not work together.
- **○** They do not work together on one kind of grid, or in 2D only.

What holds for scalars holds for everything that needs a scalar, such as a reaction. One rule is
not in the table: all scalars of one reaction are lattice scalars, or all are finite-volume scalars.

Not tested yet: [flat ice](ice.md#flat-ice-that-melts-slowly) with `lattiflow.ecs`.

Point at a mark to read the reason. The full text is [below](#reasons-and-ways-out).

```{include} ../api/generated/combinations-matrix.md
```

## The call tells you

You need not learn the table. The call that adds the second feature stops, says why, and
names a way out if there is one:

```python
import lattiflow as lf

sim = lf.Simulation((1.0, 1.0), ref_length=1.0, cells=32, ref_velocity=1.0,
                    viscosity=0.01, density=1.0, smagorinsky=0.1)
try:
    sim.set_viscosity(lambda x: 0.01 + 0.01 * x)
except ValueError as error:
    print(error)
```

It prints

```text
the Smagorinsky model (LES) cannot be combined with a viscosity per cell
(set_viscosity): both set the viscosity of a cell. Way out: put the eddy
viscosity into the formula.
```

On a refined grid the message may come only at the first `run()`, because the grid is built then.
To see it before a run, call [`lf.check(sim)`](preflight.md).

`print(lf.combinations.table())` prints the whole table.

## Reasons and ways out

One list for each column of the table above, with the number of its pairs.

```{include} ../api/generated/combinations-lists.md
```
