# Performance

How fast LattiFlow runs six small cases, in double precision, the default. Higher is better. Every point is one
version, and its name opens the code. Each chart has its own scale. Point at a value for the exact numbers.

**Time of your own run** = cells × steps / speed. Example: 3D flow with 192³ cells and 100,000 steps on the A100
takes 162 s.

## GPU: NVIDIA A100

Million cells per second. 0.4.0 (27 December 2026) and 0.5.0 (30 December 2026) are releases. 3b019a7 and 2d09894 are
development versions, never released. They were slower; the cause was removed before 0.5.0.

```{raw} html
:file: speed_gpu.html
```

## CPU: AMD EPYC 7763, 16 cores

Million cells per second. The point is the median of 5 rounds, the vertical bar shows the rounds without the slowest
and the fastest one.

```{raw} html
:file: speed_cpu.html
```

## All numbers

Million cells per second. The last two columns are for 0.5.0: its change since 0.4.0, and the time of one step on
the grid of the case. Single precision (`precision="single"`) is often faster but less accurate: check that it is
enough for your case.

### GPU

| Case | Precision | 0.4.0 | 3b019a7 | 2d09894 | 0.5.0 | Change since 0.4.0 | Time per step |
|---|---|---:|---:|---:|---:|---:|---:|
| 2D flow | double | 9092 | 9094 | 9092 | 9079 | 0 % | 0.23 ms |
| 2D flow | single | 18001 | 18017 | 18009 | 17955 | 0 % | 0.12 ms |
| 3D flow | double | 4373 | 4373 | 4373 | 4372 | 0 % | 1.62 ms |
| 3D flow | single | 8791 | 8792 | 8792 | 8788 | 0 % | 0.81 ms |
| Body | double | 8705 | 7226 | 7163 | 8703 | 0 % | 0.24 ms |
| Body | single | 15284 | 11927 | 11787 | 15256 | 0 % | 0.14 ms |
| Convection | double | 3057 | 404 | 407 | 3056 | 0 % | 1.36 ms |
| Convection | single | 5701 | 444 | 444 | 5675 | 0 % | 0.73 ms |
| Refined grid | double | 955 | 923 | 923 | 1134 | +19 % | 2.40 ms |
| Refined grid | single | 1624 | 1578 | 1575 | 1811 | +12 % | 1.50 ms |
| Formula | double | – | 3768 | 3715 | 4604 | – | 0.46 ms |
| Formula | single | – | 6042 | 5937 | 7204 | – | 0.29 ms |

### CPU

| Case | Precision | 0.4.0 | 0.5.0 | Change since 0.4.0 | Time per step |
|---|---|---:|---:|---:|---:|
| 2D flow | double | 557 | 590 | +6 % | 0.89 ms |
| 2D flow | single | 603 | 612 | +2 % | 0.86 ms |
| 3D flow | double | 98 | 97 | −1 % | 9.09 ms |
| 3D flow | single | 208 | 208 | 0 % | 4.25 ms |
| Body | double | 498 | 507 | +2 % | 1.04 ms |
| Body | single | 535 | 540 | +1 % | 0.97 ms |
| Convection | double | 69 | 69 | −1 % | 7.62 ms |
| Convection | single | 115 | 110 | −5 % | 4.78 ms |
| Refined grid | double | 45 | 46 | +2 % | 59.54 ms |
| Refined grid | single | 77 | 77 | 0 % | 35.42 ms |
| Formula | double | – | 126 | – | 4.16 ms |
| Formula | single | – | 146 | – | 3.59 ms |

## How it is measured

- The versions run in turn in one job on one computer. A version that was measured before runs again in every job, so
  a change of the computer shows.
- The cases measure the time of a step, not the accuracy of a result.
- Other programs share the CPU node. Small differences on the CPU mean little.
- All measured values: [speed.csv](../speed.csv). To measure your own computer:

```bash
python scripts/speed.py --label 0.5.0 --out speed.csv
```

Speed of single features, of other computers and with more scalars or levels:
[more speed measurements](performance-details.md).

```{raw} html
:file: speed_look.html
```
