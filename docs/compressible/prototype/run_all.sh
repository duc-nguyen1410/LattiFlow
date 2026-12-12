#!/bin/bash
# Run every prototype check of docs/compressible/design.md (about 15-20 minutes on
# 4 CPU threads). Needs Python 3 with NumPy and Matplotlib only.
#   bash docs/compressible/prototype/run_all.sh
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
python viscosity.py        # 4.0  the correction term psi (seconds)
python sound_speed.py      # 4.1  sound speed at two temperatures (seconds)
python sod.py              # 4.2  Sod shock tube (seconds)
python vortex.py           # 4.3  isentropic vortex at Ma 0.5 (about 30 s)
python mach_limit.py       # 4.4  Mach limit scan (10-15 minutes)
python energy_variants.py  # 4.5  entropy against total energy (about 20 s)
