import os

import lattiflow

# Test grids are small: few CPU threads are much faster than many (per-step
# OpenMP synchronisation dominates otherwise).
lattiflow.initialize(num_threads=int(os.environ.get("LATTIFLOW_NUM_THREADS", "8")))
