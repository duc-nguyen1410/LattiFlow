"""Runs the first script of docs/getting-started/student-quickstart.md and writes its velocity profile for draw.py (first_channel).

    python docs/pictures/first_channel_run.py      # needs lattiflow; a few seconds
"""
import pathlib
import re

import numpy as np

HERE = pathlib.Path(__file__).parent
PAGE = (HERE.parent / "getting-started" / "student-quickstart.md").read_text(encoding="utf-8")
names = {}
exec(re.search(r"```python\n(.*?)```", PAGE, flags=re.S).group(1), names)
sim = names["sim"]

y = np.asarray(sim.coordinates()[1]).reshape(-1)[:32]                     # cell centres (m)
u = np.asarray(sim.velocity()[0])[0]                                      # m/s, the same in every column
np.savetxt(HERE / "first_channel.csv", np.c_[1e3 * y, 1e3 * u], fmt="%.5f", delimiter=",", header="y (mm),u (mm/s)", comments="")
