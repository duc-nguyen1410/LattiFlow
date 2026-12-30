"""Progress lines for the example scripts: step, speed, time passed and time left.

    from progress import Progress, run

    run(sim, 20000, "warm-up: ")       # sim.run(steps=20000) in pieces, a line about every 2 s

    p = Progress(total_steps)          # in a loop that already runs in pieces
    for k in range(pieces):
        sim.run(steps=n)
        p.update(sim, n)

The speed is in MLUPS (million lattice updates per second), as measured by the solver
for its last piece.
"""
import time


class Progress:
    """Prints a line when `interval` seconds have passed since the last one, and at the end."""

    def __init__(self, total, label="", interval=2.0):
        self.total, self.label, self.interval = int(total), label, interval
        self.done = 0
        self.start = self.last = time.perf_counter()

    def update(self, sim, steps):
        self.done += int(steps)
        now = time.perf_counter()
        if now - self.last < self.interval and self.done < self.total:
            return
        self.last = now
        passed = now - self.start
        left = passed * (self.total - self.done) / self.done
        print(f"{self.label}step {self.done}/{self.total} ({100 * self.done / self.total:3.0f} %)  "
              f"{sim.mlups:6.0f} MLUPS  passed {passed:5.0f} s  left {left:5.0f} s", flush=True)


def run(sim, steps, label="", pieces=50):
    """sim.run(steps=steps) in `pieces` pieces with progress lines. Returns the solver time (s)."""
    steps = int(steps)
    progress, piece, done, seconds = Progress(steps, label), max(1, steps // pieces), 0, 0.0
    while done < steps:
        n = min(piece, steps - done)
        sim.run(steps=n)
        seconds += sim.run_seconds
        done += n
        progress.update(sim, n)
    return seconds
