import os

import pytest

import lattiflow

# Test grids are small: few CPU threads are much faster than many (per-step
# OpenMP synchronisation dominates otherwise).
lattiflow.initialize(num_threads=int(os.environ.get("LATTIFLOW_NUM_THREADS", "8")))

# A build configured with -DLATTIFLOW_REFINED_3D=OFF has no 3D refined solver: a test
# that stops on the error saying so is reported as skipped, with the reason.
_REFINED_3D = getattr(lattiflow._core, "refined_3d_available", lambda: True)()
_NO_REFINED_3D = "-DLATTIFLOW_REFINED_3D=OFF"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if _REFINED_3D or call.excinfo is None or _NO_REFINED_3D not in str(call.excinfo.value):
        return
    rep = outcome.get_result()
    rep.outcome = "skipped"
    rep.longrepr = (str(item.path), item.location[1] or 0,
                    "Skipped: this build has no 3D refined solver (configured with "
                    "-DLATTIFLOW_REFINED_3D=OFF)")
