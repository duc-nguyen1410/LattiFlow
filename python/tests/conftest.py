import contextlib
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
# The same for single precision, which a build from source leaves out by default.
_SINGLE = lattiflow._core.single_precision_available()
_NO_SINGLE = "-DLATTIFLOW_SINGLE_PRECISION=ON"


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    if call.excinfo is None:
        return
    error = str(call.excinfo.value)
    if not _SINGLE and _NO_SINGLE in error:
        reason = "single precision (configured without -DLATTIFLOW_SINGLE_PRECISION=ON)"
    elif not _REFINED_3D and _NO_REFINED_3D in error:
        reason = "3D refined solver (configured with -DLATTIFLOW_REFINED_3D=OFF)"
    else:
        return
    rep = outcome.get_result()
    rep.outcome = "skipped"
    rep.longrepr = (str(item.path), item.location[1] or 0,
                    f"Skipped: this build has no {reason}")


@pytest.fixture
def file_size_limit():
    """``with file_size_limit(n):`` a write beyond n bytes of a file fails, as on a full disk
    (Python ignores the signal SIGXFSZ that goes with it)."""
    resource = pytest.importorskip("resource")   # not on Windows

    @contextlib.contextmanager
    def limit(n):
        soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
        resource.setrlimit(resource.RLIMIT_FSIZE, (n, hard))
        try:
            yield
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    return limit
