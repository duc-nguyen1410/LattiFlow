"""A build without a GPU backend (CMake preset "cpu"): what it reports and how device= behaves."""
import subprocess
import sys

import pytest

import lattiflow

pytestmark = pytest.mark.skipif(
    lattiflow.gpu_available(),
    reason="this build has a GPU backend; these tests are for the CPU-only build (preset cpu)")

SOLVERS = [lattiflow.Solver, lattiflow.RefinedSolver]


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps (Linux)")
def test_gpu_available_is_false_and_no_cuda_library_is_loaded():
    assert lattiflow.gpu_available() is False
    # In a new process, so that only lattiflow can have loaded a CUDA library.
    code = ("import lattiflow; lattiflow.Solver((8, 8)).run(1); "
            "print(sorted({line.split()[-1] for line in open('/proc/self/maps') if 'libcud' in line}))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


@pytest.mark.parametrize("make", SOLVERS)
def test_auto_is_the_cpu(make):
    s = make((32, 32))  # device="auto" is the default
    assert s.device == "cpu"
    # the Windows wheel uses Kokkos with C++ threads (the Microsoft compiler has no OpenMP 4.5)
    assert s.backend == ("Threads" if sys.platform == "win32" else "OpenMP")


@pytest.mark.parametrize("make", SOLVERS)
def test_gpu_request_says_that_the_build_has_no_gpu_support(make):
    with pytest.raises(RuntimeError, match="no GPU support.*build Lattiflow with a GPU backend"):
        make((32, 32), device="gpu")
