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
    with pytest.raises(RuntimeError, match="no GPU support.*build LattiFlow with a GPU backend"):
        make((32, 32), device="gpu")


def test_a_run_starts_with_one_thread_per_core_unless_a_number_is_given():
    """In a new process each: two hardware threads of a core count once; a given number wins."""
    import os
    from lattiflow.solver import _real_cores
    code = ("import lattiflow; from lattiflow import _core; lattiflow.Solver((8, 8)).run(1); "
            "print(_core.num_threads())")
    env = {k: v for k, v in os.environ.items()
           if k not in ("LATTIFLOW_NUM_THREADS", "OMP_NUM_THREADS", "KOKKOS_NUM_THREADS")}
    run = lambda e: int(subprocess.run([sys.executable, "-c", code], capture_output=True,
                                       text=True, check=True, env=e).stdout.split()[-1])
    logical = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    cores = _real_cores()
    assert cores is not None and logical / 2 <= cores <= logical
    assert run(env) == cores
    assert run({**env, "LATTIFLOW_NUM_THREADS": "2"}) == 2
    assert run({**env, "KOKKOS_NUM_THREADS": "2"}) == 2
    if sys.platform != "win32":  # OpenMP
        assert run({**env, "OMP_NUM_THREADS": "2"}) == 2


def test_numpy_is_loaded_before_the_core():
    """The first of the two loads the C++ runtime for both. The one of the core's compiler can be
    older than the one that the packages of a conda environment need: scipy then fails."""
    code = ("import sys, lattiflow; m = list(sys.modules); "
            "print(m.index('numpy') < m.index('lattiflow._core'))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "True"
