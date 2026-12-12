"""Loader of the compiled native engines (``_native``, built from ``cpp/`` with nanobind).

``AVAILABLE`` tells whether the extension module could be imported; ``IMPORT_ERROR`` holds the
reason when it could not. Build it with ``python scripts/build/build_native.py``.
"""

from __future__ import annotations

import os


def physical_cores() -> int:
    """Number of physical CPU cores (Linux sysfs; falls back to the logical CPU count)."""
    try:
        cores = set()
        base = "/sys/devices/system/cpu"
        for name in os.listdir(base):
            if name.startswith("cpu") and name[3:].isdigit():
                with open(f"{base}/{name}/topology/thread_siblings_list") as f:
                    cores.add(f.read().strip())
        if cores:
            return len(cores)
    except OSError:
        pass
    return os.cpu_count() or 1


try:
    from . import _native  # type: ignore[attr-defined]

    AVAILABLE = True
    IMPORT_ERROR: Exception | None = None
    # One thread per physical core unless OMP_NUM_THREADS says otherwise: the hyper-threads add
    # little to these memory-bound kernels and make the OpenMP barriers slow when the machine is
    # shared with other jobs.
    if "OMP_NUM_THREADS" not in os.environ:
        _native.set_num_threads(physical_cores())
except ImportError as exc:  # not built yet
    _native = None
    AVAILABLE = False
    IMPORT_ERROR = exc


def load_native():
    """Return the compiled module or raise an ImportError that explains how to build it."""
    if _native is None:
        raise ImportError(
            "the native MPM/LBM module is not built; run `python scripts/build/build_native.py` "
            f"(needs cmake, a C++20 compiler and `pip install nanobind`): {IMPORT_ERROR}"
        )
    return _native


def set_num_threads(n: int) -> None:
    """Set the number of OpenMP threads used by the native engines."""
    load_native().set_num_threads(int(n))


def get_num_threads() -> int:
    """Number of OpenMP threads used by the native engines."""
    return int(load_native().get_num_threads())


__all__ = ["AVAILABLE", "IMPORT_ERROR", "get_num_threads", "load_native", "physical_cores", "set_num_threads"]
