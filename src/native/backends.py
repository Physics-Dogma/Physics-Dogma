"""Choice of the physics backend of the MPM and LBM engines: Warp (NVIDIA GPU), Taichi (Metal and other
GPUs) or the C++ engine (CPU).

``select_backend("auto")`` picks, in this order:

1. ``"warp"`` when ``warp-lang`` is installed and a CUDA device is present (``pip install -e .[gpu]``);
2. ``"taichi"`` when Taichi and the Taichi engine are installed and the machine is an Apple Silicon Mac
   (Metal), or a Taichi GPU arch (CUDA, Vulkan, Metal) initialises (probed once in a subprocess);
3. ``"cpu"``: the C++ / OpenMP engine (``python scripts/build/build_native.py``).

Overrides: the ``backend=`` argument of :class:`~src.mpm.MPMSimulation` /
:class:`~src.lbm.LBMSimulation`, else the environment variable ``SIM_BACKEND`` (``auto``, ``warp``,
``taichi``, ``cpu``); the examples take ``--backend``. An explicitly requested backend that is not
available raises an error that says why (no silent fallback).

The engine interface every backend implements is :mod:`src.native.engine_api`.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import platform
import subprocess
import sys
from functools import lru_cache

from .engine_api import BACKENDS, ENGINE_CLASSES

CHOICES = ("auto",) + BACKENDS
KINDS = ("mpm", "lbm")
LABELS = {"warp": "Warp (CUDA GPU)", "taichi": "Taichi (GPU)", "cpu": "C++ (CPU, OpenMP)"}


def _is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine() in ("arm64", "aarch64")


@lru_cache(maxsize=1)
def warp_available() -> bool:
    """``warp-lang`` importable and a CUDA device present (``$SIM_WARP_DEVICE``, default ``cuda:0``)."""
    if importlib.util.find_spec("warp") is None:
        return False
    from .warp_util import available

    return available()


@lru_cache(maxsize=1)
def taichi_gpu_available() -> bool:
    """Taichi importable and a GPU arch usable: Apple Silicon (Metal) without probing, else a subprocess
    that initialises ``ti.gpu`` and reports the arch it got (keeps this process's Taichi state clean)."""
    if importlib.util.find_spec("taichi") is None:
        return False
    if _is_apple_silicon():
        return True
    code = ("import taichi as ti\n"
            "ti.init(arch=ti.gpu, offline_cache=False, log_level=ti.ERROR)\n"
            "print('ARCH', ti.lang.impl.current_cfg().arch.name)\n")
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return False
    arch = ""
    for line in r.stdout.splitlines():
        if line.startswith("ARCH"):
            arch = line.split()[-1].lower()
    return arch in ("cuda", "vulkan", "metal", "gles", "opengl", "amdgpu", "dx11", "dx12")


@lru_cache(maxsize=1)
def cpu_available() -> bool:
    from . import AVAILABLE

    return bool(AVAILABLE)


def _engine_spec(backend: str, kind: str) -> tuple[str, str]:
    mod, cls = ENGINE_CLASSES[backend][KINDS.index(kind)]
    return "src." + mod, cls


def engine_installed(backend: str, kind: str) -> bool:
    """The engine module of ``backend`` for ``kind`` (``"mpm"`` / ``"lbm"``) exists (not imported)."""
    if backend == "cpu":
        return cpu_available()
    mod, _ = _engine_spec(backend, kind)
    try:
        return importlib.util.find_spec(mod) is not None
    except (ImportError, ValueError):
        return False


@lru_cache(maxsize=None)
def _module_available(backend: str, kind: str) -> bool:
    """Import the engine module and ask its ``available()`` (True when it has none)."""
    mod, cls = _engine_spec(backend, kind)
    try:
        m = importlib.import_module(mod)
    except Exception:
        return False
    if not hasattr(m, cls):
        return False
    fn = getattr(m, "available", None)
    try:
        return bool(fn()) if callable(fn) else True
    except Exception:
        return False


def backend_available(backend: str, kind: str | None = None, *, explicit: bool = False) -> bool:
    """Whether ``backend`` can run engine ``kind`` (both kinds when None). ``explicit``: the user asked
    for it by name (Taichi then also runs without a GPU arch, on its CPU backend)."""
    kinds = KINDS if kind is None else (kind,)
    if backend == "cpu":
        return cpu_available()
    if backend == "warp":
        if not warp_available():
            return False
    elif backend == "taichi":
        if importlib.util.find_spec("taichi") is None:
            return False
        if not explicit and not taichi_gpu_available():
            return False
    else:
        raise ValueError(f"unknown backend {backend!r}; choices: {CHOICES}")
    return all(engine_installed(backend, k) and _module_available(backend, k) for k in kinds)


def available_backends(kind: str | None = None) -> list[str]:
    """Backends usable for ``kind`` on this machine, in the auto-selection order (GPU probe included)."""
    return [b for b in BACKENDS if backend_available(b, kind)]


def _why_unavailable(backend: str, kind: str | None) -> str:
    if backend == "cpu":
        from . import IMPORT_ERROR

        return f"the C++ module is not built (python scripts/build/build_native.py): {IMPORT_ERROR}"
    if backend == "warp":
        if importlib.util.find_spec("warp") is None:
            return "warp-lang is not installed (pip install -e .[gpu] or pip install warp-lang)"
        if not warp_available():
            from .warp_util import device_name

            return f"no CUDA device {device_name()!r} for Warp"
    if backend == "taichi" and importlib.util.find_spec("taichi") is None:
        return "taichi is not installed (pip install taichi)"
    kinds = KINDS if kind is None else (kind,)
    missing = [k for k in kinds if not engine_installed(backend, k)]
    if missing:
        return f"the {backend} engine for {', '.join(missing)} is not installed ({_engine_spec(backend, missing[0])[0]})"
    return f"the {backend} engine reports that it cannot run here"


def requested_backend(backend: str | None = None) -> str:
    """The backend asked for: the argument, else ``$SIM_BACKEND``, else ``"auto"`` (lower case, checked)."""
    b = backend if backend not in (None, "") else os.environ.get("SIM_BACKEND", "auto")
    b = str(b).strip().lower() or "auto"
    if b not in CHOICES:
        raise ValueError(f"unknown backend {b!r}; choices: {', '.join(CHOICES)}")
    return b


def select_backend(prefer: str | None = "auto", kind: str | None = None) -> str:
    """Resolve ``prefer`` (``"auto"``, ``"warp"``, ``"taichi"``, ``"cpu"`` or None: ``$SIM_BACKEND`` /
    auto) to the backend to use for engine ``kind`` (``"mpm"``, ``"lbm"`` or None for both).

    ``"auto"`` returns the first available of warp, taichi, cpu; a named backend is returned when it
    is available and raises a RuntimeError explaining why not otherwise."""
    b = requested_backend(prefer)
    if b == "auto":
        for cand in BACKENDS:
            if backend_available(cand, kind):
                return cand
        raise RuntimeError("no MPM/LBM backend available: " + "; ".join(_why_unavailable(c, kind) for c in BACKENDS))
    if not backend_available(b, kind, explicit=True):
        raise RuntimeError(f"backend {b!r} is not available: {_why_unavailable(b, kind)}")
    return b


def engine_class(backend: str, kind: str):
    """The engine class of ``backend`` for ``kind`` (constructor as the C++ class, :mod:`.engine_api`)."""
    if backend == "cpu":
        from . import load_native

        nat = load_native()
        return nat.MPMSolver if kind == "mpm" else nat.LBMSolver
    mod, cls = _engine_spec(backend, kind)
    return getattr(importlib.import_module(mod), cls)


def make_engine(kind: str, backend: str | None, *args, **kwargs):
    """Construct the engine of ``kind`` with the constructor arguments of the C++ class; returns
    ``(engine, backend_name)``."""
    name = select_backend(backend, kind)
    eng = engine_class(name, kind)(*args, **kwargs)
    return eng, name


def describe(engine, backend: str) -> str:
    """Short label of the backend in use, e.g. ``"Warp · cuda:0 NVIDIA GeForce RTX 5070 Ti"``."""
    if backend == "cpu":
        try:
            from . import get_num_threads

            return f"C++ CPU · {get_num_threads()} threads"
        except Exception:
            return "C++ CPU"
    dev = getattr(engine, "device", "") or ""
    return f"{backend.capitalize()} · {dev}" if dev else backend.capitalize()


__all__ = ["CHOICES", "LABELS", "available_backends", "backend_available", "cpu_available", "describe",
           "engine_class", "engine_installed", "make_engine", "requested_backend", "select_backend",
           "taichi_gpu_available", "warp_available"]
