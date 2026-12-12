"""Replace the fold's Newton factorization with a matrix-free contact-space solve."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from functools import cache
import numpy as np


@cache
def native_adapter(variant):
    from src.cloth import mj_native
    from .build import LIB,ROOT

    if variant not in ("diagonal","trace"):
        raise ValueError("variant must be diagonal or trace")
    lib_dir = LIB if variant=="diagonal" else ROOT/"build"/"cloth_contact_impulse_trace"/"lib"
    module = "_cloth_impulse_native" if variant=="diagonal" else "_cloth_impulse_trace_native"
    binaries = list(lib_dir.glob(module+"*.so"))
    if len(binaries) != 1:
        raise RuntimeError("Build the impulse solver first using its build.py")
    spec = spec_from_file_location(module, binaries[0])
    native = module_from_spec(spec)
    spec.loader.exec_module(native)

    # Keep the public engine's module globals intact for concurrent FEM comparisons.
    spec = spec_from_file_location("src.cloth._impulse_adapter", Path(mj_native.__file__))
    adapter = module_from_spec(spec)
    spec.loader.exec_module(adapter)
    adapter._cm = native
    return adapter


def install(sc, *, variant="diagonal", krylov_rtol=1e-5, max_krylov_iterations=300):
    if krylov_rtol <= 0 or max_krylov_iterations < 1:
        raise ValueError("Expected a positive Krylov tolerance and iteration limit")
    adapter = native_adapter(variant)
    old = sc.cloth
    opts = old.e.opt
    drag = (opts.rho_air, opts.Cd) if opts.drag else None
    n_arm = len(sc.robot.z)
    # The constructor uses this diagonal only for its mean-inertia stopping scale.
    # Recover the original scalar even when installing at a moved robot checkpoint.
    total = old.meaninertia * (3 * old.n + n_arm) - 3 * old.m.sum()
    engine = adapter.ClothMJ(old.mdl, sc.mj_geoms_list, old.opt, old.flex_spec, opts.self_collide,
                             drag, None, np.full(n_arm, total / n_arm))
    engine.threads = old.threads
    engine.e.krylov_rtol = krylov_rtol
    engine.e.max_krylov_iterations = max_krylov_iterations
    engine.x = old.x
    engine.v = old.v
    engine.t = old.t
    engine.qacc_warm = old.qacc_warm
    sc.cloth = engine
    return engine
