"""Backward-Euler elastic normal penalty and history-dependent Coulomb tangential springs."""
import importlib.util
from functools import cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

@cache
def native_adapter():
    """Load the independent nanobind domain with its own copy of the Python wrapper."""
    from src.cloth import mj_native
    libraries = list((ROOT/"build/cloth_penalty_contact/lib").glob("_cloth_penalty_native*.so"))
    if len(libraries) != 1:
        raise RuntimeError(f"Build the penalty adapter with python {HERE/'build.py'}")
    spec = importlib.util.spec_from_file_location("_cloth_penalty_native",libraries[0])
    extension = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(extension)
    spec = importlib.util.spec_from_file_location("src.cloth._penalty_wrapper",mj_native.__file__)
    wrapper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wrapper)
    wrapper._cm = extension

    class PenaltyCloth(wrapper.ClothMJ):
        def checkpoint_state(self):
            records = self.e.archive_springs().reshape(-1, 20)
            return {
                "feature_ids": records[:, :4].astype(np.int32),
                "surface_frames": records[:, 4:13].reshape(-1, 3, 3).copy(),
                "normals": records[:, 13:16].copy(),
                "extensions": records[:, 16:19].copy(),
                "loads": records[:, 19].copy(),
            }

        def restore_checkpoint_state(self, state):
            ids = np.asarray(state["feature_ids"])
            if ids.ndim != 2 or ids.shape[1] != 4 or ids.dtype.kind not in "iu":
                raise ValueError("feature_ids must be an integral (n, 4) array")
            n = ids.shape[0]
            arrays = [np.asarray(state[k], dtype=np.float64)
                      for k in ("surface_frames", "normals", "extensions", "loads")]
            if [v.shape for v in arrays] != [(n, 3, 3), (n, 3), (n, 3), (n,)]:
                raise ValueError("invalid spring history array shapes")
            frames, normals, extensions, loads = arrays
            records = np.column_stack((ids, frames.reshape(n, 9), normals, extensions, loads))
            self.e.restore_springs(np.ascontiguousarray(records, dtype=np.float64))

    wrapper.ClothMJ = PenaltyCloth
    return wrapper

def install(sc):
    """Keep the paper scene and its live collision geoms, replacing only the contact law."""
    old = sc.cloth
    adapter = native_adapter()
    air = (sc.params.air.rho,sc.params.air.Cd) if sc.params.drag else None
    # The native constructor only uses the sum of the arm diagonal to normalize
    # the Newton residual. Recover the original normalization also at checkpoints.
    dofs = len(sc.robot.z)
    inertia_sum = old.meaninertia*(3*old.n+dofs) - 3*np.sum(old.m)
    arm_diagonal = np.full(dofs,inertia_sum/dofs)
    cloth = adapter.ClothMJ(old.mdl,sc.mj_geoms_list,old.opt,old.flex_spec,True,air,None,arm_diagonal)
    cloth.x,cloth.v,cloth.t = old.x,old.v,old.t
    cloth.qacc_warm = old.qacc_warm
    cloth.threads = sc.s.threads
    sc.cloth=cloth
    return cloth
