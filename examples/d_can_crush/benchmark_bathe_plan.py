"""Time two Bathe steps from the archived first-contact state, with identical tangents."""
import argparse
import json
from time import perf_counter
import numpy as np
from dent_bathe import ImplicitCan
from dent_contact_minute import TIMES, CONTACT, OUT


class TimedCan(ImplicitCan):
    def _factor_gpu(self, matrix, rhs):
        if self.fresh:
            self.close()
        previous = self._direct
        lu = super()._factor_gpu(matrix, rhs)
        self.plans += int(lu is not previous)
        self.factorizations += 1
        return lu


def compare(repeats):
    sim = TimedCan()
    with np.load(OUT / "touch.npz") as snap:
        y0, v0 = snap["y"].astype(float), snap["v"].astype(float)
        state = {k: snap[k].reshape(a.shape).copy() for k, a in sim.block.get_state().items()}
    h = sim.t[-1] / (450 * 64)
    reference = None
    modes = ["cpu", "gpu_fresh", "gpu_reuse"]
    for rep in range(repeats):
        for mode in modes[rep % 3:] + modes[:rep % 3]:
            sim.close()
            sim.gpu_linear = mode != "cpu"
            sim.fresh = mode == "gpu_fresh"
            sim.plans = sim.factorizations = 0
            sim.block.set_state(**state)
            y, v = y0.copy(), v0.copy()
            t = TIMES[CONTACT]
            a = sim.forces(y, y, v, t)[0] / sim.mass
            iterations, forces = [], []
            start = perf_counter()
            for _ in range(2):
                yh, vh, ah, _, i = sim.stage(t+h/2, h/4, y+h*v/4, v+h*a/4, y)
                y, v, a, force, j = sim.stage(t+h, h/3, (4*yh-y)/3, (4*vh-v)/3, yh)
                t += h
                iterations.extend([i, j])
                forces.append(float(force))
            elapsed = perf_counter()-start
            sim.close()
            values = [y, v, a, np.array(forces), *sim.block.get_state().values()]
            if reference is None:
                reference = values
            else:
                for actual, expected in zip(values, reference):
                    np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-8)
            print(json.dumps(dict(mode=mode,rep=rep+1,wall_s=elapsed,dt_s=h,
                                  plans=sim.plans, gpu_factorizations=sim.factorizations,
                                  iterations=iterations, forces_N=forces)),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    compare(parser.parse_args().repeats)
