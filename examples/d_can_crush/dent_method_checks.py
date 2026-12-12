"""Independent patch reactions and exact contact pair set checks for the comparison."""

import json
import numpy as np
import warp as wp
from dent_method_bench import scene, DEST, add_bvh
from dent_mitc4 import evaluate


def patch_tests():
    d = "cuda:0"

    def arr(x, dtype):
        return wp.array(np.asarray(x), dtype=dtype, device=d)

    x = np.array([[0.0, 0.0, 0.0], [0.02, 0.0, 0.0], [0.02, 0.01, 0.0], [0.0, 0.01, 0.0]])
    th = 0.001
    E = 7e10
    nu = 0.33
    dt = 1.0e-4
    xi, wi = np.polynomial.legendre.leggauss(5)
    checks = {}
    for mode in ["membrane", "bending", "rigid"]:
        v = np.zeros_like(x)
        w = np.zeros_like(x)
        if mode == "membrane":
            v[:, 0] = 0.02 * x[:, 0]
        elif mode == "bending":
            v[:, 2] = -0.5 * x[:, 0] ** 2
            w[:, 1] = x[:, 0]
        else:
            w[:, 0] = 0.2
            v = np.cross(w, x)
        stress = wp.zeros(20, wp.vec3, device=d)
        qs = wp.zeros(4, wp.vec2, device=d)
        corner = wp.zeros((24, 4), wp.float32, device=d)
        wp.launch(
            evaluate,
            4,
            [
                arr(x, wp.vec3),
                arr(v, wp.vec3),
                arr(w, wp.vec3),
                arr(np.arange(4), wp.int32),
                arr([th], wp.float32),
                arr([0], wp.int32),
                arr([E], wp.float32),
                arr([nu], wp.float32),
                arr([3e8, 4e8], wp.float32),
                arr([0.1], wp.float32),
                2,
                arr(xi, wp.float32),
                arr(wi / 2, wp.float32),
                5 / 6,
                arr([dt], wp.float32),
                stress,
                wp.zeros(20, device=d),
                qs,
                arr(np.tile([1.0, 0.0, 0.0], (4, 1)), wp.vec3),
                corner,
            ],
            device=d,
        )
        f = corner.numpy().sum(1).reshape(4, 6)
        if mode == "membrane":
            actual = f[[1, 2], 0].sum()
            expected = 0.01 * th * E / (1 - nu**2) * dt * 0.02
        elif mode == "bending":
            actual = f[[1, 2], 4].sum()
            expected = 0.01 * th**3 / 12 * E / (1 - nu**2) * dt
            shear_scale = (5 / 6) * E / (2 * (1 + nu)) * th * dt * 0.02
            assert np.abs(qs.numpy()).max() / shear_scale < 5 * np.finfo(np.float32).eps
        else:
            actual = abs(f).max()
            expected = 0.0
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-6)
        checks[mode] = [float(actual), float(expected)]
    return checks


def check_pair_sets():
    w, _, _, _ = scene()
    e = w.eng
    base = e._rebuild
    add_bvh(e)

    def keys(rebuild):
        rebuild()
        count = int(e.pcnt.numpy()[0])
        assert count < e.cap
        return np.sort(e.pnode.numpy()[:count].astype(np.int64) * e.E * 2 + e.ptri.numpy()[:count])

    states = [
        w.x_init,
        w.x_init + np.load(DEST / "train_low/u.npy", mmap_mode="r")[135, :, :3],
        w.x_init + np.load(DEST / "full/trace.npz")["displacement"],
    ]
    out = []
    for x in states:
        e.x.assign(x.astype("f"))
        a, b = keys(base), keys(e._rebuild)
        np.testing.assert_array_equal(a, b)
        out.append(len(a))
    return out


if __name__ == "__main__":
    res = dict(mitc4_patch=patch_tests(), identical_pair_counts=check_pair_sets())
    print(res)
    (DEST / "checks.json").write_text(json.dumps(res, indent=2))
