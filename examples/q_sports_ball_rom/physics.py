"""Axisymmetric hollow-ball impact and compression in SI units."""

from functools import lru_cache
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy import linalg
from scipy.optimize import least_squares, brentq

ROOT = Path(__file__).resolve().parents[2]
# Outer radius, specified total mass, assumed wall thickness, gauge pressure,
# effective modulus, stiffness-proportional damping time, Poisson ratio.
SPEC = {
    "basketball": (.760/(2*np.pi), .600, .0030, 55e3, 40e6, 600e-6, .45),
    "soccer": (.690/(2*np.pi), .430, .0030, 80e3, 30e6, 350e-6, .45),
    "volleyball": (.660/(2*np.pi), .270, .0020, 30.5e3, 25e6, 590e-6, .45),
    "handball": (.590/(2*np.pi), .450, .0040, 30e3, 18e6, 690e-6, .45),
    "futsal": (.630/(2*np.pi), .420, .0032, 65e3, 28e6, 1630e-6, .45),
}
COUNTS = (4, 8, 12, 16, 24, 32)
SIGNALS = ("compression", "impulse", "trajectory", "free_fall")
G = 9.81
DT = 5e-5
STEPS = 400
TAIL = np.arange(0.004, 0.125, 0.004)
LOAD = 1.0


def wall_volume(r, t):
    return 4 * np.pi / 3 * t * (3 * r * r - 3 * r * t + t * t)


# Effective wall density includes the entire moving ball mass.
TRUTHS = {
    b: (E, m / wall_volume(r, t), tau) for b, (r, m, t, p, E, tau, nu) in SPEC.items()
}
# Independent nominal materials for inversion and the offline basis.
PRIOR = {
    "basketball": (60e6,1150.,200e-6), "soccer": (45e6,1100.,170e-6),
    "volleyball": (35e6,1000.,260e-6), "handball": (25e6,1150.,400e-6),
    "futsal": (38e6,1100.,1000e-6),
}


@lru_cache(None)
def shell(ball):
    r, _, t, p, _, _, nu = SPEC[ball]
    n = 40
    theta = np.linspace(0, np.pi, n + 1)
    xy = np.column_stack([np.sin(theta), -np.cos(theta)]) * (r - t / 2)
    edge = np.diff(xy, axis=0)
    length = np.linalg.norm(edge, axis=1)
    tangent = edge / length[:, None]
    normal = tangent[:, ::-1] * np.array([1.0, -1.0])
    mid = (xy[1:] + xy[:-1]) / 2
    area = 2 * np.pi * mid[:, 0] * length
    eye = np.eye(2 * (n + 1)).reshape(n + 1, 2, -1)
    # Axis radial displacement is fixed at both poles.
    eye = np.delete(eye, [0, 2 * n], axis=2)
    du = np.diff(eye, axis=0) / length[:, None, None]
    strain = np.einsum("ij,ijk->ik", tangent, du)
    hoop = (eye[1:, 0] + eye[:-1, 0]) / (2 * mid[:, 0, None])
    slope = np.einsum("ij,ijk->ik", normal, du)

    def gram(x, w, y):
        return x.T @ (w[:, None] * y)

    Km = (
        t
        / (1 - nu**2)
        * (
            gram(strain, area, strain)
            + gram(hoop, area, hoop)
            + nu * (gram(strain, area, hoop) + gram(hoop, area, strain))
        )
    )
    # Meridional bending from changes in neighboring ring rotations.
    span = (length[1:] + length[:-1]) / 2
    curve = np.diff(slope, axis=0) / span[:, None]
    Km += t**3 / (12 * (1 - nu**2)) * gram(curve, 2 * np.pi * xy[1:-1, 0] * span, curve)
    vol_grad = (
        area[:, None] * np.einsum("ij,ijk->ik", normal, (eye[:-1] + eye[1:]) / 2)
    ).sum(axis=0)
    Kp = (
        1.4
        * (101325 + p)
        / (4 * np.pi * (r - t) ** 3 / 3)
        * np.outer(vol_grad, vol_grad)
    )
    Kp += p * (r - t / 2) / 2 * gram(slope, area, slope)
    nodal = np.zeros(n + 1)
    nodal[:-1] += area / 2
    nodal[1:] += area / 2
    mass = np.delete(np.repeat(nodal / nodal.sum() * wall_volume(r, t), 2), [0, 2 * n])
    v = eye[:, 1, :].sum(axis=0)
    ids = np.argmax(eye[: n // 2 + 1, 1, :], axis=1)
    gaps = r * (1 - np.cos(theta[: len(ids)]))
    # A stiff frictionless foundation; identical in full and projected models.
    k = 2e9 * nodal[: len(ids)]
    return Km, Kp, mass, v, np.eye(len(v))[ids], gaps, k, eye[0, 1] - eye[-1, 1]


@lru_cache(None)
def matrices(ball, n):
    ke, kp, m, v, C, gap, k, _ = shell(ball)
    if not n:
        return ke, kp, np.diag(m), v, C, gap, k, m * v / (m @ v)
    B = basis(ball)[:, :n]
    M = B.T @ (m[:, None] * B)
    mv = B.T @ (m * v)
    return (
        B.T @ ke @ B,
        B.T @ kp @ B,
        M,
        linalg.solve(M, mv),
        C @ B,
        gap,
        k,
        mv / (m @ v),
    )


def drop(ball, params, height, n=0, snaps=None, tangent=False):
    E, rho, tau = params
    ke, kp, m, vdir, C, gap, k, com = matrices(ball, n)
    K = E * ke + kp
    M = rho * m
    D = tau * E * ke
    h = DT / 2
    b = h * h
    A = M + h * D + b * K
    q = np.zeros_like(vdir, dtype=np.result_type(E, rho, tau))
    v = -np.sqrt(2 * G * height) * vdir
    a = -G * vdir
    fg = M @ a
    cache = {}
    active = ()
    heights = []
    impulse = 0.0
    if tangent:
        dq, dv, da = (np.zeros((len(vdir), 3)) for _ in range(3))
        d_impulse = np.zeros(3)
        d_heights = []
    for step in range(STEPS):
        qp = q + DT * v + b * a
        vp = v + h * a
        rhs = fg - K @ qp - D @ vp
        for _ in range(25):
            if active not in cache:
                idx = np.array(active, dtype=int)
                c = C[idx]
                w = k[idx, None] * c
                cache[active] = (c, w, gap[idx], linalg.lu_factor(A + b * c.T @ w))
            c, w, gaps, lu = cache[active]
            a = linalg.lu_solve(lu, rhs - w.T @ (gaps + c @ qp))
            q = qp + b * a
            gapnow = gap + C @ q
            new = tuple(np.flatnonzero(gapnow.real < 0))
            if new == active:
                break
            active = new
        else:
            raise RuntimeError(
                f"contact failed {ball} {params} {step} {active} {np.max(abs(q))} {np.max(abs(gapnow))}"
            )
        v = vp + h * a
        idx = np.asarray(active, dtype=int)
        impulse -= DT * (k[idx] @ gapnow[idx])
        if tangent:
            dqp = dq + DT * dv + b * da
            dvp = dv + h * da
            drhs = -K @ dqp - D @ dvp - w.T @ (c @ dqp)
            drhs[:, 0] -= E * ke @ q + D @ v
            drhs[:, 1] += fg - M @ a
            drhs[:, 2] -= D @ v
            da = linalg.lu_solve(lu, drhs)
            dq = dqp + b * da
            dv = dvp + h * da
            d_impulse -= DT * (k[idx] @ (c @ dq))
            if step % 10 == 9:
                d_heights.append(com @ dq)
        if step % 10 == 9:
            heights.append(SPEC[ball][0] + com @ q)
        if snaps is not None:
            snaps.append(q.copy())
    z = SPEC[ball][0] + com @ q
    tail = z + (com @ v) * TAIL - G * TAIL**2 / 2
    if active or tail[-1].real < SPEC[ball][0]:
        raise ValueError("postimpact window outside free flight")
    if tangent:
        return (
            np.r_[heights, tail],
            impulse,
            np.vstack([d_heights, com @ dq + TAIL[:, None] * (com @ dv)]),
            d_impulse,
        )
    return np.r_[heights, tail], impulse


@lru_cache(None)
def basis(ball):
    *_, m, v, C, gap, k, load = shell(ball)
    snaps = []
    drop(ball, PRIOR[ball], 0.35, snaps=snaps)
    root = np.sqrt(m)
    rigid = root * v / np.sqrt(m @ v)
    y = root[:, None] * np.array(snaps).T
    y -= rigid[:, None] * (rigid @ y)
    u, _, _ = linalg.svd(y, full_matrices=False)
    return np.column_stack([rigid, u[:, : max(COUNTS) - 1]]) / root[:, None]


def signals(ball, params):
    E, rho, tau = params
    ke, kp, m, v, C, gap, k, load = shell(ball)
    # Balanced opposite 1 N pole loads; constrain only axial translation.
    static = E * ke + kp + 1e6 * np.outer(v, v) / (v @ v)
    compression = load @ linalg.solve(static, load * LOAD)
    z, j = drop(ball, params, 0.5)
    return dict(
        compression=np.atleast_1d(compression),
        impulse=np.atleast_1d(j),
        trajectory=z,
        free_fall=np.array([G]),
    )


@lru_cache(None)
def dataset(ball):
    clean = signals(ball, TRUTHS[ball])
    sigma = dict(
        compression=float(abs(clean["compression"][0])) * 0.005,
        impulse=float(abs(clean["impulse"][0])) * 0.005,
        trajectory=0.0001,
        free_fall=0.001,
    )
    rng = np.random.default_rng(8210 + list(SPEC).index(ball))
    return {k: v + rng.normal(0, sigma[k], v.shape) for k, v in clean.items()}, sigma


def observations(ball):
    return dataset(ball)[0]


@lru_cache(None)
def fit(ball, selected):
    obs, sigma = dataset(ball)
    init = np.array(PRIOR[ball])

    def residual(x):
        pred = signals(ball, init * np.exp(x))
        return np.concatenate([(pred[k] - obs[k]) / sigma[k] for k in selected])

    def jac(x):
        params = init * np.exp(x)
        _, _, zJ, iJ = drop(ball, params, 0.5, tangent=True)
        ke, kp, m, v, C, gap, k, load = shell(ball)
        u = linalg.solve(params[0] * ke + kp + 1e6 * np.outer(v, v) / (v @ v), load)
        rows = dict(
            trajectory=zJ,
            impulse=iJ[None, :],
            free_fall=np.zeros((1, 3)),
            compression=np.array([[-LOAD * params[0] * (u @ ke @ u), 0.0, 0.0]]),
        )
        return np.vstack([rows[k] / sigma[k] for k in selected])

    x0 = np.zeros(3)
    # Use observable-based starting values to avoid contact-pattern local minima.
    if "compression" in selected:
        ke, kp, m, v, C, gap, k, load = shell(ball)

        def static_error(x):
            stiffness = init[0] * np.exp(x) * ke + kp + 1e6 * np.outer(v, v) / (v @ v)
            return load @ linalg.solve(stiffness, load * LOAD) - obs["compression"][0]

        x0[0] = brentq(static_error, np.log(0.25), np.log(4))
    if {"impulse", "trajectory"}.issubset(selected):
        tail = obs["trajectory"][-len(TAIL) :] + G * TAIL**2 / 2
        vel = np.polyfit(TAIL, tail, 1)[0]
        mass = obs["impulse"][0] / (vel + np.sqrt(G) + G * STEPS * DT)
        r, _, t, *_ = SPEC[ball]
        x0[1] = np.clip(np.log(mass / wall_volume(r, t) / init[1]), -0.68, 0.68)
    if "trajectory" in selected:
        grid = np.linspace(np.log(0.26), np.log(3.9), 19)

        def score(t):
            try:
                return np.linalg.norm(residual(np.r_[x0[:2], t]))
            except ValueError:
                return np.inf

        x0[2] = min(grid, key=score)
    opt = least_squares(
        residual,
        x0,
        jac=jac,
        bounds=(np.log([0.25, 0.5, 0.25]), np.log([4, 2, 4])),
        max_nfev=60,
    )
    if not opt.success or np.linalg.matrix_rank(opt.jac) < 3:
        raise ValueError("fit not identifiable")
    return tuple(init * np.exp(opt.x))


@lru_cache(None)
def timed(ball, params, height, count):
    drop(ball, params, height, count)
    times = []
    for _ in range(5):
        start = perf_counter()
        z, _ = drop(ball, params, height, count)
        times.append(perf_counter() - start)
    return z, float(np.median(times)), times


def compare(ball, params, height, count):
    z, t, ft = timed(ball, params, height, 0)
    r, u, rt = timed(ball, params, height, count)
    return dict(
        modes=count,
        rmse_mm=float(1000 * np.sqrt(np.mean((r - z) ** 2))),
        rom_s=u,
        full_s=t,
        speedup=t / u,
        rom_times=rt,
        full_times=ft,
    )
