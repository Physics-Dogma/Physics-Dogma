"""Body-nonlinear hydrostatic and Froude-Krylov force on the instantaneous wetted hull (the reduced model's restoring and
incident-wave force when the motions are not small; parametric roll).

The pressure of the undisturbed (incident) wave field, integrated over the exact hull surface below the incident wave
surface at the body's instantaneous pose, replaces the linear restoring and the linear Froude-Krylov force of the Cummins
model; radiation and diffraction stay linear (from the panel code). This is the "body-nonlinear" or "blended" class of
seakeeping models used for large-amplitude motions and parametric roll, e.g. the LAMP-1/2 level of Lin & Yue (1990, 18th
Symp. Naval Hydrodyn.), the hybrid method of Matusiak (2011, LAIDYN, Ship Technol. Res. 58, 104), Pereira's and Spanos &
Papanikolaou's parametric-roll studies (Spanos & Papanikolaou 2009, J. Mar. Sci. Technol. 14, 1), and the ITTC
recommended procedure 7.5-02-07-04.5 (numerical estimation of parametric roll), which asks for the nonlinear restoring
and Froude-Krylov forces over the instantaneous wetted surface.

Incident pressure, linear (Airy) wave of amplitude a, wavenumber k, depth h, with Wheeler (1970) stretching above and below the
instantaneous surface eta (z' = h (z - eta) / (h + eta), so the dynamic pressure is defined up to the crest and p = 0 at
the surface):
    p(x, z, t) = rho g [eta(x, t) cosh(k (z' + h)) / cosh(k h)] - rho g z   for z <= eta, 0 above.
Several regular components superpose linearly in eta and in the dynamic part.

The hull surface is the quadrature of :meth:`src.marine.hull.Wigley.surface` (both sides, the wall-sided topsides and the
deck), so deck-edge immersion at large heel is included.
"""

from __future__ import annotations

import math

import numpy as np

RHO, G = 1000.0, 9.81


class NonlinearFK:
    def __init__(self, pts_b: np.ndarray, nrm_b: np.ndarray, area: np.ndarray, depth: float, rho: float = RHO, g: float = G):
        self.pts_b = np.asarray(pts_b, float)
        self.nrm_b = np.asarray(nrm_b, float)
        self.area = np.asarray(area, float)
        self.h = float(depth)
        self.rho, self.g = rho, g

    def wave(self, xw, yw, t, waves):
        """Elevation and the depth-decay terms per component at the points (waves: (a, omega, k, chi, phase))."""
        eta = np.zeros_like(xw)
        comps = []
        for a, om, k, chi, ph in waves:
            th = k * (xw * math.cos(chi) + yw * math.sin(chi)) - om * t + ph
            e = a * np.cos(th)
            eta += e
            comps.append((e, k))
        return eta, comps

    def pressure(self, P, t, waves):
        """Incident-wave pressure [Pa] at world points P (z measured from the still-water level)."""
        x, y, z = P[:, 0], P[:, 1], P[:, 2]
        eta, comps = self.wave(x, y, t, waves)
        h = self.h
        zs = h * (z - eta) / (h + eta)          # Wheeler stretching
        pd = np.zeros_like(z)
        for e, k in comps:
            kh = k * h
            if kh > 20.0:
                pd += e * np.exp(k * zs)
            else:
                pd += e * np.cosh(k * (zs + h)) / math.cosh(kh)
        p = self.rho * self.g * (pd - z)
        return np.where(z <= eta, np.maximum(p, 0.0), 0.0), eta

    def force(self, x_cg, R, t, waves):
        """Force and moment about the CoG, world frame [N, N m], from the incident pressure over the surface below the incident
        wave (x_cg: world CoG with z from the still-water level; R: body to world)."""
        r = self.pts_b @ R.T
        P = x_cg + r
        n = self.nrm_b @ R.T
        p, _ = self.pressure(P, t, waves)
        dF = -(p * self.area)[:, None] * n
        return dF.sum(0), np.cross(r, dF).sum(0)

    def gm_t(self, x_cg, R, t, waves, mg: float, dphi: float = math.radians(0.5)):
        """Transverse metacentric height in the wave at this pose: -(dM_roll / dphi) / (m g), the roll moment about the body x
        axis for a small heel about that axis (central difference), the sinkage and trim held (the quasi-static GM of the
        IMO second-generation parametric-roll criteria uses the hull balanced on the wave; here the pose is the given one)."""
        ex = R[:, 0]
        out = []
        for s in (1.0, -1.0):
            k = ex * s * dphi
            th = np.linalg.norm(k)
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]]) / th
            Rr = (np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K) @ R
            F, M = self.force(x_cg, Rr, t, waves)
            out.append(M @ ex)
        # GZ moment includes the weight's moment about the CoG: zero (weight acts at the CoG)
        return -(out[0] - out[1]) / (2 * dphi) / mg
