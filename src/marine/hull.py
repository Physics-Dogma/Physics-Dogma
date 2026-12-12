"""Wigley hull forms (Journee 1992, Delft report 0909): geometry for the lattice (boxes), the exact surface for the pressure
integration, hydrostatics, and a panel mesh for Capytaine.

Hull form (Journee 1992, Sect. 2), origin amidships in the water plane, xi forward, zeta downward, all non-dimensional:
    eta = (1 - zeta^2)(1 - xi^2)(1 + a2 xi^2 + a4 xi^4) + alpha zeta^2 (1 - zeta^8)(1 - xi^2)^4
with x = xi L/2, y = eta B/2, z = -zeta d (z up here); a2 = 0.2, a4 = 0; alpha = 1 (Wigley I, II: Cm = 0.909) or 0 (III, IV:
Cm = 0.667). Above the water line the hull is continued wall-sided (the half breadth of the water line) up to a deck.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WIGLEY = {  # Journee 1992, Sect. 2 (L = 3 m models)
    "I": dict(L=3.0, B=0.3, d=0.1875, alpha=1.0, V=0.0946, KG=0.170, kyy=0.75),
    "II": dict(L=3.0, B=0.6, d=0.1875, alpha=1.0, V=0.1892, KG=0.1875, kyy=0.75),
    "III": dict(L=3.0, B=0.3, d=0.1875, alpha=0.0, V=0.0780, KG=0.170, kyy=0.75),
    "IV": dict(L=3.0, B=0.6, d=0.1875, alpha=0.0, V=0.1560, KG=0.1875, kyy=0.75),
}


@dataclass
class Wigley:
    L: float
    B: float
    d: float
    alpha: float
    KG: float
    kyy: float
    freeboard: float
    a2: float = 0.2
    a4: float = 0.0

    @classmethod
    def model(cls, name: str = "III", L: float = 1.0, freeboard_ratio: float = 1.0) -> "Wigley":
        """Journee's model ``name`` scaled geometrically to length ``L`` (Froude similarity)."""
        p = WIGLEY[name]
        s = L / p["L"]
        return cls(L=L, B=p["B"] * s, d=p["d"] * s, alpha=p["alpha"], KG=p["KG"] * s, kyy=p["kyy"] * s,
                   freeboard=freeboard_ratio * p["d"] * s)

    def eta(self, xi, zeta):
        xi = np.asarray(xi, float)
        zeta = np.clip(np.asarray(zeta, float), 0.0, 1.0)
        return ((1 - zeta ** 2) * (1 - xi ** 2) * (1 + self.a2 * xi ** 2 + self.a4 * xi ** 4)
                + self.alpha * zeta ** 2 * (1 - zeta ** 8) * (1 - xi ** 2) ** 4)

    def half_breadth(self, x, z_wl):
        """Half breadth [m] at x (from amidships) and height z_wl above the still-water line (wall-sided above it)."""
        xi = 2.0 * np.asarray(x, float) / self.L
        zeta = np.where(np.asarray(z_wl) >= 0.0, 0.0, -np.asarray(z_wl, float) / self.d)
        return np.where(np.abs(xi) <= 1.0, 0.5 * self.B * self.eta(np.clip(xi, -1, 1), zeta), 0.0)

    # ------------------------------------------------------------------ hydrostatics (numerical quadrature)
    def hydrostatics(self, n=400):
        x = np.linspace(-self.L / 2, self.L / 2, n + 1)
        z = np.linspace(-self.d, 0.0, n + 1)
        X, Z = np.meshgrid(0.5 * (x[1:] + x[:-1]), 0.5 * (z[1:] + z[:-1]), indexing="ij")
        dA = (x[1] - x[0]) * (z[1] - z[0])
        b = 2.0 * self.half_breadth(X, Z)
        V = float((b * dA).sum())
        zB = float((b * Z * dA).sum() / V)           # below the water line (negative)
        xw = 0.5 * (x[1:] + x[:-1])
        bw = 2.0 * self.half_breadth(xw, 0.0)
        dx = x[1] - x[0]
        Awp = float(bw.sum() * dx)
        IL = float((bw * xw ** 2).sum() * dx)         # longitudinal second moment of the water plane
        IT = float((bw ** 3).sum() * dx / 12.0)
        return {"V": V, "zB_from_wl": zB, "KB": self.d + zB, "Awp": Awp, "BM_L": IL / V, "BM_T": IT / V,
                "GM_L": self.d + zB + IL / V - self.KG, "GM_T": self.d + zB + IT / V - self.KG}

    # ------------------------------------------------------------------ the lattice: boxes in the body frame (origin at the CoG)
    def boxes(self, h: float) -> list[BoxPart]:
        """Slabs of length h along x; below the water line layers of height h (half breadth at the layer centre), above it
        one wall-sided box up to the deck. Body frame: x forward, z up, origin at the CoG (KG above the keel, amidships)."""
        from .rigid import BoxPart

        parts = []
        nx = int(np.ceil(self.L / h))
        hx = self.L / nx
        nz = int(np.ceil(self.d / h))
        hz = self.d / nz
        z_wl = self.d - self.KG  # water line above the CoG
        for i in range(nx):
            xc = -self.L / 2 + (i + 0.5) * hx
            for j in range(nz):
                zc_wl = -self.d + (j + 0.5) * hz
                hb = float(self.half_breadth(xc, zc_wl))
                if hb < 0.25 * h:
                    continue
                parts.append(BoxPart(center=np.array([xc, 0.0, z_wl + zc_wl]), half=np.array([0.505 * hx, hb, 0.505 * hz])))
            hb = float(self.half_breadth(xc, 0.0))
            if hb >= 0.25 * h:
                parts.append(BoxPart(center=np.array([xc, 0.0, z_wl + 0.5 * self.freeboard]),
                                     half=np.array([0.505 * hx, hb, 0.5 * self.freeboard + 0.005 * hz])))
        return parts

    # ------------------------------------------------------------------ the exact surface (pressure integration)
    def surface(self, nx: int = 200, nz: int = 24, nzf: int = 8, with_deck: bool = True):
        """Quadrature points (quad centroids), outward unit normals and areas of the hull surface in the body frame:
        both sides below the water line (nz rows), the wall-sided part above it (nzf rows) and the deck."""
        z_wl = self.d - self.KG
        xs = np.linspace(-self.L / 2, self.L / 2, nx + 1)
        zs = np.concatenate([np.linspace(-self.d, 0.0, nz + 1)[:-1], np.linspace(0.0, self.freeboard, nzf + 1)])
        P, N, A = [], [], []
        for side in (1.0, -1.0):
            X, Z = np.meshgrid(xs, zs, indexing="ij")
            Y = side * self.half_breadth(X, Z)
            V = np.stack([X, Y, Z + z_wl], axis=-1)
            a, b, c, d = V[:-1, :-1], V[1:, :-1], V[1:, 1:], V[:-1, 1:]
            n = 0.5 * np.cross(c - a, d - b)   # area vector of the quad (a b c d counter-clockwise seen from +y)
            area = np.linalg.norm(n, axis=-1)
            nn = n / np.maximum(area, 1e-30)[..., None]
            nn *= np.sign(nn[..., 1:2] * side + 1e-30)  # outward: y component along the side
            cen = 0.25 * (a + b + c + d)
            keep = area > 1e-12
            P.append(cen[keep]); N.append(nn[keep]); A.append(area[keep])
        if with_deck:
            xd = 0.5 * (xs[1:] + xs[:-1])
            hb = self.half_breadth(xd, 0.0)
            ny = 4
            for i, x in enumerate(xd):
                if hb[i] <= 0:
                    continue
                yy = np.linspace(-hb[i], hb[i], ny + 1)
                yc = 0.5 * (yy[1:] + yy[:-1])
                P.append(np.stack([np.full(ny, x), yc, np.full(ny, z_wl + self.freeboard)], 1))
                N.append(np.tile([0.0, 0.0, 1.0], (ny, 1)))
                A.append(np.full(ny, (xs[1] - xs[0]) * (yy[1] - yy[0])))
        return np.concatenate(P), np.concatenate(N), np.concatenate(A)

    def capytaine_mesh(self, nx: int = 60, nz: int = 12):
        """Vertices and quad faces of the wetted surface (below the still-water line), origin in the water plane."""
        xs = np.linspace(-self.L / 2, self.L / 2, nx + 1)
        zs = np.linspace(-self.d, 0.0, nz + 1)
        verts, faces = [], []
        for side in (1.0, -1.0):
            X, Z = np.meshgrid(xs, zs, indexing="ij")
            Y = side * self.half_breadth(X, Z)
            base = len(verts)
            verts += list(np.stack([X, Y, Z], -1).reshape(-1, 3))
            idx = lambda i, j: base + i * (nz + 1) + j  # noqa: E731
            for i in range(nx):
                for j in range(nz):
                    q = [idx(i, j), idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1)]
                    faces.append(q if side < 0 else q[::-1])
        return np.array(verts), np.array(faces)
