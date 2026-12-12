"""Geometric imperfections along the shell normal (amplitude in units of the local thickness)."""

from __future__ import annotations

import numpy as np

from .model import element_geometry


def node_normals(x, quads):
    _, _, n, _, _, _, A = element_geometry(x, quads)
    nn = np.zeros_like(x)
    for k in range(4):
        np.add.at(nn, quads[:, k], n * A[:, None])
    return nn / np.linalg.norm(nn, axis=1, keepdims=True)


def add_imperfection(x, quads, thickness, amplitude, kind="random", seed=0, modes=None):
    """Return displaced node positions.

    ``kind='random'``: independent normal offsets of standard deviation ``amplitude * t`` per node (clipped at 3
    sigma). ``kind='modal'``: ``modes`` is a list of ``(amplitude_fraction, k_axial, m_circ, z0, length, phase)``
    for a cylinder about z with offsets ``a t cos(m phi + phase) sin(k pi (z - z0) / length)``;
    ``k_axial = 0`` gives a purely circumferential pattern, ``m_circ = 0`` an axisymmetric one.
    """
    thickness = np.broadcast_to(np.asarray(thickness, float), (len(quads),))
    t_node = np.bincount(quads.ravel(), weights=np.repeat(thickness, 4), minlength=len(x)) / np.maximum(np.bincount(quads.ravel(), minlength=len(x)), 1)
    n = node_normals(x, quads)
    if kind == "random":
        rng = np.random.default_rng(seed)
        d = np.clip(rng.standard_normal(len(x)), -3, 3) * amplitude * t_node
    elif kind == "modal":
        phi = np.arctan2(x[:, 1], x[:, 0])
        d = np.zeros(len(x))
        for a, k, m, z0, length, ph in modes:
            axial = np.sin(k * np.pi * (x[:, 2] - z0) / length) if k > 0 else 1.0
            d += a * t_node * np.cos(m * phi + ph) * axial
    else:
        raise ValueError(kind)
    return x + d[:, None] * n
