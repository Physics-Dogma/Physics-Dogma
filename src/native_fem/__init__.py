"""Native (C++) per-step physics of the FEM objects of :mod:`src.grasp` (optional).

The compiled module ``_fem_native`` (sources in ``cpp/fem``, built by ``scripts/build/build_fem_native.py``)
ports the per-step work of :class:`~src.grasp.fem_dynamic.DynamicFEMObject` formula by formula:

* the contact point kernel and the evaluation / selection / commit of
  :class:`~src.nonlinear.face_contact.FaceContact` (:class:`.contact.NativeFaceContact`);
* the T10 neo-Hookean element force and tangent and the global assembly of
  :class:`~src.nonlinear.solid.HyperelasticSolid` (:mod:`.solid`);
* the whole backward-Euler control step of the reduced models (CMS-POD linear, POD + ECSW nonlinear)
  and of the full models (factorised operator with the low-rank contact correction; GMRES for the
  nonlinear model) (:mod:`.accelerate`).

The Python implementation stays the reference and the fallback: without the compiled module, or with
the environment variable ``FEM_NATIVE=0``, nothing changes.
"""

from __future__ import annotations

import os

try:  # pragma: no cover - depends on the build
    from . import _fem_native as native
except ImportError:  # pragma: no cover
    native = None

AVAILABLE = native is not None


def enabled() -> bool:
    """True if the compiled module is available and not switched off (``FEM_NATIVE=0``)."""
    return AVAILABLE and os.environ.get("FEM_NATIVE", "1").strip().lower() not in ("0", "false", "no", "off")
