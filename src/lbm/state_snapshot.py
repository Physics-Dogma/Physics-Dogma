"""Checkpoint and rollback of the state of a Warp object (the lattice engine, the passive scalar): every device array is copied on the object's stream and every
plain attribute (numbers, tuples, small host arrays) is saved, so that a step can be run again from the same state (sub-iterated fluid-structure coupling).

The arrays are copied in place on restore (same device pointers), so the captured CUDA graphs of the engine stay valid."""

from __future__ import annotations

import numpy as np
import warp as wp

_PLAIN = (int, float, bool, str, type(None))


def _is_arr(v) -> bool:
    return isinstance(v, wp.array)


def take(obj, stream, skip=()):
    """Snapshot of ``obj``: dict name -> (kind, value)."""
    snap = {}
    for k, v in vars(obj).items():
        if k in skip:
            continue
        if _is_arr(v):
            if v.device.is_cuda:
                c = wp.empty_like(v)
                wp.copy(c, v, stream=stream)
                snap[k] = ("a", c)
        elif isinstance(v, (list, tuple)) and v and all(_is_arr(x) for x in v):
            cs = []
            for x in v:
                c = wp.empty_like(x)
                wp.copy(c, x, stream=stream)
                cs.append(c)
            snap[k] = ("l", cs)
        elif isinstance(v, _PLAIN) or isinstance(v, (np.integer, np.floating, np.bool_)):
            snap[k] = ("p", v)
        elif isinstance(v, tuple) and all(isinstance(x, _PLAIN) for x in v):
            snap[k] = ("p", v)
        elif isinstance(v, np.ndarray):
            snap[k] = ("n", v.copy())
        elif isinstance(v, list) and all(isinstance(x, (int, float, bool)) for x in v):
            snap[k] = ("p", list(v))
    return snap


def put(obj, snap, stream):
    """Restore ``obj`` from ``snap`` (arrays copied in place on ``stream``)."""
    for k, (kind, val) in snap.items():
        if kind == "a":
            dst = getattr(obj, k)
            if dst.shape != val.shape:            # an array that grew since the checkpoint (the scalar's log): the checkpoint's copy replaces it
                setattr(obj, k, wp.clone(val))
            else:
                wp.copy(dst, val, stream=stream)
        elif kind == "l":
            for dst, src in zip(getattr(obj, k), val):
                wp.copy(dst, src, stream=stream)
        elif kind == "n":
            setattr(obj, k, val.copy())
        else:
            setattr(obj, k, list(val) if isinstance(val, list) else val)
