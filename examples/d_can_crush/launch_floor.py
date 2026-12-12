"""(README 2026-11-12) python examples/d_can_crush/launch_floor.py

Launch floor of a step of 4 (5) dependent kernels in a CUDA graph on this GPU, and the streaming time of the element state."""
import sys
import time

import numpy as np
import warp as wp

wp.config.quiet = True
wp.init()
d = wp.get_device("cuda:0")
E, N = 33488, 33696
if len(sys.argv) > 1:
    E = N = int(sys.argv[1])


@wp.kernel
def empty(a: wp.array(dtype=float)):
    i = wp.tid()
    if i < 0:
        a[0] = 1.0


@wp.kernel
def touch(a: wp.array(dtype=float)):
    i = wp.tid()
    a[i] = a[i] + 1.0


@wp.kernel
def stream(src: wp.array(dtype=wp.vec4), dst: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    dst[i] = src[i] * 1.0001


a = wp.zeros(max(E, N), dtype=float, device=d)


def bench(kfun, dims, reps=10, blocks=200):
    with wp.ScopedCapture(device=d) as cap:
        for _ in range(reps):
            for dim in dims:
                wp.launch(kfun, dim=dim, inputs=[a], device=d)
    g = cap.graph
    for _ in range(20):
        wp.capture_launch(g)
    wp.synchronize_device(d)
    t = time.perf_counter()
    for _ in range(blocks):
        wp.capture_launch(g)
    wp.synchronize_device(d)
    return (time.perf_counter() - t) / (blocks * reps) * 1e6


print(f"E = {E}")
for nk in (1, 2, 4, 5):
    dims = [E, N, 1, 1, E][:nk] if nk == 5 else ([E, N, 1, 1][:nk])
    print(f"graph, {nk} empty kernels per step (dims {dims}): {bench(empty, dims):.2f} us/step")
print(f"graph, 4 kernels touching one float per thread: {bench(touch, [1, 1, E, N]):.2f} us/step")
# streaming bandwidth of the element + node state (about 30 MB read+written per step, measured estimate)
for mb in (8, 16, 32, 64, 256):
    n = mb * 2**20 // 32
    src = wp.zeros(n, dtype=wp.vec4, device=d)
    dst = wp.zeros(n, dtype=wp.vec4, device=d)
    with wp.ScopedCapture(device=d) as cap:
        for _ in range(10):
            wp.launch(stream, dim=n, inputs=[src, dst], device=d)
    for _ in range(5):
        wp.capture_launch(cap.graph)
    wp.synchronize_device(d)
    t = time.perf_counter()
    for _ in range(50):
        wp.capture_launch(cap.graph)
    wp.synchronize_device(d)
    us = (time.perf_counter() - t) / 500 * 1e6
    print(f"stream {mb} MB read + {mb} MB written: {us:.2f} us, {2 * mb * 2**20 / us / 1e3:.0f} GB/s")
