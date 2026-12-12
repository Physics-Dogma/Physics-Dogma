"""Launch the two ordered contact sweeps as one cooperative CUDA kernel."""

import ctypes
import os
from pathlib import Path
from importlib.util import find_spec
import numpy as np
import warp as wp
from dent_cell_refinement import apply_rigid_contact


include = (
    Path(next(iter(find_spec("nvidia.cu13").submodule_search_locations))) / "include"
)
wp.set_module_options(
    {
        "enable_backward": False,
        "extra_build_options": wp.ModuleBuildOptions(
            extra_cuda_include_dirs=[
                include,
                os.environ.get("CCCL_INCLUDE_DIR", str(include / "cccl")),
            ],
            extra_cuda_preamble="#include <cooperative_groups.h>",
        ),
    }
)


@wp.func_native("cooperative_groups::this_grid().sync();")
def sync_grid(): ...


@wp.func
def correct_point(
    i: int,
    mask: int,
    reach: float,
    failures: wp.array(dtype=int),
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    mass: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    thick: wp.array(dtype=float),
    dtv: wp.array(dtype=float),
    pp: wp.array(dtype=wp.vec3),
    pn: wp.array(dtype=wp.vec3),
    pv: wp.array(dtype=wp.vec3),
    pmu: wp.array(dtype=float),
    pf: wp.array(dtype=wp.vec3),
    planes: int,
    bp: wp.array(dtype=wp.vec3),
    bR: wp.array(dtype=wp.mat33),
    bh: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=float),
    bv: wp.array(dtype=wp.vec3),
    bmu: wp.array(dtype=float),
    bf: wp.array(dtype=wp.vec3),
    bm: wp.array(dtype=wp.vec3),
    bodies: int,
):
    changed = apply_rigid_contact(
        i,
        support,
        weights,
        mass,
        x,
        v,
        thick,
        dtv,
        pp,
        pn,
        pv,
        pmu,
        pf,
        planes,
        bp,
        bR,
        bh,
        br,
        bv,
        bmu,
        bf,
        bm,
        bodies,
        v,
        False,
        mask,
        reach,
    )
    if changed and reach > 0.0:
        for j in range(4):
            if weights[i, j] > 0.0 and wp.length(v[support[i, j]]) * dtv[0] >= reach:
                wp.atomic_max(failures, 0, 1)


@wp.kernel(enable_backward=False)
def contact_sweeps(
    order: wp.array(dtype=int),
    offsets: wp.array(dtype=int),
    groups: int,
    sweeps: int,
    stride: int,
    reach: float,
    failures: wp.array(dtype=int),
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    mass: wp.array(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    thick: wp.array(dtype=float),
    dtv: wp.array(dtype=float),
    pp: wp.array(dtype=wp.vec3),
    pn: wp.array(dtype=wp.vec3),
    pv: wp.array(dtype=wp.vec3),
    pmu: wp.array(dtype=float),
    pf: wp.array(dtype=wp.vec3),
    planes: int,
    bp: wp.array(dtype=wp.vec3),
    bR: wp.array(dtype=wp.mat33),
    bh: wp.array(dtype=wp.vec3),
    br: wp.array(dtype=float),
    bv: wp.array(dtype=wp.vec3),
    bmu: wp.array(dtype=float),
    bf: wp.array(dtype=wp.vec3),
    bm: wp.array(dtype=wp.vec3),
    bodies: int,
    masked: bool,
    masks: wp.array(dtype=int),
    hybrid: bool,
    state: wp.array(dtype=int),
    active_ids: wp.array(dtype=int),
    routes: wp.array(dtype=int),
    fused_inline: bool,
):
    tid = wp.tid()
    if hybrid:
        grouped = state[1]
        if tid == 0:
            if routes[0] + routes[1] > 0 and routes[3] != grouped:
                routes[2] += 1
            routes[3] = grouped
            routes[grouped] += 1
        if grouped == 0:
            if fused_inline:
                return
            for k in range(tid, state[0], stride):
                i = active_ids[k]
                mask = masks[i]
                for sweep in range(sweeps):
                    correct_point(
                        i,
                        mask,
                        reach,
                        failures,
                        support,
                        weights,
                        mass,
                        x,
                        v,
                        thick,
                        dtv,
                        pp,
                        pn,
                        pv,
                        pmu,
                        pf,
                        planes,
                        bp,
                        bR,
                        bh,
                        br,
                        bv,
                        bmu,
                        bf,
                        bm,
                        bodies,
                    )
            return
    for sweep in range(sweeps):
        for group in range(groups):
            for k in range(offsets[group] + tid, offsets[group + 1], stride):
                i = order[k]
                mask = int(-1)
                if masked:
                    mask = masks[i]
                correct_point(
                    i,
                    mask,
                    reach,
                    failures,
                    support,
                    weights,
                    mass,
                    x,
                    v,
                    thick,
                    dtv,
                    pp,
                    pn,
                    pv,
                    pmu,
                    pf,
                    planes,
                    bp,
                    bR,
                    bh,
                    br,
                    bv,
                    bmu,
                    bf,
                    bm,
                    bodies,
                )
            if group + 1 < groups or sweep + 1 < sweeps:
                sync_grid()


class ContactLaunch:
    def __init__(
        self,
        shell,
        inputs,
        order=None,
        sizes=None,
        reach=0.0,
        failures=None,
        masks=None,
        route=None,
        fused_inline=False,
    ):
        self.device = wp.get_device(shell.e.dev)
        sizes = shell.sizes if sizes is None else sizes
        self.order = shell.order if order is None else order
        self.failures = (
            wp.zeros(1, dtype=int, device=self.device) if failures is None else failures
        )
        self.masks = self.failures if masks is None else masks
        self.offsets = shell.array(np.cumsum([0, *sizes]), int)
        self.blocks = (
            self.device.sm_count if order is None else min(16, self.device.sm_count)
        )
        self.block_dim = 128
        stride = self.blocks * self.block_dim
        self.cmd = wp.launch(
            contact_sweeps,
            stride,
            [
                self.order,
                self.offsets,
                len(sizes),
                shell.sweeps,
                stride,
                reach,
                self.failures,
                *inputs,
                masks is not None,
                self.masks,
                route is not None,
                *(route if route is not None else (self.failures,) * 3),
                fused_inline,
            ],
            block_dim=self.block_dim,
            device=self.device,
            record_cmd=True,
        )
        self.driver = ctypes.CDLL("libcuda.so.1")
        self.launch = self.driver.cuLaunchCooperativeKernel
        self.launch.argtypes = [
            ctypes.c_void_p,
            *([ctypes.c_uint] * 7),
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.stream = wp.get_stream(self.device)

    def run(self):
        err = self.launch(
            self.cmd.hooks.forward,
            self.blocks,
            1,
            1,
            self.block_dim,
            1,
            1,
            0,
            self.stream.cuda_stream,
            self.cmd.params_addr,
        )
        if err:
            raise RuntimeError(f"cuLaunchCooperativeKernel returned {err}")
