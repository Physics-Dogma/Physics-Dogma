"""Independent contacts own disjoint master nodes during the fused update."""

from copy import copy
import warp as wp
from dent_cell_refinement import gather_node, move, interpolate, interpolate_node
from dent_cooperative_contact import correct_point, sync_grid, contact_sweeps

wp.set_module_options(
    {
        "enable_backward": False,
        "extra_build_options": contact_sweeps.module.options["extra_build_options"],
    }
)


@wp.kernel
def check_gathered(
    masters: wp.array(dtype=int),
    v: wp.array(dtype=wp.vec3),
    dt: wp.array(dtype=float),
    reach: float,
    failed: wp.array(dtype=int),
):
    if wp.length(v[masters[wp.tid()]]) * dt[0] >= reach:
        wp.atomic_max(failed, 0, 1)


@wp.func
def update_master(
    t: int,
    inline: bool,
    masters: wp.array(dtype=int),
    state: wp.array(dtype=int),
    routes: wp.array(dtype=int),
    masks: wp.array(dtype=int),
    reach: float,
    failed: wp.array(dtype=int),
    sweeps: int,
    ptr: wp.array(dtype=int),
    idx: wp.array(dtype=int),
    wt: wp.array(dtype=float),
    cp: wp.array(dtype=int),
    ci: wp.array(dtype=int),
    cw: wp.array(dtype=float),
    fem: wp.array2d(dtype=float),
    fc: wp.array(dtype=wp.vec3),
    ext: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    inertia: wp.array(dtype=float),
    w: wp.array(dtype=wp.vec3),
    damp: float,
    load: wp.array(dtype=float),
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
    if t == 0 and not inline:
        if routes[3] != 0 and routes[0] + routes[1] > 0:
            routes[2] += 1
        routes[3] = 0
        routes[0] += 1
    node = masters[t]
    grouped = inline and state[1] != 0
    owner = state[2 + node] - 1
    if grouped or owner < 0 or (inline and owner == node):
        gather_node(
            node,
            ptr,
            idx,
            wt,
            cp,
            ci,
            cw,
            fem,
            fc,
            ext,
            torque,
            mass,
            inertia,
            v,
            w,
            dtv,
            damp,
            load,
        )
        if wp.length(v[node]) * dtv[0] >= reach:
            wp.atomic_max(failed, 0, 1)
        if not grouped:
            if owner == node:
                for sweep in range(sweeps):
                    correct_point(
                        owner,
                        masks[owner],
                        reach,
                        failed,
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
            x[node] += dtv[0] * v[node]
    elif node == support[owner, 0]:
        for j in range(4):
            if weights[owner, j] > 0.0:
                n = support[owner, j]
                gather_node(
                    n,
                    ptr,
                    idx,
                    wt,
                    cp,
                    ci,
                    cw,
                    fem,
                    fc,
                    ext,
                    torque,
                    mass,
                    inertia,
                    v,
                    w,
                    dtv,
                    damp,
                    load,
                )
                if wp.length(v[n]) * dtv[0] >= reach:
                    wp.atomic_max(failed, 0, 1)
        for sweep in range(sweeps):
            correct_point(
                owner,
                masks[owner],
                reach,
                failed,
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
        for j in range(4):
            if weights[owner, j] > 0.0:
                n = support[owner, j]
                x[n] += dtv[0] * v[n]


@wp.kernel(enable_backward=False)
def independent(
    inline: bool,
    masters: wp.array(dtype=int),
    state: wp.array(dtype=int),
    routes: wp.array(dtype=int),
    masks: wp.array(dtype=int),
    reach: float,
    failed: wp.array(dtype=int),
    sweeps: int,
    ptr: wp.array(dtype=int),
    idx: wp.array(dtype=int),
    wt: wp.array(dtype=float),
    cp: wp.array(dtype=int),
    ci: wp.array(dtype=int),
    cw: wp.array(dtype=float),
    fem: wp.array2d(dtype=float),
    fc: wp.array(dtype=wp.vec3),
    ext: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    inertia: wp.array(dtype=float),
    w: wp.array(dtype=wp.vec3),
    damp: float,
    load: wp.array(dtype=float),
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
    update_master(
        wp.tid(),
        inline,
        masters,
        state,
        routes,
        masks,
        reach,
        failed,
        sweeps,
        ptr,
        idx,
        wt,
        cp,
        ci,
        cw,
        fem,
        fc,
        ext,
        torque,
        inertia,
        w,
        damp,
        load,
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


@wp.kernel(enable_backward=False)
def full_update(
    slaves: wp.array(dtype=int),
    stride: int,
    inline: bool,
    masters: wp.array(dtype=int),
    state: wp.array(dtype=int),
    routes: wp.array(dtype=int),
    masks: wp.array(dtype=int),
    reach: float,
    failed: wp.array(dtype=int),
    sweeps: int,
    ptr: wp.array(dtype=int),
    idx: wp.array(dtype=int),
    wt: wp.array(dtype=float),
    cp: wp.array(dtype=int),
    ci: wp.array(dtype=int),
    cw: wp.array(dtype=float),
    fem: wp.array2d(dtype=float),
    fc: wp.array(dtype=wp.vec3),
    ext: wp.array(dtype=wp.vec3),
    torque: wp.array(dtype=wp.vec3),
    inertia: wp.array(dtype=float),
    w: wp.array(dtype=wp.vec3),
    damp: float,
    load: wp.array(dtype=float),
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
    t = wp.tid()
    for k in range(t, masters.shape[0], stride):
        update_master(
            k,
            inline,
            masters,
            state,
            routes,
            masks,
            reach,
            failed,
            sweeps,
            ptr,
            idx,
            wt,
            cp,
            ci,
            cw,
            fem,
            fc,
            ext,
            torque,
            inertia,
            w,
            damp,
            load,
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
    if state[1] == 0 and slaves.shape[0] > 0:
        sync_grid()
        for k in range(t, slaves.shape[0], stride):
            interpolate_node(slaves[k], support, weights, x, v, w)


@wp.kernel
def group_interpolate(
    slaves: wp.array(dtype=int),
    state: wp.array(dtype=int),
    support: wp.array2d(dtype=int),
    weights: wp.array2d(dtype=float),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    w: wp.array(dtype=wp.vec3),
):
    if state[1] != 0:
        interpolate_node(slaves[wp.tid()], support, weights, x, v, w)


@wp.kernel
def group_move(
    masters: wp.array(dtype=int),
    state: wp.array(dtype=int),
    x: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    dt: wp.array(dtype=float),
):
    if state[1] != 0:
        n = masters[wp.tid()]
        x[n] += dt[0] * v[n]


def update_inputs(shell, inline):
    e = shell.e
    schedule = shell.islands
    return [
        inline,
        shell.masters,
        schedule.state,
        schedule.routes,
        schedule.masks,
        schedule.reach,
        schedule.failed,
        shell.sweeps,
        *shell.proj,
        *shell.corner,
        shell.skin.fem,
        e.fc,
        e.ext_f,
        e.ext_m,
        shell.inertia,
        e.w,
        float(e.m.damping),
        e.load_arr,
        *shell.contact_inputs(),
    ]


def cooperative_update(shell):
    launch = copy(shell.islands.compact)
    launch.blocks = launch.device.sm_count
    stride = launch.blocks * launch.block_dim
    launch.cmd = wp.launch(
        full_update,
        stride,
        [shell.slaves, stride, *update_inputs(shell, True)],
        device=launch.device,
        block_dim=launch.block_dim,
        record_cmd=True,
    )
    return launch


def advance(shell):
    e = shell.e
    schedule = shell.islands
    schedule.classify(shell, before_gather=True)

    def grouped():
        shell.gather_step()
        wp.launch(
            check_gathered,
            len(shell.masters),
            [shell.masters, e.v, e.dt_arr, schedule.reach, schedule.failed],
            device=e.dev,
        )
        schedule.compact.run()
        wp.launch(
            move, len(shell.masters), [shell.masters, e.x, e.v, e.dt_arr], device=e.dev
        )

    inline = shell.contact_method == "fused_inline"

    def disjoint():
        wp.launch(
            independent,
            len(shell.masters),
            update_inputs(shell, inline),
            device=e.dev,
        )

    full = shell.contact_method == "fused_all"
    if inline or full:
        if full:
            schedule.full_update.run()
        else:
            disjoint()
        schedule.compact.run()
        wp.launch(
            group_move,
            len(shell.masters),
            [shell.masters, schedule.state, e.x, e.v, e.dt_arr],
            device=e.dev,
        )
    else:
        wp.capture_if(schedule.state[1:2], on_true=grouped, on_false=disjoint)
    # A slave may read several masters advanced by different thread blocks.
    if len(shell.slaves):
        wp.launch(
            group_interpolate if full else interpolate,
            len(shell.slaves),
            [
                shell.slaves,
                *([schedule.state] if full else []),
                shell.support,
                shell.weight,
                e.x,
                e.v,
                e.w,
            ],
            device=e.dev,
        )
