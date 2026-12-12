"""Read-only reductions for the two-finger Warp shell example."""
import numpy as np
import warp as wp


@wp.kernel
def energy_parts(v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3),
                 mass: wp.array(dtype=wp.float64), inertia: wp.array(dtype=wp.float64),
                 energies: wp.array2d(dtype=wp.float64), partial: wp.array(dtype=wp.vec2d)):
    tid = wp.tid()
    ke = wp.float64(0.)
    internal = wp.float64(0.)
    for i in range(tid, v.shape[0], partial.shape[0]):
        vi = wp.vec3d(v[i])
        wi = wp.vec3d(w[i])
        ke += wp.float64(.5) * (mass[i]*wp.dot(vi, vi) + inertia[i]*wp.dot(wi, wi))
    for i in range(tid, energies.shape[0], partial.shape[0]):
        internal += energies[i, 0] + energies[i, 1]
    partial[tid] = wp.vec2d(ke, internal)


@wp.kernel
def store_energy_ratio(partial: wp.array(dtype=wp.vec2d), history: wp.array(dtype=wp.float64), index: int):
    total = wp.vec2d(0.0, 0.0)
    for j in range(partial.shape[0]):
        total += partial[j]
    history[index] = total[0] / wp.max(total[1], wp.float64(1e-30))


@wp.kernel
def penetration_parts(x: wp.array(dtype=wp.vec3), centers: wp.array(dtype=wp.vec3d),
                      rotations: wp.array(dtype=wp.mat33d), halves: wp.array(dtype=wp.vec3d),
                      radii: wp.array(dtype=wp.float64), thickness: wp.array(dtype=wp.float64),
                      maximum: wp.array(dtype=wp.float64)):
    i = wp.tid()
    point = wp.vec3d(x[i])
    worst = wp.float64(0.)
    for j in range(radii.shape[0]):
        q = wp.transpose(rotations[j]) * (point - centers[j])
        a = wp.vec3d(wp.abs(q[0]), wp.abs(q[1]), wp.abs(q[2])) - halves[j]
        outside = wp.vec3d(wp.max(a[0],wp.float64(0.)),wp.max(a[1],wp.float64(0.)),wp.max(a[2],wp.float64(0.)))
        sd = wp.length(outside) + wp.min(wp.max(a[0],wp.max(a[1],a[2])),wp.float64(0.)) - radii[j]
        worst = wp.max(worst, wp.float64(.5)*thickness[i] - sd)
    if worst > wp.float64(0.):
        wp.atomic_max(maximum, 0, worst)


class DentDiagnostics:
    def __init__(self, model, engine):
        self.eng = engine
        self.mass = wp.array(model.mass, dtype=wp.float64, device=engine.dev)
        self.inertia = wp.array(model.inertia, dtype=wp.float64, device=engine.dev)
        self.thickness = wp.array(model.node_thick, dtype=wp.float64, device=engine.dev)
        self.partial = wp.empty(512, dtype=wp.vec2d, device=engine.dev)
        self.history = wp.empty(8192, dtype=wp.float64, device=engine.dev)
        self.samples = 0
        self.maximum = wp.empty(1, dtype=wp.float64, device=engine.dev)
        self.rotations = wp.array(np.array([b.R for b in model.bodies]), dtype=wp.mat33d, device=engine.dev)
        self.halves = wp.array(np.array([b.half for b in model.bodies]), dtype=wp.vec3d, device=engine.dev)
        self.radii = wp.array([b.radius for b in model.bodies], dtype=wp.float64, device=engine.dev)

    def record_energy(self):
        e = self.eng
        wp.launch(energy_parts, dim=len(self.partial), inputs=[e.v,e.w,self.mass,self.inertia,e.eel,self.partial], device=e.dev)
        if self.samples == len(self.history):
            larger = wp.empty(2 * self.samples, dtype=wp.float64, device=e.dev)
            wp.copy(larger, self.history)
            self.history = larger
        wp.launch(store_energy_ratio, dim=1, inputs=[self.partial, self.history, self.samples], device=e.dev)
        self.samples += 1

    def finish_energy_history(self):
        ratios = self.history[:self.samples].numpy()
        self.samples = 0
        return ratios

    def penetration(self):
        e = self.eng
        self.maximum.zero_()
        wp.launch(penetration_parts, dim=e.N, inputs=[e.x,e.bpd,self.rotations,self.halves,self.radii,
                                                     self.thickness,self.maximum], device=e.dev)
        return float(self.maximum.numpy()[0])
