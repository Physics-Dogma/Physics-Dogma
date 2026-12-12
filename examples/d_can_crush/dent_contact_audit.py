"""Audit the skin bound at every shell microstep in an untimed validation run."""
import warp as wp


@wp.kernel
def check_motion(x: wp.array(dtype=wp.vec3), anchor: wp.array(dtype=wp.vec3),
                 max_squared: wp.array(dtype=float)):
    i = wp.tid()
    d = wp.length_sq(x[i] - anchor[i])
    if d > max_squared[0]:
        wp.atomic_max(max_squared, 0, d)


@wp.kernel
def check_capacity(count: wp.array(dtype=int), peak: wp.array(dtype=int)):
    wp.atomic_max(peak, 0, count[0])


class ContactAudit:
    def __init__(self, engine):
        self.anchor = wp.empty_like(engine.x)
        self.max_squared = wp.zeros(1, dtype=float, device=engine.dev)
        self.peak_pairs = wp.zeros(1, dtype=int, device=engine.dev)
        rebuild = engine._rebuild
        step = engine._one_step

        def audited_rebuild():
            rebuild()
            wp.copy(self.anchor, engine.x)
            wp.launch(check_capacity, 1, inputs=[engine.pcnt, self.peak_pairs], device=engine.dev)

        def audited_step():
            wp.launch(check_motion, dim=engine.N, inputs=[engine.x, self.anchor, self.max_squared], device=engine.dev)
            step()

        engine._rebuild = audited_rebuild
        engine._one_step = audited_step

    def result(self, engine):
        maximum = float(self.max_squared.numpy()[0])**.5
        return dict(maximum_motion_mm=1000*maximum, half_skin_mm=500*engine.m.contact_skin,
                    peak_pairs=int(self.peak_pairs.numpy()[0]), capacity=engine.cap)
