"""Representative-interaction quasicontinuum-style sampling of the discrete can shell.

Two axial cells share a representative interaction outside the central contact
band. The quadrature weight is two, and the choice of lower/upper sample
alternates around the circumference. Linear interpolation P constrains fine
translations and rotations. Internal forces and moments are assembled with
P transpose. Contact is integrated on the representative shell surface.
"""
import numpy as np

from src.shell import warp_engine as shell
from src.shell.model import element_geometry

wp = shell.wp


@wp.kernel
def interpolate(pair: wp.array(dtype=wp.vec2i), x: wp.array(dtype=wp.vec3),
                v: wp.array(dtype=wp.vec3), w: wp.array(dtype=wp.vec3),
                xx: wp.array(dtype=wp.vec3), vv: wp.array(dtype=wp.vec3), ww: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    a = pair[i][0]
    b = pair[i][1]
    xx[i] = 0.5 * (x[a] + x[b])
    vv[i] = 0.5 * (v[a] + v[b])
    ww[i] = 0.5 * (w[a] + w[b])


@wp.kernel
def assemble(side: wp.array(dtype=int), fem: wp.array2d(dtype=float)):
    # Corner order: bottom-left, bottom-right, top-right, top-left.
    e = wp.tid()
    if side[e] != 0:
        for c in range(6):
            bl = fem[c, e]
            br = fem[6+c, e]
            tr = fem[12+c, e]
            tl = fem[18+c, e]
            if side[e] < 0:
                fem[c, e] = 2.0*bl + tl
                fem[6+c, e] = 2.0*br + tr
                fem[12+c, e] = tr
                fem[18+c, e] = tl
            else:
                fem[c, e] = bl
                fem[6+c, e] = br
                fem[12+c, e] = br + 2.0*tr
                fem[18+c, e] = bl + 2.0*tl


class SampledShell(shell.WarpEngine):
    def __init__(self, model, reference, columns):
        super().__init__(model)
        ids = model.grading['ref_node']
        inverse = np.full(reference.n_nodes, -1, dtype=int)
        inverse[ids] = np.arange(len(ids))
        fine = np.arange(reference.n_nodes)
        missing = inverse < 0
        pair = np.column_stack([inverse, inverse])
        pair[missing, 0] = inverse[fine[missing] - columns]
        pair[missing, 1] = inverse[fine[missing] + columns]
        assert pair.min() >= 0
        quads = ids[model.quads]
        first = quads[:, 0]
        rows = (quads[:, 3] - first) // columns
        assert set(rows) <= {1, 2}
        assert np.array_equal(quads[:, :2], reference.quads[first, :2])
        upper = ((first % columns + first // columns // 2) % 2).astype(bool)
        representatives = first + columns * ((rows == 2) & upper)
        self.sample_ids = representatives
        self.parent_element = np.empty(reference.n_elem, dtype=np.int32)
        self.parent_element[first] = np.arange(self.E)
        doubled = rows == 2
        self.parent_element[first[doubled] + columns] = np.flatnonzero(doubled)
        self.macro_rows = first // columns
        side = np.where(rows == 1, 0, np.where(upper, 1, -1))
        assert rows.sum() == reference.n_elem

        self.pair = wp.array(pair, dtype=wp.vec2i, device=self.dev)
        self.side = wp.array(side, dtype=wp.int32, device=self.dev)
        self.sample_quads = wp.array(reference.quads[representatives].ravel(), dtype=wp.int32, device=self.dev)
        self.sample_thick = wp.array(reference.thick[representatives], dtype=float, device=self.dev)
        self.sample_wave = wp.array(reference.wave_eff()[representatives], dtype=float, device=self.dev)
        self.sample_mat = wp.array(reference.mat[representatives], dtype=int, device=self.dev)
        self.xx, self.vv, self.ww = [wp.zeros(reference.n_nodes, dtype=wp.vec3, device=self.dev) for _ in range(3)]
        rest = model.x0[pair].mean(axis=1)
        tangent = element_geometry(rest, reference.quads[representatives])[0]
        self.e1p = wp.array(tangent, dtype=wp.vec3, device=self.dev)
        # Row-sum lumping of the projected reference mass P^T M P.
        for name in ('mass', 'inertia'):
            lump = np.bincount(pair.ravel(), weights=np.repeat(getattr(reference, name)*.5, 2), minlength=self.N)
            getattr(self, name).assign(lump.astype(np.float32))
        self.project_nodes()

    def project_nodes(self):
        wp.launch(interpolate, dim=len(self.xx), inputs=[self.pair, self.x, self.v, self.w,
                                                        self.xx, self.vv, self.ww], device=self.dev)

    def stable_dt(self, safety=.8):
        self.project_nodes()
        self.dtmin.fill_(1e30)
        wp.launch(shell.stable_dt_kernel, dim=self.E, inputs=[self.xx, self.sample_quads,
                  self.sample_wave, self.dtmin], device=self.dev)
        return float(safety * self.dtmin.numpy()[0])

    def _one_step(self):
        m = self.m
        self.project_nodes()
        block = self.elem_block
        wp.launch_tiled(shell.element_tiled_kernel(self.nip, block, 1, self.elem_maxreg),
            dim=[(self.E + block - 1)//block], inputs=[
                self.xx, self.vv, self.ww, self.sample_quads, self.sample_thick, self.sample_mat,
                self.matE, self.matNu, self.tab, self.dep, self.ntab, self.xi, self.wi, self.nip,
                float(m.kappa_s), float(m.eps_t), float(m.eps_w), float(m.eps_r), self.dt_arr,
                self.sig, self.ep, self.qs, self.hgt, self.hgz, self.hgr, self.e1p, self.fem, self.eel,
                self.P, self.pp, self.pv, self.plast, self.pimp, self.dtl, self.cpot,
                self.NB, self.bp, self.bpd, self.bv, self.blf, self.blm, self.bimp, self.bimpm, self.bdtl,
                self.E, self._sig3, self._ep2], device=self.dev, block_dim=block)
        wp.launch(assemble, dim=self.E, inputs=[self.side, self.fem], device=self.dev)
        wp.launch(shell.contact_pairs, dim=self.pair_threads, inputs=[
            self.x, self.v, self.tri, self.E, self.thick, self.node_thick, self.mass, self.pnode,
            self.ptri, self.pcnt, self.cap, self.pair_threads, float(m.contact_alpha), float(m.contact_friction),
            float(m.contact_vreg), self.dt_arr, self.fc, self.cpot, self.sfric], device=self.dev)
        wp.launch(shell.node_kernel, dim=self.N, inputs=[
            self.x, self.v, self.w, self.fem, self.node_ptr, self.node_list, self.has_ext, self.fc, self.mass,
            self.inertia, self.node_thick, self.free_v, self.free_w, self.ext_f, self.ext_m, self.load_arr,
            float(m.damping), self.dt_arr, self.P, self.pp, self.pn, self.pv, self.pmu, self.plast, self.nerg,
            self.NB, self.bp, self.bR, self.bh, self.br, self.bv, self.bmu, self.blf, self.blm], device=self.dev)


    def transfer_to(self, other):
        """Prolongate current motion and replicate the sampled material history when splitting a cell."""
        self.project_nodes()
        ids = other.m.grading['ref_node'] if getattr(other.m, 'grading', None) else np.arange(other.N)
        for src, dst in ((self.xx, other.x), (self.vv, other.v), (self.ww, other.w)):
            dst.assign(src.numpy()[ids])
        targets = getattr(other, 'sample_ids', np.arange(other.E))
        parent = self.parent_element[targets]
        for name in ('sig', 'ep', 'qs', 'hgt', 'hgz', 'hgr', 'e1p'):
            src, dst = getattr(self, name), getattr(other, name)
            data = src.numpy()
            dst.assign(data.reshape(self.E, -1)[parent].reshape(dst.numpy().shape))
        for name in ('bp', 'bpd', 'bR', 'bv', 'pp', 'pv'):
            wp.copy(getattr(other, name), getattr(self, name))
        other.synchronize()
