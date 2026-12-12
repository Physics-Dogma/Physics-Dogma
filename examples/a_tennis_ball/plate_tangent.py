"""Direct equilibrium sensitivities for the two infinite plates in plate_test."""
import numpy as np

from ball_linear import BallStatic


class PlateTangentBall(BallStatic):
    """Differentiate the converged equilibrium and the committed Coulomb friction history."""

    def _commit_equilibrium(self, z, t):
        contact = self.contact
        u = self.displacement(z)
        xq = contact._xq(contact._as_local(u))
        if not hasattr(self, "_anchor_tangents"):
            # Geometry and initial contact anchors are independent of both log parameters.
            self._anchor_tangents = [np.zeros((*a.shape, 2)) for a in contact.anchor]

        fc, Kc, _ = contact.evaluate(u, t)
        # Rubber stiffness and both plate penalties scale with E. Core stiffness is fixed.
        shell_force = self.solid.K @ u - self._gas_solid.K @ u
        rhs = np.column_stack((fc - shell_force, self._gfac * self.f_g))
        face_data = []
        for k, anchor in enumerate(self._anchor_tangents):
            _, rotation = contact.pose(k, t)
            _, D, _, state, _, _, _ = contact._traction(xq, k, t, True)
            # Anchor motion changes only the tangential slip in the contact law.
            anchor_world = np.einsum("ij,...jp->...ip", rotation[:, :2], anchor[..., :2, :])
            history_load = -np.einsum("...ij,...jp->...ip", D, anchor_world)
            nodal = np.einsum("qa,fq,fqip->faip", contact.N, contact.dA, history_load)
            np.add.at(rhs.reshape(-1, 3, 2), contact.tris, nodal)
            face_data.append((rotation, D, state, anchor_world))

        if self.reduced:
            rhs = self.B.T @ rhs
            _, stiffness, _ = self._residual(z, t)
        else:
            stiffness = ("lowrank", Kc, self._pins)
        if self._pins is not None:
            dofs, k_pin = self._pins
            rhs[dofs, 0] -= k_pin * z[dofs]
        dz = np.column_stack([self._solve(stiffness, direction) for direction in rhs.T])
        du = self.B @ dz if self.reduced else dz
        dxq = np.einsum("qa,faip->fqip", contact.N, du.reshape(-1, 3, 2)[contact.tris])
        for k, (rotation, D, state, anchor_world) in enumerate(face_data):
            # D acts at the converged contact branch with incoming anchors held fixed.
            dtau = np.einsum("...ij,...jp->...ip", D, dxq - anchor_world)
            if contact.targets[k].name == "top":
                self.top_sensitivity = np.einsum("fq,i,fqip->p", contact.dA, rotation[:, 2], dtau)
                self.top_sensitivity[0] += contact.face_forces()[k]["normal"]
            local = np.einsum("ij,...ip->...jp", rotation, dxq)
            if contact.targets[k].mu > 0:
                # In slip the new anchor is x + traction_t / eps_t. The explicit
                # log-E terms in this ratio cancel because eps_t also scales with E.
                slide = np.einsum("ij,...ip->...jp", rotation[:, :2], dtau) / contact.eps_t[k]
                local[..., :2, :] += (state == 2)[..., None, None] * slide
                local = np.where((state == 1)[..., None, None], self._anchor_tangents[k], local)
            self._anchor_tangents[k] = local
        super()._commit_equilibrium(z, t)
