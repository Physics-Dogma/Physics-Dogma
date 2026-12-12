"""Project the gas contributions on the same fixed FEM basis as the drop film."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
SIM = HERE.parents[1]
sys.path[:0] = [str(SIM/'examples/a_tennis_ball'),str(SIM)]
import tennis_ball as tb
from ball_linear import start_drop, floor_face, lumped_mass_t10, RHO_GAS, GAMMA_AD

def prepare():
    settings = tb.settings(tb.parse_args(['--no-adaptive']))
    m = tb.make_object(settings)
    start_drop(m, 0, 0, floor_face())
    old = np.load(HERE/'model.npz')
    keep = np.r_[2,6:46]
    basis = m.B[:,keep]
    gas = ~m.shell
    mg = lumped_mass_t10(m.X, m.om.tets[gas], RHO_GAS, m._elem_vol()[gas])
    gas_mass = basis.T @ (np.repeat(mg,3)[:,None]*basis)
    gas_stiffness = basis.T @ (m._gas_solid.K @ basis)
    np.testing.assert_allclose(m.Mr[np.ix_(keep,keep)],old['M'],atol=1e-8)
    np.testing.assert_allclose(m.Kr[np.ix_(keep,keep)],old['K'],atol=.1,rtol=1e-6)
    np.savez(HERE/'gas_projection.npz', M=gas_mass,K=(gas_stiffness+gas_stiffness.T)/2,
             modulus=settings['E'],rho=m.rho_shell,gamma=GAMMA_AD)
    print('reference E, density, total and gas mass:',settings['E'],m.rho_shell,m.mass,mg.sum())

if __name__=='__main__':
    prepare()
