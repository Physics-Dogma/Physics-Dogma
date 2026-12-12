"""Static two-plane manufactured equilibrium tests separate contact-row identities."""
from pathlib import Path
import sys
import numpy as np

folder = Path(__file__).resolve().parent
sys.path[:0] = [str(folder.parents[3]),str(folder.parents[1])]
from alternative_contacts.penalty import native_adapter
from src.cloth.mesh import grid_sheet
from src.cloth.mj_model import model_from_mesh
from src.cloth.mj_reference import MJOptions, ContactSpec, Geom, PLANE
from src.cloth.params import ClothParams


def check():
    import io
    side, force, radius = .02, 30., .0005
    sheet = grid_sheet(side,side,3,3)
    model = model_from_mesh(sheet,ClothParams(),radius=radius)
    pressure_stiffness = 30./(.0175*.0176*.0001)
    distance = radius - force/(pressure_stiffness*side**2)
    mu = ContactSpec(friction=.5)
    lower = Geom(PLANE,(0.,0.,0.), np.array([0.,0.,-distance]),np.eye(3),mu)
    upper = Geom(PLANE,(0.,0.,0.), np.array([0.,0.,distance]),np.diag([1.,-1.,-1.]),mu)
    options = MJOptions(timestep=.001,cone='elliptic',gravity=(0.,0.,0.))
    cls = native_adapter().ClothMJ
    cloth = cls(model,[lower,upper],options,mu,False)
    result = cloth.step()
    assert result.converged
    np.testing.assert_allclose(result.geom_force, [[0.,0.,-force],[0.,0.,force]], atol=1e-10)
    np.testing.assert_allclose(cloth.v, 0., atol=1e-10)
    print("Opposed planes in static equilibrium return 30 N on each side.")
    initial_v = cloth.v
    initial_v[:,0] = 0.05
    cloth.v = initial_v
    assert cloth.step().converged
    history = cloth.checkpoint_state()
    assert np.any(history["extensions"]) and np.all(history["loads"]>0.)
    assert set(history["feature_ids"][:,0]) == {0,1}
    stream = io.BytesIO()
    np.savez(stream,**history)
    resumed = cls(model,[lower,upper],options,mu,False)
    assert resumed.checkpoint_state()["feature_ids"].shape == (0,4)
    resumed.restore_checkpoint_state(resumed.checkpoint_state())
    resumed.x, resumed.v, resumed.t, resumed.qacc_warm = cloth.x, cloth.v, cloth.t, cloth.qacc_warm
    stream.seek(0)
    with np.load(stream,allow_pickle=False) as stored:
        resumed.restore_checkpoint_state(stored)
    for key in history:
        np.testing.assert_array_equal(history[key],resumed.checkpoint_state()[key])
    first,second = cloth.step(),resumed.step()
    assert first.converged and second.converged
    np.testing.assert_allclose(first.geom_force,second.geom_force,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose(cloth.x,resumed.x,atol=1.e-15,rtol=0.)
    np.testing.assert_allclose(cloth.v,resumed.v,atol=1.e-12,rtol=0.)
    print(f"Restored {len(history['loads'])} loaded springs and matched the next-step forces and motion.")


if __name__ == "__main__":
    check()
