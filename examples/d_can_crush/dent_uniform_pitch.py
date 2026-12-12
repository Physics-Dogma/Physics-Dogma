"""Run the archived uniform replay with only the nominal shell/contact pitch changed."""
import argparse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import numpy as np
import dent_cell_refinement as replay

def run(pitch, folder):
    folder.mkdir(parents=True, exist_ok=False)
    original = replay.scene
    reference, directions, ref_t, ref_s = original()
    centers = reference.eng.body_positions()
    rotations = np.array(reference._R)
    del reference
    def scene():
        world, dirs, t, s = original()
        np.testing.assert_array_equal(ref_t,t)
        np.testing.assert_array_equal(ref_s,s)
        for i,(center,rotation) in enumerate(zip(centers,rotations)):
            world.eng.set_body_pose(i,center,rotation)
        world._R = list(rotations)
        world.diagnostics.rotations.assign(rotations) if world.diagnostics is not None else None
        dirs = directions
        np.savez(folder/'boundary.npz', dirs=dirs, bp=world.eng.bp.numpy(), rotation=world.eng.bR.numpy(), t=t, s=s)
        return world, dirs, t, s
    with patch.dict(replay.can.DEFAULTS, h_circ=pitch,h_ax=pitch), patch.object(replay,'scene',scene):
        summary=replay.replay('uniform',SimpleNamespace(output=folder,sweeps=1,angle_deg=1.,check_ms=.5))
    summary.update(mesh_pitch_mm=pitch,target_dt_s=replay.can.DEFAULTS['target_dt'])
    (folder/'uniform'/'summary.json').write_text(json.dumps(summary,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pitch',type=float)
    parser.add_argument('folder',type=Path)
    args=parser.parse_args()
    run(args.pitch,args.folder)
