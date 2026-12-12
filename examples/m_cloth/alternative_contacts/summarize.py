"""Summarize completed full folds in a common world frame."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize

from compare import EXAMPLE, RESULTS
from src.cloth.mesh import grid_sheet

def main():
    base=EXAMPLE/"results/shell_fold"
    baseline=json.loads((base/"comparison.json").read_text())["fem"]
    with np.load(base/"fem/run.npz") as reference:
        positions={"CPU FEM":reference["final"]}
        phase=reference["phase"]
        reference_frames=reference["frames"]
    report={"fem":baseline}
    for method,title in [("impulse_trace","Contact impulses"),("pd","Projective dynamics"),("penalty","Contact springs")]:
        state=RESULTS/method/"full/status.json"
        if not state.exists():
            raise RuntimeError(f"missing full run for {method}")
        record=json.loads(state.read_text())
        report[method]=record
        if record["state"]=="complete":
            if record["steps"]!=14500 or "checked_frames" not in record:
                raise RuntimeError(f"incomplete postprocessing for {method}")
            with np.load(state.parent/"observables.npz") as run:
                positions[title]=run["final"]
                seconds=run["seconds"]
                forces=run["finger_forces_N"]
                assert seconds.shape==(14500,) and forces.shape==(14500,2)
                assert np.isclose(seconds.sum(),record["physics_s"])
                record["mean_normal_fold_N"]=forces[phase=="Fold"].mean(axis=0).tolist()
                record["phase_RTF"]={
                    name:float(.001/seconds[phase==name].mean())
                    for name in dict.fromkeys(phase)
                }
                frame_steps=run["frame_steps"]
                np.testing.assert_array_equal(frame_steps,np.arange(20,14501,20))
                frame_delta=run["frames"].astype(np.float64)-reference_frames
                rms_mm=1000*np.sqrt(np.mean(np.sum(frame_delta**2,axis=2),axis=1))
                record["first_saved_frame_RMS_above_1mm_s"]=(
                    float(.001*frame_steps[np.flatnonzero(rms_mm>1)[0]])
                    if np.any(rms_mm>1) else None
                )
            delta=positions[title]-positions["CPU FEM"]
            record["final_RMS_mm"]=1000*np.sqrt(np.mean(np.sum(delta**2,axis=1)))
            record["RTF_vs_cpu_fem"]=record["window_RTF"]/baseline["rtf"]
    (RESULTS/"full_comparison.json").write_text(json.dumps(report,indent=2))
    final_mm={k:v*1000 for k,v in positions.items()}
    all_points=np.concatenate(list(final_mm.values()))
    low=all_points.min(0)-5;high=all_points.max(0)+5
    mesh=grid_sheet(.25,.25,61,61);faces=mesh.tris
    fig,axes=plt.subplots(2,len(final_mm),figsize=(3.05*len(final_mm),5.9),squeeze=False,layout="constrained")
    cmap=plt.get_cmap("viridis");norm=Normalize(0,max(1,all_points[:,2].max()))
    for idx,(name,x) in enumerate(final_mm.items()):
        for row,(vertical,depth) in enumerate(((1,2),(2,1))):
            ax=axes[row,idx]
            z=x[faces,depth].mean(1)
            order=np.argsort(z if row==0 else -z)
            vertices=x[faces[order]]
            colors=cmap(norm(vertices[:,:,2].mean(1)))
            ax.add_collection(PolyCollection(vertices[:,:,[0,vertical]],facecolors=colors,edgecolors=colors,linewidths=.25))
            ax.set(xlim=(low[0],high[0]),ylim=(low[vertical],high[vertical]),aspect="equal",xlabel="Table x (mm)")
            if idx==0:ax.set_ylabel("Table y (mm)" if row==0 else "Height (mm)")
            if row==0:ax.set_title(name,fontsize=11)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes.ravel().tolist(),label="Height above table (mm)",shrink=.7)
    fig.savefig(RESULTS/"final_shapes.png",dpi=170)
    plt.close(fig)

if __name__=="__main__":
    main()
