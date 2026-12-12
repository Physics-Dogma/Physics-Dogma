"""Pointwise rebound envelopes, with each FEM run aligned to its own first contact."""
import argparse
import json
from pathlib import Path
import numpy as np


def trajectory(folder):
    summary = json.loads((folder / "summary.json").read_text())
    assert not summary["failure"] and summary["arm"] == "dynamic"
    assert summary["restitution_correction"]["e_floor"] is None
    assert not summary["restitution_correction"]["per_impact"]
    assert np.isclose(summary["model"]["damping"]["beta_s"], 270e-6)
    with np.load(folder / "series.npz") as data:
        dt = summary["fall"]["ball_dt_s"]
        t = data["t"]
        contact = t[np.flatnonzero(data["force"] > .05)[0]] - dt / 2
        clock = t - contact
        rise = 1000 * (data["zc"] - np.interp(0, clock, data["zc"]))
    return clock, rise, summary["model"]["material"]["E_Pa"]


def collect(args):
    with np.load(args.video) as video:
        keys = ["video_t", "video_rise_mm", "video_rise_lower_mm",
                "video_rise_upper_mm", "video_contacts_s"]
        data = {key: video["tennis_" + key] for key in keys}
    nominal_t, nominal_h, _ = trajectory(args.published)
    t = nominal_t[(nominal_t >= 0) & (nominal_t <= 1.5)]
    curves, moduli = [], []
    for band in ("low", "mid", "high"):
        clock, rise, modulus = trajectory(args.runs / band)
        assert clock[0] <= t[0] and clock[-1] >= t[-1]
        curves.append(np.interp(t, clock, rise))
        moduli.append(modulus)
    assert len(set(moduli)) == 3
    np.testing.assert_allclose(curves[1], np.interp(t, nominal_t, nominal_h), rtol=0, atol=1e-5)
    np.savez_compressed(args.output, time_s=t, fem_rise_mm=curves, youngs_modulus_pa=moduli,
                        compression_target_mm=[4.95, 6.2, 7.4], damping_s=270e-6, **data)


def draw(ax, data, simulation_color, experiment_color):
    curves = data["fem_rise_mm"]
    ax.fill_between(data["time_s"], curves.min(axis=0), curves.max(axis=0),
                    color=simulation_color, alpha=.26, linewidth=0, zorder=1)
    time = data["video_t"]
    for start, end in zip(data["video_contacts_s"][:-1], data["video_contacts_s"][1:]):
        # Observations are missing around impacts. Connect only within each observed arc.
        arc = (time >= start) & (time < end)
        ax.fill_between(time[arc], data["video_rise_lower_mm"][arc],
                        data["video_rise_upper_mm"][arc], color=experiment_color,
                        alpha=.23, linewidth=0, zorder=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("runs", "published", "video", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    collect(parser.parse_args())
