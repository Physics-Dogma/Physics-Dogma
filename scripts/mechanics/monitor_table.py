#!/usr/bin/env python
"""Markdown table of monitor statistics (output of analyse_adaptive_monitor.py --out): per regime / phase the steps,
true local errors over the tolerance, steps over it by each check, missed steps and effectivities (min / 5 % / median /
max). Usage: monitor_table.py stats.json [stats.json ...]"""
import json
import sys


def q(v):
    return "-" if not v else f"{v['min']:.3g} / {v['p5']:.3g} / {v['median']:.3g} / {v['max']:.3g}"


for f in sys.argv[1:]:
    d = json.load(open(f))
    for run, s in d.items():
        print(f"\n**{run}** ({s['n_steps']} steps with a FOM reference; trigger AUC: "
              + ", ".join(f"{k} {v:.2f}" for k, v in s.get("trigger_auc", {}).items()) + ")\n")
        print("| group | steps | truly > tol | decision > tol | missed | decision eff. | one Newton step eff. | "
              "certified-point bound eff. | energy bound eff. (> tol) | check ms (median) |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        for g, v in s.items():
            if not isinstance(v, dict) or "steps" not in v:
                continue
            cm = v.get("check_ms") or {}
            print(f"| {g} | {v['steps']} | {v['truly_over_tol']} | {v['lin_over_tol']} | {v['missed_lin']} | "
                  f"{q(v.get('effectivity_lin'))} | {q(v.get('effectivity_lin1'))} | {q(v.get('effectivity_goal_bound'))} | "
                  f"{q(v.get('effectivity_energy'))} ({v['energy_bound_over_tol']}) | "
                  f"{cm.get('median', float('nan')):.0f} |")
