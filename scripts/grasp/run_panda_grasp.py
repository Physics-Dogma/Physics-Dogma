#!/usr/bin/env python
"""Grasp on the Franka Emika Panda with our own renderer (stills, videos, interactive viewer).

Command line of :mod:`src.grasp.panda_demo` (see there for all options):

    python scripts/grasp/run_panda_grasp.py --config grasp_panda_finray                 # gt feedback → results/figure2_panda/gt/
    python scripts/grasp/run_panda_grasp.py --config grasp_panda_finray --video --story --object action_figure
    python scripts/grasp/run_panda_grasp.py --feedback inverse                           # inverse estimate, known contact
    python scripts/grasp/run_panda_grasp.py --feedback mypkg.feedback:make               # any factory f(mech, cfg) -> feedback
    python scripts/grasp/run_panda_grasp.py --interactive                                # live window (needs a display)
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.grasp.panda_demo import argument_parser, run  # noqa: E402

if __name__ == "__main__":
    run(argument_parser().parse_args(), results_root=ROOT / "results")
