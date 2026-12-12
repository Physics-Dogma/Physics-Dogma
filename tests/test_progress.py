"""Progress helpers of the reduced-model preparation: text bars, status line, progress file, panel bar."""

import io

import numpy as np

from src.grasp.rom_builder import status_line
from src.rendering.status_panel import PROGRESS_RGB, Cell, Row, StatusPanel
from src.utils.progress import ProgressFile, ProgressLine, fmt_duration, read_progress, text_bar


def test_text_bar_and_duration():
    assert text_bar(0.5, 10) == "[#####-----]"
    assert text_bar(1.7, 4) == "[####]" and text_bar(-1.0, 4) == "[----]"
    assert len(text_bar(None, 10)) == 12
    assert fmt_duration(5.2) == "5 s" and fmt_duration(65) == "1:05" and fmt_duration(3725) == "1:02:05"
    assert fmt_duration(None) == "?" and fmt_duration(float("nan")) == "?"


def test_progress_line_not_a_terminal_prints_every_few_seconds():
    t = [0.0]
    out = io.StringIO()
    line = ProgressLine(out, every=5.0, tty=False, clock=lambda: t[0])
    for k in range(12):  # one update per second
        t[0] = float(k)
        line.update(f"step {k}")
    line.update("stage change", force=True)
    line.print("permanent")
    line.close()
    assert out.getvalue().splitlines() == ["step 0", "step 5", "step 10", "stage change", "permanent"]


def test_progress_line_terminal_rewrites_in_place():
    out = io.StringIO()
    line = ProgressLine(out, tty=True)
    line.update("a long status")
    line.update("short")
    line.close()
    s = out.getvalue()
    assert s.startswith("\ra long status") and "\rshort" + " " * 8 in s and s.endswith("\n")


def test_progress_file_roundtrip_and_throttle(tmp_path):
    p = tmp_path / "sub" / "progress.json"
    assert read_progress(p) == {}
    pf = ProgressFile(p, every=60.0)
    pf.write(t=0.5, phase="squeeze", force=True)
    pf.write(t=0.6)  # throttled: not written yet
    d = read_progress(p)
    assert d["t"] == 0.5 and d["phase"] == "squeeze" and "written" in d
    pf.write(force=True)
    assert read_progress(p)["t"] == 0.6
    assert not list(p.parent.glob("*.tmp"))


def test_status_line_of_a_snapshot():
    run = {"label": "×0.6", "frac": 0.25, "left": "t 2.00 / ≈ 8.0 s", "right": "squeeze", "note": None,
           "eta": 90.0, "state": "running"}
    snap = {"stage": "gathering snapshots", "index": 1, "of": 2, "runs": [run, dict(run, label="×1.4", frac=0.5)],
            "elapsed": 61.0, "eta": 90.0, "build_elapsed": None, "error": None, "kind": "snapshots"}
    s = status_line(snap)
    assert s.startswith("[rom] gathering snapshots (1/2) | 1:01, ETA ≈ 1:30 | ")
    assert "×0.6 [###---------] t 2.00 / ≈ 8.0 s squeeze" in s and "×1.4 [######------]" in s
    assert status_line(snap, width=80) == "[rom] gathering snapshots (1/2) | 1:01, ETA ≈ 1:30 | ×0.6 25% squeeze | ×1.4 50% squeeze"
    s = status_line(dict(snap, stage="building POD + ECSW", index=2, build_elapsed=3.0, eta=None))
    assert s == "[rom] building POD + ECSW (2/2): 3 s | total 1:01"


def test_panel_progress_bar_fills_the_fraction():
    img = np.zeros((400, 700, 3), np.uint8)
    blue = lambda a: int(np.all(np.abs(a.astype(int) - PROGRESS_RGB) <= 3, axis=-1).sum())  # noqa: E731
    counts = []
    for frac in (0.0, 0.25, 1.0):
        rows = [Row("Run ×0.6", [Cell("t 2.00 / ≈ 8.0 s"), Cell("squeeze")], progress=frac)]
        counts.append(blue(StatusPanel("Test").draw(img, rows, scale=1.0)))
    assert counts[0] == 0 and 0 < counts[1] < counts[2]
    assert abs(counts[1] / counts[2] - 0.25) < 0.05
