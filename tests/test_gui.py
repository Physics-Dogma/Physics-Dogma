"""Tests for the Streamlit GUI package and app entrypoint."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

from src.gui.catalog import get_example, get_examples, resolve_script
from src.gui.results import discover_results, extract_kpis, load_npz_series
from src.gui.runner import SimRun, build_command

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_catalog_covers_all_19_examples_and_paths_exist():
    examples = get_examples()
    assert len(examples) == 19
    ids = [ex.id for ex in examples]
    assert len(ids) == len(set(ids))

    for ex in examples:
        script_path = REPO_ROOT / ex.script
        assert script_path.is_file(), f"Missing script for {ex.id}: {ex.script}"
        if ex.readme is not None:
            assert (REPO_ROOT / ex.readme).is_file(), f"Missing README for {ex.id}: {ex.readme}"
        if ex.cwd is not None:
            assert (REPO_ROOT / ex.cwd).is_dir(), f"Missing cwd for {ex.id}: {ex.cwd}"
        for var in ex.variants:
            assert (REPO_ROOT / var.script).is_file(), f"Missing variant script for {ex.id}/{var.id}: {var.script}"
            s_rel, _ = resolve_script(ex, var.id)
            assert s_rel == var.script


def test_build_command_defaults_overrides_variants_and_extra():
    tennis = get_example("a_tennis_ball")
    # Default linear variant omits unchanged defaults
    cmd_default = build_command(tennis, {}, variant_id="linear", python_executable="python")
    assert cmd_default == ["python", "examples/a_tennis_ball/tennis_ball.py"]

    # Overrides + bool + custom out + extra args
    cmd_override = build_command(
        tennis,
        {"--impacts": 3, "--band": "high", "--full": True, "--video": True, "--out": "tmp/out"},
        extra_args="--dt 0.002",
        variant_id="linear",
        python_executable="python",
    )
    assert cmd_override == [
        "python",
        "examples/a_tennis_ball/tennis_ball.py",
        "--impacts",
        "3",
        "--band",
        "high",
        "--full",
        "--video",
        "--out",
        "tmp/out",
        "--dt",
        "0.002",
    ]

    # Nonlinear variant omits linear-only flags (--full, --rom-r, --no-adaptive, --arm)
    cmd_nl = build_command(
        tennis,
        {"--full": True, "--rom-r": 80, "--impacts": 2},
        variant_id="nonlinear",
        python_executable="python",
    )
    assert cmd_nl == ["python", "examples/a_tennis_ball/tennis_ball_nonlinear.py", "--impacts", "2"]

    # Positional argument variant (q_sports_ball_rom/run.py)
    q_ex = get_example("q_sports_ball_rom")
    cmd_q = build_command(q_ex, {}, variant_id="run", python_executable="python")
    assert cmd_q == [
        "python",
        "examples/q_sports_ball_rom/run.py",
        "api",
        "meta",
        "microsoft",
        "openai",
        "nvidia",
    ]

    # j_ssdem_box explicitly passes --backend cpu by default
    box = get_example("j_ssdem_box")
    cmd_box = build_command(box, {}, python_executable="python")
    assert cmd_box == ["python", "examples/j_ssdem_box/ssdem_box.py", "--backend", "cpu"]


def test_boat_help_works_without_warp():
    r = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples/n_boat/boat.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert r.returncode == 0, r.stderr
    assert "--vessel" in r.stdout


def test_discover_results_kpis_and_npz_series():
    q_ex = get_example("q_sports_ball_rom")
    q_bundles = discover_results(q_ex, REPO_ROOT)
    assert q_bundles, "Expected saved results for q_sports_ball_rom"
    assert any(p.name == "summary.csv" for p in q_bundles[0].csvs)

    tennis = get_example("a_tennis_ball")
    t_bundles = discover_results(tennis, REPO_ROOT)
    if t_bundles:
        summary_json = next((p for p in t_bundles[0].jsons if p.name == "summary.json"), None)
        if summary_json is not None:
            kpis = extract_kpis(summary_json)
            assert kpis
        series_npz = next((p for p in t_bundles[0].npzs if p.name == "series.npz"), None)
        if series_npz is not None:
            t_key, series = load_npz_series(series_npz)
            assert t_key == "t"
            assert len(series) >= 2


def test_simrun_captures_output_and_stops():
    run = SimRun(
        cmd=[sys.executable, "-c", "print('hello'); print('world')"],
        cwd=REPO_ROOT,
        example_id="test",
        label="test short",
    )
    deadline = time.monotonic() + 10.0
    while run.is_running and time.monotonic() < deadline:
        time.sleep(0.05)
    assert run.status == "completed"
    assert run.returncode == 0
    assert "hello" in run.log_text()
    assert "world" in run.log_text()

    long_run = SimRun(
        cmd=[sys.executable, "-c", "import time; print('started', flush=True); time.sleep(30)"],
        cwd=REPO_ROOT,
        example_id="test_stop",
        label="test stop",
    )
    time.sleep(0.2)
    assert long_run.is_running
    long_run.stop(timeout_s=3.0)
    assert not long_run.is_running
    assert long_run.status == "stopped"


def test_streamlit_apptest_loads_and_switches_examples():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(REPO_ROOT / "streamlit_app.py"), default_timeout=30)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.tabs) == 4
    assert "Tennis Ball Drop" in at.title[0].value

    # Switch to a CUDA-only example and verify it renders cleanly without hardcoded AMD/ROCm text
    ex_select = at.sidebar.selectbox[1]
    ex_select.select("j_ssdem_hourglass")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Hourglass" in at.title[0].value
    banner_texts = [el.value for el in (*at.info, *at.warning)]
    assert banner_texts
    assert all("AMD" not in text and "ROCm" not in text for text in banner_texts)

    # Switch to another example with variants (e_sandwich_beam)
    at.sidebar.selectbox[1].select("e_sandwich_beam")
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Sandwich Beam" in at.title[0].value


def test_catalog_has_no_machine_specific_amd_rocm_messages():
    for ex in get_examples():
        assert "AMD" not in ex.hardware_note, f"Hardcoded AMD note in {ex.id}: {ex.hardware_note}"
        assert "ROCm" not in ex.hardware_note, f"Hardcoded ROCm note in {ex.id}: {ex.hardware_note}"
        for p in ex.params:
            assert "AMD" not in p.help, f"Hardcoded AMD help in {ex.id}/{p.flag}: {p.help}"
            assert "ROCm" not in p.help, f"Hardcoded ROCm help in {ex.id}/{p.flag}: {p.help}"
