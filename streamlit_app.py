"""Streamlit web GUI for the Physics Dogma simulator (all 19 examples)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.gui.catalog import (  # noqa: E402
    ExampleSpec,
    ParamSpec,
    active_params,
    get_categories,
    get_example,
    get_examples,
    repo_path,
    resolve_script,
)
from src.gui.results import discover_results, extract_kpis, load_npz_series  # noqa: E402
from src.gui.runner import EnvInfo, SimRun, build_command, detect_environment  # noqa: E402

st.set_page_config(
    page_title="Physics Dogma Simulator",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Probing GPU and rendering backends…")
def _cached_env() -> EnvInfo:
    return detect_environment()


def _init_state() -> None:
    st.session_state.setdefault("active_run", None)
    st.session_state.setdefault("last_runs", {})  # example_id -> SimRun
    st.session_state.setdefault("custom_out_dirs", {})  # example_id -> list[str]
    all_examples = get_examples()
    if "selected_example_id" not in st.session_state:
        st.session_state["selected_example_id"] = all_examples[0].id


def _select_example_callback(example_id: str) -> None:
    st.session_state["selected_example_id"] = example_id
    st.session_state["category_filter"] = "All"
    st.session_state["search_query"] = ""


def _render_sidebar(env: EnvInfo) -> ExampleSpec:
    st.sidebar.title("Physics Dogma")
    st.sidebar.caption("Interactive launcher for all 19 simulator examples")

    active_run: SimRun | None = st.session_state.get("active_run")
    if active_run is not None and active_run.is_running:
        st.sidebar.info(f"Running **{active_run.label}** ({active_run.elapsed_s:.0f} s)")

    categories = ["All", *get_categories()]
    st.sidebar.selectbox("Category", categories, key="category_filter")
    st.sidebar.text_input("Search examples", key="search_query", placeholder="e.g. tennis, lbm, boat, cloth")

    cat = st.session_state.get("category_filter", "All")
    query = str(st.session_state.get("search_query", "")).strip().lower()

    examples = get_examples()
    filtered = [
        ex
        for ex in examples
        if (cat == "All" or ex.category == cat)
        and (
            not query
            or query in ex.title.lower()
            or query in ex.id.lower()
            or query in ex.description.lower()
            or query in ex.category.lower()
            or query in ex.panel.lower()
        )
    ]

    if not filtered:
        st.sidebar.warning("No examples match the current filter.")
        filtered = list(examples)

    ids = [ex.id for ex in filtered]
    if st.session_state["selected_example_id"] not in ids:
        st.session_state["selected_example_id"] = ids[0]

    def _fmt(ex_id: str) -> str:
        ex = get_example(ex_id)
        badge = " ⚠️" if ex.requires_cuda_warp and not env.warp_available else ""
        return f"{ex.panel} {ex.title}{badge}"

    selected_id = st.sidebar.selectbox(
        f"Example ({len(filtered)} / {len(examples)})",
        options=ids,
        format_func=_fmt,
        key="selected_example_id",
    )

    with st.sidebar.expander("Environment & Hardware", expanded=False):
        st.markdown(f"- **Python**: `{env.python_version}`")
        st.markdown(f"- **OpenGL / EGL**: {'✅ Available' if env.gl_available else '❌ Unavailable'}")
        if env.gl_renderer:
            st.caption(env.gl_renderer)
        st.markdown(f"- **Taichi GPU**: {'✅ Available' if env.taichi_gpu_available else '❌ Unavailable'}")
        st.markdown(f"- **NVIDIA Warp (CUDA)**: {'✅ Available' if env.warp_available else '❌ Unavailable'}")
        if env.warp_status:
            st.caption(env.warp_status)
        st.markdown(f"- **C++ Native (MPM/LBM)**: {'✅ Built' if env.cpu_native_available else '⚠️ Not built'}")
        st.markdown(f"- **FFmpeg**: {'✅ Available' if env.ffmpeg_available else '❌ Missing'}")

    return get_example(selected_id)


def _render_param_widget(ex_id: str, variant_id: str | None, spec: ParamSpec) -> Any:
    key = f"param__{ex_id}__{variant_id or 'default'}__{spec.flag or spec.label}"
    if spec.kind == "bool":
        return st.checkbox(spec.label, value=bool(spec.default), help=spec.help or None, key=key)
    if spec.kind == "select":
        choices = list(spec.choices)
        idx = choices.index(spec.default) if spec.default in choices else 0
        return st.selectbox(spec.label, options=choices, index=idx, help=spec.help or None, key=key)
    if spec.kind == "int":
        return st.number_input(
            spec.label,
            min_value=int(spec.min_value) if spec.min_value is not None else None,
            max_value=int(spec.max_value) if spec.max_value is not None else None,
            value=int(spec.default),
            step=int(spec.step) if spec.step is not None else 1,
            help=spec.help or None,
            key=key,
        )
    if spec.kind == "float":
        return st.number_input(
            spec.label,
            min_value=float(spec.min_value) if spec.min_value is not None else None,
            max_value=float(spec.max_value) if spec.max_value is not None else None,
            value=float(spec.default),
            step=float(spec.step) if spec.step is not None else 0.1,
            format="%g",
            help=spec.help or None,
            key=key,
        )
    return st.text_input(spec.label, value=str(spec.default or ""), help=spec.help or None, key=key)


def _render_run_status_body(run: SimRun, *, auto_refresh: bool) -> None:
    status = run.status
    elapsed = run.elapsed_s
    rc = run.returncode

    cols = st.columns(4)
    status_label = {
        "running": "🟢 Running",
        "completed": "✅ Completed",
        "failed": "❌ Failed",
        "stopped": "🛑 Stopped",
    }.get(status, status)
    cols[0].metric("Status", status_label)
    cols[1].metric("Elapsed", f"{elapsed:.1f} s")
    cols[2].metric("Exit code", "—" if rc is None else str(rc))
    cols[3].metric("Example", run.example_id)

    log = run.log_text(max_lines=400)
    st.code(log if log else "(waiting for output…)", language="text")

    if auto_refresh and status != "running":
        st.rerun()


@st.fragment(run_every=1.0)
def _live_run_fragment(run: SimRun) -> None:
    _render_run_status_body(run, auto_refresh=True)


def _render_run_tab(ex: ExampleSpec, env: EnvInfo) -> None:
    variant_id: str | None = None
    if ex.variants:
        var_ids = [v.id for v in ex.variants]
        var_map = {v.id: v for v in ex.variants}
        variant_id = st.radio(
            "Variant",
            options=var_ids,
            format_func=lambda vid: f"{var_map[vid].label} — {var_map[vid].description}"
            if var_map[vid].description
            else var_map[vid].label,
            horizontal=False,
            key=f"variant__{ex.id}",
        )

    script_rel, cwd_rel = resolve_script(ex, variant_id)
    run_cwd = repo_path(REPO_ROOT, cwd_rel) or REPO_ROOT

    st.subheader("Parameters")
    specs = active_params(ex, variant_id)
    values: dict[str, Any] = {}
    if specs:
        bool_specs = [s for s in specs if s.kind == "bool"]
        value_specs = [s for s in specs if s.kind != "bool"]

        if value_specs:
            cols = st.columns(3)
            for idx, spec in enumerate(value_specs):
                with cols[idx % 3]:
                    key = spec.flag or spec.label
                    values[key] = _render_param_widget(ex.id, variant_id, spec)

        if bool_specs:
            bcols = st.columns(3)
            for idx, spec in enumerate(bool_specs):
                with bcols[idx % 3]:
                    key = spec.flag or spec.label
                    values[key] = _render_param_widget(ex.id, variant_id, spec)
    else:
        st.caption("This script takes no configurable CLI parameters.")

    extra_args = st.text_input(
        "Extra CLI arguments",
        value="",
        placeholder="e.g. --dt 0.001 --no-render",
        help="Additional flags appended verbatim using shell splitting (shlex.split).",
        key=f"extra_args__{ex.id}__{variant_id or 'default'}",
    )

    try:
        cmd = build_command(
            ex,
            values,
            extra_args=extra_args,
            variant_id=variant_id,
            python_executable=sys.executable,
            repo_root=REPO_ROOT,
        )
        cmd_error = None
    except ValueError as exc:
        cmd = []
        cmd_error = str(exc)

    st.subheader("Command Preview")
    if cmd_error:
        st.error(f"Invalid extra CLI arguments: {cmd_error}")
    else:
        preview_cmd = [sys.executable, script_rel, *cmd[2:]]
        st.code(" ".join(shlex.quote(tok) for tok in preview_cmd), language="bash")
        if cwd_rel:
            st.caption(f"Working directory: `{cwd_rel}`")

    blocked_by_cuda = ex.requires_cuda_warp and not env.warp_available
    active_run: SimRun | None = st.session_state.get("active_run")
    something_running = active_run is not None and active_run.is_running

    btn_cols = st.columns([1.4, 1.0, 3.6])
    with btn_cols[0]:
        start_clicked = st.button(
            "▶️ Run Simulation",
            type="primary",
            disabled=(blocked_by_cuda or something_running or cmd_error is not None),
            use_container_width=True,
            key=f"run_btn__{ex.id}",
        )
    with btn_cols[1]:
        stop_clicked = st.button(
            "🛑 Stop",
            disabled=not something_running,
            use_container_width=True,
            key=f"stop_btn__{ex.id}",
        )

    if blocked_by_cuda:
        detail = f" ({env.warp_status})" if env.warp_status else ""
        st.warning(f"Run is disabled because this example requires NVIDIA Warp / CUDA{detail}.")
    elif something_running and active_run is not None:
        st.info(f"Another run is currently active: **{active_run.label}**. Stop it or wait for it to finish.")

    if stop_clicked and active_run is not None:
        active_run.stop()
        st.rerun()

    if start_clicked and cmd_error is None:
        out_val = str(values.get("--out", "") or "").strip()
        out_path: Path | None = None
        if out_val:
            cand = Path(out_val)
            out_path = cand if cand.is_absolute() else (REPO_ROOT / cand).resolve()
            saved = st.session_state["custom_out_dirs"].setdefault(ex.id, [])
            if str(out_path) not in saved:
                saved.append(str(out_path))

        run = SimRun(
            cmd=cmd,
            cwd=run_cwd,
            example_id=ex.id,
            label=f"{ex.panel} {ex.title}",
            output_dir=out_path,
        )
        st.session_state["active_run"] = run
        st.session_state["last_runs"][ex.id] = run
        st.rerun()

    display_run: SimRun | None = None
    if active_run is not None and active_run.example_id == ex.id:
        display_run = active_run
    else:
        display_run = st.session_state["last_runs"].get(ex.id)

    if display_run is not None:
        st.divider()
        st.subheader("Run Output")
        if display_run.is_running:
            _live_run_fragment(display_run)
        else:
            _render_run_status_body(display_run, auto_refresh=False)


def _render_results_tab(ex: ExampleSpec) -> None:
    hdr_cols = st.columns([4, 1])
    with hdr_cols[0]:
        st.subheader("Saved Outputs & Media")
    with hdr_cols[1]:
        if st.button("🔄 Refresh", key=f"refresh_res__{ex.id}", use_container_width=True):
            st.rerun()

    extra_dirs = [Path(p) for p in st.session_state["custom_out_dirs"].get(ex.id, [])]
    bundles = discover_results(ex, REPO_ROOT, extra_dirs=extra_dirs)
    if not bundles:
        st.info(
            "No saved results found yet for this example. Run it from the **Run & Configure** tab "
            "or check the configured result folders:\n"
            + "\n".join(f"- `{d}`" for d in ex.results_dirs)
        )
        return

    bundle_map = {b.label: b for b in bundles}
    selected_label = st.selectbox(
        f"Result folder ({len(bundles)} found, newest first)",
        options=list(bundle_map.keys()),
        key=f"res_bundle__{ex.id}",
    )
    bundle = bundle_map[selected_label]

    # KPI cards from summary.json (or first JSON file)
    summary_json = next((p for p in bundle.jsons if p.name == "summary.json"), None)
    if summary_json is not None:
        kpis = extract_kpis(summary_json, max_items=8)
        if kpis:
            st.markdown("#### Key Metrics")
            for start in range(0, len(kpis), 4):
                row = kpis[start : start + 4]
                mcols = st.columns(len(row))
                for col, (k, v) in zip(mcols, row):
                    col.metric(k, v)

    # Rendered markdown summaries
    for md_path in bundle.markdowns:
        with st.expander(f"📄 {md_path.name}", expanded=(md_path.name == "summary.md")):
            st.markdown(md_path.read_text(encoding="utf-8", errors="replace"))

    # Videos
    if bundle.videos:
        st.markdown("#### Videos")
        vcols = st.columns(min(2, len(bundle.videos)))
        for idx, vp in enumerate(bundle.videos):
            with vcols[idx % len(vcols)]:
                st.caption(vp.name)
                st.video(str(vp))

    # Plots / images
    if bundle.images:
        st.markdown("#### Figures")
        icols = st.columns(min(2, len(bundle.images)))
        for idx, ip in enumerate(bundle.images):
            with icols[idx % len(icols)]:
                st.image(str(ip), caption=ip.name, use_container_width=True)

    # Interactive NPZ time-series charts
    if bundle.npzs:
        st.markdown("#### Time-Series Data (`.npz`)")
        npz_map = {p.name: p for p in bundle.npzs}
        npz_name = st.selectbox("Select archive", options=list(npz_map.keys()), key=f"npz__{ex.id}__{bundle.label}")
        time_key, series = load_npz_series(npz_map[npz_name])
        if not series:
            st.caption("No plottable 1D numeric arrays found in this archive.")
        else:
            ref_len = len(series[time_key]) if time_key else None
            plot_keys = [
                k for k, arr in series.items() if k != time_key and (ref_len is None or len(arr) == ref_len)
            ]
            if not plot_keys:
                plot_keys = [k for k in series.keys() if k != time_key]
            if plot_keys:
                chosen = st.multiselect(
                    "Signals to plot",
                    options=plot_keys,
                    default=plot_keys[: min(3, len(plot_keys))],
                    key=f"npz_cols__{ex.id}__{bundle.label}__{npz_name}",
                )
                if chosen:
                    lengths = {len(series[k]) for k in chosen}
                    if len(lengths) == 1:
                        data = {k: series[k] for k in chosen}
                        if time_key and len(series[time_key]) == next(iter(lengths)):
                            df = pd.DataFrame(data, index=series[time_key])
                            df.index.name = time_key
                        else:
                            df = pd.DataFrame(data)
                        st.line_chart(df)
                    else:
                        for k in chosen:
                            st.caption(k)
                            st.line_chart(pd.DataFrame({k: series[k]}))

    # CSV tables
    if bundle.csvs:
        st.markdown("#### Tables (`.csv`)")
        for cp in bundle.csvs:
            with st.expander(f"📊 {cp.name}", expanded=(len(bundle.csvs) == 1)):
                try:
                    df = pd.read_csv(cp)
                    st.dataframe(df, use_container_width=True)
                except Exception as exc:
                    st.warning(f"Could not load {cp.name}: {exc}")

    # JSON files
    if bundle.jsons:
        st.markdown("#### JSON Data")
        for jp in bundle.jsons:
            with st.expander(f"🧾 {jp.name}", expanded=False):
                try:
                    st.json(json.loads(jp.read_text(encoding="utf-8")))
                except Exception as exc:
                    st.warning(f"Could not parse {jp.name}: {exc}")


def _render_catalog_tab(env: EnvInfo) -> None:
    st.subheader("All Examples (19)")
    rows = []
    for ex in get_examples():
        if ex.requires_cuda_warp and not env.warp_available:
            hw = "Requires NVIDIA Warp/CUDA"
        elif ex.requires_cuda_warp:
            hw = "Ready (CUDA/Warp)"
        elif ex.hardware_note:
            hw = "Ready (backend notes)"
        else:
            hw = "Ready"
        n_bundles = len(discover_results(ex, REPO_ROOT))
        rows.append(
            {
                "Panel": ex.panel,
                "Example": ex.title,
                "Category": ex.category,
                "Primary Script": ex.script,
                "Hardware": hw,
                "Result Folders": n_bundles,
            }
        )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.markdown("#### Quick Jump")
    examples = get_examples()
    cols = st.columns(4)
    for idx, ex in enumerate(examples):
        with cols[idx % 4]:
            st.button(
                f"{ex.panel} {ex.title}",
                key=f"jump__{ex.id}",
                use_container_width=True,
                on_click=_select_example_callback,
                args=(ex.id,),
            )


def _render_readme_tab(ex: ExampleSpec) -> None:
    readme_path = repo_path(REPO_ROOT, ex.readme)
    if readme_path is None or not readme_path.exists():
        st.info("No standalone `README.md` is registered for this example.")
        st.markdown(ex.description)
        return
    st.markdown(readme_path.read_text(encoding="utf-8", errors="replace"))


def main() -> None:
    _init_state()
    env = _cached_env()
    ex = _render_sidebar(env)

    st.title(f"{ex.panel} {ex.title}")
    meta_cols = st.columns([2, 4])
    meta_cols[0].caption(f"**Category:** {ex.category} · **ID:** `{ex.id}`")
    meta_cols[1].caption(f"**Primary script:** `{ex.script}`")
    st.write(ex.description)

    if ex.hardware_note:
        if ex.requires_cuda_warp and not env.warp_available:
            msg = f"{ex.hardware_note} ({env.warp_status})" if env.warp_status else ex.hardware_note
            st.warning(msg)
        elif ex.requires_cuda_warp and env.warp_status:
            st.info(f"{ex.hardware_note} Detected: `{env.warp_status}`.")
        else:
            st.info(ex.hardware_note)

    tab_run, tab_results, tab_catalog, tab_readme = st.tabs(
        ["Run & Configure", "Results & Media", "All Examples (Catalog)", "README"]
    )
    with tab_run:
        _render_run_tab(ex, env)
    with tab_results:
        _render_results_tab(ex)
    with tab_catalog:
        _render_catalog_tab(env)
    with tab_readme:
        _render_readme_tab(ex)


if __name__ == "__main__":
    main()
