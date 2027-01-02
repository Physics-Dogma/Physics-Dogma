"""Discovery and loading of simulation results, media, KPIs, and time-series arrays."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from .catalog import ExampleSpec


@dataclass
class ResultBundle:
    """Artifacts discovered inside a single result directory."""

    root: Path
    label: str
    videos: list[Path] = field(default_factory=list)
    images: list[Path] = field(default_factory=list)
    markdowns: list[Path] = field(default_factory=list)
    jsons: list[Path] = field(default_factory=list)
    csvs: list[Path] = field(default_factory=list)
    npzs: list[Path] = field(default_factory=list)
    mtime: float = 0.0

    @property
    def total_files(self) -> int:
        return (
            len(self.videos)
            + len(self.images)
            + len(self.markdowns)
            + len(self.jsons)
            + len(self.csvs)
            + len(self.npzs)
        )


def _is_relevant_file(path: Path, example_root_dir: Path) -> bool:
    if path.name.startswith("."):
        return False
    # Ignore example README.md when scanning an example folder directly
    if path.name.lower() == "readme.md" and path.parent.resolve() == example_root_dir.resolve():
        return False
    # Skip huge intermediate frame caches
    if "states" in path.parts:
        return False
    return True


def _add_file(bundle: ResultBundle, path: Path) -> None:
    ext = path.suffix.lower()
    if ext == ".mp4":
        bundle.videos.append(path)
    elif ext in (".png", ".jpg", ".jpeg", ".webp"):
        bundle.images.append(path)
    elif ext == ".md":
        bundle.markdowns.append(path)
    elif ext == ".json":
        bundle.jsons.append(path)
    elif ext == ".csv":
        bundle.csvs.append(path)
    elif ext == ".npz":
        bundle.npzs.append(path)
    else:
        return
    try:
        bundle.mtime = max(bundle.mtime, path.stat().st_mtime)
    except OSError:
        pass


def discover_results(
    example: ExampleSpec,
    repo_root: Path,
    extra_dirs: Iterable[Path] = (),
) -> list[ResultBundle]:
    """Scan configured result directories (plus any custom output dirs) and group artifacts."""
    search_roots: list[Path] = []
    seen_roots: set[Path] = set()
    for rel in example.results_dirs:
        p = (repo_root / rel).resolve()
        if p.exists() and p not in seen_roots:
            search_roots.append(p)
            seen_roots.add(p)
    for p in extra_dirs:
        resolved = p.resolve()
        if resolved.exists() and resolved not in seen_roots:
            search_roots.append(resolved)
            seen_roots.add(resolved)

    bundles: dict[Path, ResultBundle] = {}
    for root in search_roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            if not _is_relevant_file(path, root):
                continue
            ext = path.suffix.lower()
            if ext not in (".mp4", ".png", ".jpg", ".jpeg", ".webp", ".md", ".json", ".csv", ".npz"):
                continue
            folder = path.parent.resolve()
            if folder not in bundles:
                try:
                    label = str(folder.relative_to(repo_root.resolve()))
                except ValueError:
                    label = str(folder)
                bundles[folder] = ResultBundle(root=folder, label=label)
            _add_file(bundles[folder], path)

    return sorted(
        (b for b in bundles.values() if b.total_files > 0),
        key=lambda b: b.mtime,
        reverse=True,
    )


def _fmt_value(val: object) -> str:
    if isinstance(val, bool):
        return "Yes" if val else "No"
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        if abs(val) >= 1000 or (0 < abs(val) < 1e-2):
            return f"{val:.3g}"
        return f"{val:.3f}"
    if isinstance(val, list) and len(val) <= 6 and all(isinstance(x, (int, float)) for x in val):
        return ", ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in val)
    return str(val)


def extract_kpis(json_path: Path, max_items: int = 8) -> list[tuple[str, str]]:
    """Extract concise scalar/short-list KPIs from a summary JSON file."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(data, dict):
        return []

    kpis: list[tuple[str, str]] = []
    preferred_keys = (
        "status",
        "realtime_factor",
        "rtf",
        "sim_time_s",
        "wall_s",
        "elapsed_s",
        "e_impacts",
        "contact_time_ms",
        "flight_times_s_touch_to_touch",
        "n_particles",
        "particles",
        "backend",
        "solver",
    )

    used: set[str] = set()
    # Check both top-level and common nested summary sections (e.g. performance)
    candidates: list[tuple[str, object]] = []
    for k in preferred_keys:
        if k in data:
            candidates.append((k, data[k]))
            used.add(k)
    perf = data.get("performance")
    if isinstance(perf, dict):
        for k in ("realtime_factor", "wall_s", "sim_time_s", "steps_per_s"):
            if k in perf and k not in used:
                candidates.append((k, perf[k]))
                used.add(k)
    for k, v in data.items():
        if k not in used:
            candidates.append((k, v))

    for key, val in candidates:
        if len(kpis) >= max_items:
            break
        if isinstance(val, (bool, int, float)) or (isinstance(val, str) and len(val) <= 32):
            kpis.append((key.replace("_", " "), _fmt_value(val)))
        elif isinstance(val, list) and 0 < len(val) <= 5 and all(isinstance(x, (int, float)) for x in val):
            kpis.append((key.replace("_", " "), _fmt_value(val)))

    return kpis


def load_npz_series(npz_path: Path) -> tuple[str | None, dict[str, np.ndarray]]:
    """Load 1D numeric series (and split narrow 2D arrays like ``force (N, 3)``) from an ``.npz``."""
    series: dict[str, np.ndarray] = {}
    time_key: str | None = None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            for key in data.files:
                arr = np.asarray(data[key])
                if not np.issubdtype(arr.dtype, np.number) or arr.size == 0:
                    continue
                if arr.ndim == 1 and arr.shape[0] >= 2:
                    series[key] = arr.astype(float, copy=False)
                elif arr.ndim == 2 and arr.shape[0] >= 2 and 1 <= arr.shape[1] <= 4:
                    labels = ("x", "y", "z", "w")
                    for idx in range(arr.shape[1]):
                        suffix = labels[idx] if arr.shape[1] <= 3 else str(idx)
                        series[f"{key}_{suffix}"] = arr[:, idx].astype(float, copy=False)
    except Exception:
        return None, {}

    for candidate in ("t", "time", "t_s", "times"):
        if candidate in series:
            time_key = candidate
            break
    return time_key, series
