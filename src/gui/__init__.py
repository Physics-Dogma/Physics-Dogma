"""Streamlit GUI support package for the Physics Dogma simulator."""

from .catalog import (
    ExampleSpec,
    ParamSpec,
    VariantSpec,
    get_categories,
    get_example,
    get_examples,
    resolve_script,
)
from .results import (
    ResultBundle,
    discover_results,
    extract_kpis,
    load_npz_series,
)
from .runner import (
    EnvInfo,
    SimRun,
    build_command,
    detect_environment,
)

__all__ = [
    "EnvInfo",
    "ExampleSpec",
    "ParamSpec",
    "ResultBundle",
    "SimRun",
    "VariantSpec",
    "build_command",
    "detect_environment",
    "discover_results",
    "extract_kpis",
    "get_categories",
    "get_example",
    "get_examples",
    "load_npz_series",
    "resolve_script",
]
