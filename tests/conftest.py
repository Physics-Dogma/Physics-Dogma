"""Pytest configuration: make ``src`` importable without installing the package."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# MPM / LBM tests run on an explicit backend: the C++ CPU engine unless a test selects another one
# (tests/test_mpm.py, tests/test_lbm.py repeat their checks on every available backend) or the caller
# sets SIM_BACKEND (e.g. SIM_BACKEND=warp to run the example tests on the GPU).
os.environ.setdefault("SIM_BACKEND", "cpu")


def pytest_addoption(parser):
    parser.addoption("--runslow", action="store_true", default=False, help="also run tests marked slow")


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running test (run with --runslow)")


def pytest_collection_modifyitems(config, items):
    if config.getoption("--runslow"):
        return
    import pytest

    skip = pytest.mark.skip(reason="slow test, use --runslow")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)
