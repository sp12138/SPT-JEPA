"""Workspace-relative inputs and outputs for the registered experiment."""

import os
from pathlib import Path

ROOT = Path(
    os.environ.get("SPT_WORKSPACE", Path(__file__).resolve().parents[2])
).resolve()
STUDY = ROOT / "runs" / "geometry_paper_compare"
