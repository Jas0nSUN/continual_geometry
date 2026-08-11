from __future__ import annotations

"""Combined Section 3.1+3.2 suite: ER-ACE and DER++ crossed with controlled heads."""

from typing import Dict, List

from continual_geometry.presets import RunSpec, build_classil_head_combo_frontier_runs
from continual_geometry.runners.class_il import run_one as _classil_run_one

RUNS: List[RunSpec] = build_classil_head_combo_frontier_runs()
CSV_NAME = "class_il_head_combo_frontier.csv"


def run_one(spec: RunSpec, csv_name: str = CSV_NAME) -> Dict:
    return _classil_run_one(spec, csv_name=csv_name)
