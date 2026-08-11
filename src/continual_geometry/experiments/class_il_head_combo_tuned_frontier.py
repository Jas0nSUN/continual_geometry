from __future__ import annotations

"""Combined 3.1+3.2 frozen full-grid resweep after head-composition tuning."""

from typing import Dict, List

from continual_geometry.presets import RunSpec, build_classil_head_combo_tuned_frontier_runs
from continual_geometry.runners.class_il import run_one as _classil_run_one

RUNS: List[RunSpec] = build_classil_head_combo_tuned_frontier_runs()
CSV_NAME = "class_il_head_combo_tuned_frontier.csv"


def run_one(spec: RunSpec, csv_name: str = CSV_NAME) -> Dict:
    return _classil_run_one(spec, csv_name=csv_name)
