from __future__ import annotations

from typing import Dict, List

from continual_geometry.presets import RunSpec, build_taskil_broader_baseline_runs
from continual_geometry.runners.task_il import run_one as _base_run_one

RUNS: List[RunSpec] = build_taskil_broader_baseline_runs()
CSV_NAME = "task_il_broader_baselines.csv"


def run_one(spec: RunSpec) -> Dict:
    return _base_run_one(spec, csv_name=CSV_NAME)


def run_all(runs: List[RunSpec] | None = None) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]
