from __future__ import annotations

from typing import Dict, List

from continual_geometry.presets import RunSpec, build_classil_mechanism_compare_runs
from continual_geometry.runners.class_il import run_one as _base_run_one

RUNS: List[RunSpec] = build_classil_mechanism_compare_runs()
CSV_NAME = "class_il_mechanism_compare.csv"


def run_one(spec: RunSpec) -> Dict:
    return _base_run_one(spec, csv_name=CSV_NAME)


def run_all(runs: List[RunSpec] | None = None) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]
