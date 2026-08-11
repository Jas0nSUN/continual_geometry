from __future__ import annotations

"""Frozen full-grid ER-ACE head-composition resweep after tuning."""

from typing import Dict, List

from continual_geometry.presets import RunSpec, build_classil_head_erace_composition_tuned_resweep_runs
from continual_geometry.runners.class_il import run_one as _classil_run_one

RUNS: List[RunSpec] = build_classil_head_erace_composition_tuned_resweep_runs()
CSV_NAME = "class_il_head_erace_composition_tuned_resweep.csv"


def run_one(spec: RunSpec, csv_name: str = CSV_NAME) -> Dict:
    return _classil_run_one(spec, csv_name=csv_name)
