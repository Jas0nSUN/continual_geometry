from __future__ import annotations

"""Class-IL VFS-SPR++ component ablation (kept under the historical suite name)."""

from typing import Dict, List

from continual_geometry.presets import RunSpec, build_classil_component_ablation_runs
from continual_geometry.runners.class_il import run_one as _base_run_one

RUNS: List[RunSpec] = build_classil_component_ablation_runs()
CSV_NAME = "class_il_vfs_component_ablation.csv"


def run_one(spec: RunSpec) -> Dict:
    return _base_run_one(spec, csv_name=CSV_NAME)


def run_all(runs: List[RunSpec] | None = None) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]
