from __future__ import annotations

"""Task-IL realized dynamics logging at the key mechanism settings."""

from dataclasses import replace
from typing import Dict, List

from continual_geometry.runners.task_il import run_one as _base_run_one
from continual_geometry.presets import RunSpec, SEEDS_MAIN
from continual_geometry.supplementary import make_runs

DATASET_BUDGETS = {
    "SplitCIFAR100": [1000],
    "SplitTinyImageNet": [2000],
}
METHODS = ["spr", "geo", "geo_rsgd", "cosine_er"]
CSV_NAME = "task_il_realized_dynamics.csv"

_BASE_RUNS: List[RunSpec] = make_runs(
    dataset_budgets=DATASET_BUDGETS,
    task_type="taskIL",
    methods=METHODS,
    seeds=SEEDS_MAIN,
    suffix="realdyn",
    notes="Task-IL realized head-update dynamics logging at the main mechanism settings.",
)
RUNS: List[RunSpec] = []
for spec in _BASE_RUNS:
    cfg = dict(spec.method_cfg)
    cfg["comparison_family"] = "realized_dynamics_logging"
    cfg["log_realized_dynamics"] = True
    RUNS.append(replace(spec, run_name=spec.run_name, method_cfg=cfg))


def run_one(spec: RunSpec) -> Dict:
    return _base_run_one(spec, csv_name=CSV_NAME)


def run_all(runs: List[RunSpec] | None = None) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]


if __name__ == "__main__":
    run_all()
