from __future__ import annotations

"""Task-IL optimizer fairness matrix for head-state effects."""

from dataclasses import replace
from typing import Dict, List

from continual_geometry.runners.task_il import run_one as _base_run_one
from continual_geometry.presets import RunSpec, SEEDS_MAIN
from continual_geometry.supplementary import make_runs

DATASET_BUDGETS = {
    "SplitCIFAR100": [1000],
    "SplitTinyImageNet": [2000],
}
METHODS = ["spr", "geo", "geo_rsgd"]
HEAD_STATE_VARIANTS = {
    "default": {},
    "mom0": {"head_momentum": 0.0, "head_nesterov": False},
    "wd0": {"head_weight_decay": 0.0},
    "clean": {"head_momentum": 0.0, "head_nesterov": False, "head_weight_decay": 0.0},
}
CSV_NAME = "task_il_optimizer_fairness_matrix.csv"

_BASE_RUNS: List[RunSpec] = make_runs(
    dataset_budgets=DATASET_BUDGETS,
    task_type="taskIL",
    methods=METHODS,
    seeds=SEEDS_MAIN,
    suffix="optfair",
    notes="Task-IL optimizer fairness matrix over head momentum/weight decay.",
)
RUNS: List[RunSpec] = []
for spec in _BASE_RUNS:
    for variant_name, override in HEAD_STATE_VARIANTS.items():
        cfg = dict(spec.method_cfg)
        cfg.update(override)
        cfg["optimizer_fairness_variant"] = variant_name
        cfg["comparison_family"] = "optimizer_fairness_matrix"
        RUNS.append(replace(spec, run_name=f"{spec.run_name}_{variant_name}", method_cfg=cfg))


def run_one(spec: RunSpec) -> Dict:
    return _base_run_one(spec, csv_name=CSV_NAME)


def run_all(runs: List[RunSpec] | None = None) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]


if __name__ == "__main__":
    run_all()
