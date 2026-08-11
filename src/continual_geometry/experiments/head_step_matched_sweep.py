from __future__ import annotations

"""Task-IL head-LR sweep with realized-step logging for post-hoc step matching."""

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
HEAD_LR_MULTS = [0.5, 1.0, 2.0, 4.0]
CSV_NAME = "task_il_head_step_matched_sweep.csv"

_BASE_RUNS: List[RunSpec] = make_runs(
    dataset_budgets=DATASET_BUDGETS,
    task_type="taskIL",
    methods=METHODS,
    seeds=SEEDS_MAIN,
    suffix="stepmatch",
    notes="Task-IL head-LR sweep with realized angular-step logging for post-hoc matched comparisons.",
)
RUNS: List[RunSpec] = []
for spec in _BASE_RUNS:
    for head_lr_mult in HEAD_LR_MULTS:
        cfg = dict(spec.method_cfg)
        cfg["head_lr_mult"] = float(head_lr_mult)
        cfg["head_lr_sweep"] = float(head_lr_mult)
        cfg["comparison_family"] = "head_step_matched_sweep"
        tag = str(head_lr_mult).replace('.', 'p')
        RUNS.append(replace(spec, run_name=f"{spec.run_name}_hlr{tag}", method_cfg=cfg))


def run_one(spec: RunSpec) -> Dict:
    return _base_run_one(spec, csv_name=CSV_NAME)


def run_all(runs: List[RunSpec] | None = None) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]


if __name__ == "__main__":
    run_all()
