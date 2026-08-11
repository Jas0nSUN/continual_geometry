#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from continual_geometry.presets import (
    build_classil_head_erace_composition_runs,
    build_classil_head_erace_ece_gap_runs,
    build_classil_head_derpp_composition_runs,
    build_classil_head_der_composition_runs,
    build_classil_head_combo_frontier_runs,
    build_classil_head_erace_composition_tuning_runs,
    build_classil_head_derpp_composition_tuning_runs,
    build_classil_head_combo_tuning_runs,
    build_classil_head_erace_composition_tuned_resweep_runs,
    build_classil_head_derpp_composition_tuned_resweep_runs,
    build_classil_head_combo_tuned_frontier_runs,
)

BUILDERS = {
    "class_il_head_erace_composition": build_classil_head_erace_composition_runs,
    "class_il_head_erace_ece_gap": build_classil_head_erace_ece_gap_runs,
    "class_il_head_derpp_composition": build_classil_head_derpp_composition_runs,
    "class_il_head_der_composition": build_classil_head_der_composition_runs,
    "class_il_head_combo_frontier": build_classil_head_combo_frontier_runs,
    "class_il_head_erace_composition_tuning": build_classil_head_erace_composition_tuning_runs,
    "class_il_head_derpp_composition_tuning": build_classil_head_derpp_composition_tuning_runs,
    "class_il_head_combo_tuning": build_classil_head_combo_tuning_runs,
    "class_il_head_erace_composition_tuned_resweep": build_classil_head_erace_composition_tuned_resweep_runs,
    "class_il_head_derpp_composition_tuned_resweep": build_classil_head_derpp_composition_tuned_resweep_runs,
    "class_il_head_combo_tuned_frontier": build_classil_head_combo_tuned_frontier_runs,
}


def _split_csv(v: str) -> set[str]:
    return {x.strip() for x in v.split(",") if x.strip()}


def main() -> int:
    ap = argparse.ArgumentParser(description="List planned head-composition suite specs without importing training code.")
    ap.add_argument("--suite", choices=sorted(BUILDERS), default="class_il_head_combo_frontier")
    ap.add_argument("--datasets", default="", help="Optional comma-separated dataset filter, e.g. SplitCIFAR100")
    ap.add_argument("--methods", default="", help="Optional comma-separated method filter, e.g. erace_spr,derpp_spr")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--csv-out", type=Path)
    args = ap.parse_args()

    runs = BUILDERS[args.suite]()
    datasets = _split_csv(args.datasets)
    methods = _split_csv(args.methods)
    if datasets:
        runs = [r for r in runs if r.benchmark.dataset_name in datasets]
    if methods:
        runs = [r for r in runs if r.method in methods]

    rows = []
    for r in runs:
        rows.append({
            "run_name": r.run_name,
            "dataset": r.benchmark.dataset_name,
            "task_type": r.benchmark.task_type,
            "method": r.method,
            "seed": r.seed,
            "memory": r.method_cfg.get("mem_size"),
            "strategy_family": r.method_cfg.get("strategy_family", r.method),
            "head_family_method": r.method_cfg.get("head_family_method", r.method),
            "backbone": r.backbone_name,
            "epochs_per_exp": r.train_cfg.epochs_per_exp,
            "train_mb_size": r.train_cfg.train_mb_size,
            "batch_size_mem": r.method_cfg.get("batch_size_mem"),
            "alpha": r.method_cfg.get("alpha"),
            "beta": r.method_cfg.get("beta"),
            "tau": r.method_cfg.get("tau"),
            "head_lr_mult": r.method_cfg.get("head_lr_mult"),
            "log_ece_old_new_gap": r.method_cfg.get("log_ece_old_new_gap"),
            "scorefield_logging_enabled": r.method_cfg.get("scorefield_logging_enabled"),
            "composition_tuning_stage": r.method_cfg.get("composition_tuning_stage"),
            "composition_tuning_index": r.method_cfg.get("composition_tuning_index"),
            "composition_tuning_family": r.method_cfg.get("composition_tuning_family"),
        })

    print(f"suite={args.suite} n_runs={len(rows)}")
    print("by_dataset=", dict(Counter(x["dataset"] for x in rows)))
    print("by_method=", dict(Counter(x["method"] for x in rows)))
    for row in rows[: max(args.limit, 0)]:
        print(json.dumps(row, ensure_ascii=False, sort_keys=True))

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.csv_out:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
            if rows:
                writer.writeheader()
                writer.writerows(rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
