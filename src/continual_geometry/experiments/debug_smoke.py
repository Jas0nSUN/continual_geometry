from __future__ import annotations

"""Cross-suite smoke test that touches every paper-facing experiment family.

This suite builds one reduced run per experiment family. When Avalanche is installed,
it can execute those tiny runs. Otherwise it falls back to a dry-run import/spec check
and still writes JSON/CSV outputs so routing errors surface early.
"""

import importlib
import importlib.util
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

from continual_geometry.core import append_row_to_csv_locked, atomic_write_json
from continual_geometry.presets import RESULTS_JSON_ROOT, RunSpec, SchedulerCfg, ensure_output_dirs

CSV_NAME = "debug_smoke.csv"

TARGETS: Dict[str, Tuple[str, str, str]] = {
    "task_il_main": ("continual_geometry.runners.task_il", "RUNS", "run_one"),
    "class_il_main": ("continual_geometry.runners.class_il", "RUNS", "run_one"),
    "class_il_posthoc_calibration": ("continual_geometry.experiments.class_il_posthoc_calibration", "RUNS", "run_one"),
    "class_il_head_erace_ece_gap": ("continual_geometry.experiments.class_il_head_erace_ece_gap", "RUNS", "run_one"),
    "head_step_matched_sweep": ("continual_geometry.experiments.head_step_matched_sweep", "RUNS", "run_one"),
    "optimizer_fairness_matrix": ("continual_geometry.experiments.optimizer_fairness_matrix", "RUNS", "run_one"),
    "representation_coupling_ladder": ("continual_geometry.experiments.representation_coupling_ladder", "RUNS", "run_one"),
    "realized_dynamics_logging": ("continual_geometry.experiments.realized_dynamics_logging", "RUNS", "run_one"),
    "class_il_vfs_ablations": ("continual_geometry.experiments.class_il_vfs_ablations", "RUNS", "run_one"),
}


@dataclass(frozen=True)
class SmokeSpec:
    run_name: str
    gpu_id: int
    suite_name: str
    method: str
    benchmark_name: str
    benchmark: Any
    inner_spec: RunSpec


def _avalanche_available() -> bool:
    return importlib.util.find_spec("avalanche") is not None


def _execute_mode() -> str:
    mode = os.getenv("CG_SMOKE_EXECUTE", "auto").strip().lower()
    if mode in {"1", "true", "yes", "on", "execute"}:
        return "execute"
    if mode in {"0", "false", "no", "off", "dry", "dryrun", "preview"}:
        return "dry"
    return "execute" if _avalanche_available() else "dry"


def _load_target_objects(suite_name: str):
    module_name, runs_attr, runner_attr = TARGETS[suite_name]
    mod = importlib.import_module(module_name)
    runs = list(getattr(mod, runs_attr))
    runner = getattr(mod, runner_attr)
    return module_name, runs, runner


def _shrink_spec(spec: RunSpec, suite_name: str) -> RunSpec:
    method_cfg = dict(spec.method_cfg)
    if "mem_size" in method_cfg and method_cfg["mem_size"] is not None:
        method_cfg["mem_size"] = min(int(method_cfg["mem_size"]), 200)
    if "replay_batch_size" in method_cfg and method_cfg["replay_batch_size"] is not None:
        method_cfg["replay_batch_size"] = min(int(method_cfg["replay_batch_size"]), 16)
    elif "replay_batch_size" in method_cfg:
        method_cfg["replay_batch_size"] = 16
    if "batch_size_mem" in method_cfg and method_cfg["batch_size_mem"] is not None:
        method_cfg["batch_size_mem"] = min(int(method_cfg["batch_size_mem"]), 16)
    small_train = replace(
        spec.train_cfg,
        epochs_per_exp=1,
        train_mb_size=min(int(spec.train_cfg.train_mb_size), 16),
        eval_mb_size=min(int(spec.train_cfg.eval_mb_size), 32),
        num_workers=0,
        scheduler=SchedulerCfg(name="none"),
    )
    if suite_name == "class_il_posthoc_calibration":
        method_cfg.setdefault("posthoc_calibration_debug", True)
    method_cfg["smoke_test"] = True
    method_cfg["smoke_suite_name"] = suite_name
    inner_name = f"smoke_{suite_name}__{spec.run_name}"
    return replace(
        spec,
        run_name=inner_name,
        gpu_id=0,
        seed=0,
        train_cfg=small_train,
        method_cfg=method_cfg,
        notes=(spec.notes + " [smoke]").strip(),
    )


def build_smoke_runs() -> List[SmokeSpec]:
    out: List[SmokeSpec] = []
    for suite_name in TARGETS:
        _module_name, runs, _runner = _load_target_objects(suite_name)
        if not runs:
            continue
        inner = _shrink_spec(runs[0], suite_name)
        out.append(
            SmokeSpec(
                run_name=f"debug__{suite_name}",
                gpu_id=0,
                suite_name=suite_name,
                method=str(getattr(inner, "method", "")),
                benchmark_name=str(getattr(getattr(inner, "benchmark", None), "dataset_name", "")),
                benchmark=getattr(inner, "benchmark", None),
                inner_spec=inner,
            )
        )
    return out


RUNS: List[SmokeSpec] = build_smoke_runs()


def _save_wrapper_row(spec: SmokeSpec, row: Dict[str, Any]) -> None:
    ensure_output_dirs()
    append_row_to_csv_locked(CSV_NAME, row)
    atomic_write_json(RESULTS_JSON_ROOT / f"{spec.run_name}.json", {"row": row})


def run_one(spec: SmokeSpec) -> Dict[str, Any]:
    ensure_output_dirs()
    mode = _execute_mode()
    module_name, _runs, runner = _load_target_objects(spec.suite_name)
    row: Dict[str, Any] = {
        "run_name": spec.run_name,
        "suite_name": spec.suite_name,
        "target_module": module_name,
        "target_run_name": spec.inner_spec.run_name,
        "dataset": spec.benchmark_name,
        "method": spec.method,
        "mode": mode,
        "status": "pending",
        "avalanche_available": _avalanche_available(),
        "epochs_per_exp": int(spec.inner_spec.train_cfg.epochs_per_exp),
        "train_mb_size": int(spec.inner_spec.train_cfg.train_mb_size),
        "eval_mb_size": int(spec.inner_spec.train_cfg.eval_mb_size),
        "seed": int(spec.inner_spec.seed),
    }
    try:
        if mode == "execute":
            runner(spec.inner_spec)
            row["status"] = "executed"
        else:
            row["status"] = "dry_run_import_ok"
        row["ok"] = True
    except Exception as e:
        row["ok"] = False
        row["status"] = "failed"
        row["error_type"] = type(e).__name__
        row["error"] = str(e)
    _save_wrapper_row(spec, row)
    return row


def run_all(runs: List[SmokeSpec] | None = None) -> List[Dict[str, Any]]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]


if __name__ == "__main__":
    run_all()
