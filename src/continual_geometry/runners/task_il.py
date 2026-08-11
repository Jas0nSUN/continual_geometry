from __future__ import annotations

"""Task-IL main experiment runner."""

import time
from typing import Dict, List

import torch

from continual_geometry.core import (
    append_row_to_csv_locked,
    build_benchmark,
    build_logger,
    apply_model_train_overrides,
    build_optimizer,
    build_probe_dataset,
    build_scheduler,
    build_task_classes_map,
    count_trainable_parameters,
    eval_model_task_il,
    get_avalanche_version,
    get_device,
    infer_num_classes,
    maybe_scheduler_step,
    prepare_benchmark_data,
    save_run_json,
    set_seed,
    summarize_accuracy_matrix,
    write_runtime_manifest,
)
from continual_geometry.metrics import compute_geometry_stats
from continual_geometry.models import build_model
from continual_geometry.presets import RunSpec, build_main_taskil_runs
from continual_geometry.strategies import build_taskil_strategy

RUNS: List[RunSpec] = build_main_taskil_runs()
CSV_NAME = "task_il_runs.csv"


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _mean_history(history: List[Dict], key: str) -> float:
    vals = [float(h[key]) for h in history if key in h and h[key] is not None]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def run_one(spec: RunSpec, csv_name: str = CSV_NAME) -> Dict:
    logger = build_logger(spec.run_name)
    logger.info(f"Starting Task-IL run: {spec.run_name}")

    write_runtime_manifest()
    prepare_benchmark_data(spec.benchmark)
    set_seed(spec.seed)
    device = get_device(spec.gpu_id)
    benchmark = build_benchmark(spec.benchmark, seed=spec.seed, allow_download=False)
    task_classes_map = build_task_classes_map(benchmark)
    n_classes = infer_num_classes(benchmark)

    model = build_model(spec.method, spec.backbone_name, spec.feature_dim, n_classes, spec.method_cfg, benchmark_cfg=spec.benchmark).to(device)
    apply_model_train_overrides(model, spec.method_cfg)
    optimizer = build_optimizer(model, spec.train_cfg, method_cfg=spec.method_cfg)
    scheduler = build_scheduler(optimizer, spec.train_cfg)
    strategy, strategy_ctor_kwargs, dropped_kwargs = build_taskil_strategy(spec, model, optimizer, device, task_classes_map)

    probe_dataset = build_probe_dataset(benchmark.test_stream, probe_per_class=int(spec.method_cfg.get("probe_per_class", 8)))

    acc_matrix = [[0.0 for _ in range(spec.benchmark.n_experiences)] for _ in range(spec.benchmark.n_experiences)]
    immediate_acc = [0.0 for _ in range(spec.benchmark.n_experiences)]
    geometry_history: List[Dict] = []
    dynamics_history: List[Dict] = []
    total_train_time = 0.0
    total_train_experiences = 0
    ref_probe_embeddings = None
    ref_prototypes = None

    for t, exp in enumerate(benchmark.train_stream):
        total_train_experiences += 1
        _sync(device)
        t0 = time.perf_counter()
        strategy.train(exp, num_workers=int(spec.train_cfg.num_workers))
        _sync(device)
        t1 = time.perf_counter()
        total_train_time += (t1 - t0)
        maybe_scheduler_step(scheduler)

        step_diag = {}
        if hasattr(strategy.model, "pop_step_diagnostics_summary_"):
            try:
                step_diag = dict(strategy.model.pop_step_diagnostics_summary_())
            except Exception:
                step_diag = {}
        if step_diag:
            dynamics_history.append({"experience": t + 1, **step_diag})

        for k in range(t + 1):
            tk = int(getattr(benchmark.train_stream[k], "task_label", k))
            acc, _, _ = eval_model_task_il(strategy.model, benchmark.test_stream[k].dataset, task_id=tk, task_classes_map=task_classes_map, device=device, batch_size=int(spec.train_cfg.eval_mb_size), num_workers=int(spec.train_cfg.num_workers))
            acc_matrix[t][k] = acc
        immediate_acc[t] = acc_matrix[t][t]

        cur_geom = compute_geometry_stats(
            strategy.model,
            probe_dataset,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=0,
            reference_embeddings=ref_probe_embeddings,
            reference_prototypes=ref_prototypes,
            max_samples=int(spec.method_cfg.get("max_geometry_samples", 4096)),
        )
        if ref_probe_embeddings is None:
            from continual_geometry.metrics import _encode_dataset
            ref_probe_embeddings, _ = _encode_dataset(strategy.model, probe_dataset, device=device, batch_size=int(spec.train_cfg.eval_mb_size), num_workers=0, max_samples=int(spec.method_cfg.get("max_geometry_samples", 4096)))
            ref_prototypes = strategy.model.classifier_geometry().directions.detach()
            cur_geom.feature_drift = 0.0
            cur_geom.prototype_drift = 0.0
        geometry_history.append({
            "experience": t + 1,
            "pos_align": cur_geom.pos_align,
            "neg_align": cur_geom.neg_align,
            "margin": cur_geom.margin,
            "tracking_error_l2": cur_geom.tracking_error_l2,
            "tracking_error_angle_deg": cur_geom.tracking_error_angle_deg,
            "feature_drift": cur_geom.feature_drift,
            "prototype_drift": cur_geom.prototype_drift,
        })
        dyn_msg = ""
        if step_diag:
            dyn_msg = (
                f" ang_step={step_diag.get('mean_realized_angular_step_deg', float('nan')):.4f}"
                f" align={step_diag.get('mean_update_grad_alignment', float('nan')):.4f}"
                f" amp={step_diag.get('mean_amplification_ratio', float('nan')):.4f}"
            )
        logger.info(f"exp={t+1}/{spec.benchmark.n_experiences} acc_now={immediate_acc[t]:.4f} margin={cur_geom.margin:.4f} drift={cur_geom.feature_drift:.4f}{dyn_msg}")

    final_eval_total_ms = 0.0
    for k in range(spec.benchmark.n_experiences):
        tk = int(getattr(benchmark.train_stream[k], "task_label", k))
        _, avg_ms, steps = eval_model_task_il(strategy.model, benchmark.test_stream[k].dataset, task_id=tk, task_classes_map=task_classes_map, device=device, batch_size=int(spec.train_cfg.eval_mb_size), num_workers=int(spec.train_cfg.num_workers))
        final_eval_total_ms += avg_ms * steps

    final_geom = geometry_history[-1] if geometry_history else {}
    final_dyn = dynamics_history[-1] if dynamics_history else {}
    row = {
        "run_name": spec.run_name,
        "dataset": spec.benchmark.dataset_name,
        "task_type": spec.benchmark.task_type,
        "method": spec.method,
        "seed": spec.seed,
        "gpu_id": spec.gpu_id,
        "n_experiences": spec.benchmark.n_experiences,
        "feature_dim": spec.feature_dim,
        "backbone_name": spec.backbone_name,
        "n_params": count_trainable_parameters(strategy.model),
        "avalanche_version": get_avalanche_version(),
        "protocol_backend": "avalanche",
        "benchmark_backend": "avalanche.benchmarks.classic",
        "training_backend": "avalanche.training",
        "strategy_ctor_cfg": str(strategy_ctor_kwargs),
        "dropped_ctor_cfg": str(dropped_kwargs),
        "train_total_experiences": total_train_experiences,
        "train_total_time_s": total_train_time,
        "avg_train_exp_ms": 1000.0 * total_train_time / max(total_train_experiences, 1),
        "final_eval_total_experiences": spec.benchmark.n_experiences,
        "final_eval_total_time_s": final_eval_total_ms / 1000.0,
        "final_eval_avg_exp_ms": final_eval_total_ms / max(spec.benchmark.n_experiences, 1),
        "optimizer_name": spec.train_cfg.optimizer.name,
        "lr": spec.train_cfg.optimizer.lr,
        "weight_decay": spec.train_cfg.optimizer.weight_decay,
        "epochs_per_exp": spec.train_cfg.epochs_per_exp,
        "train_mb_size": spec.train_cfg.train_mb_size,
        "eval_mb_size": spec.train_cfg.eval_mb_size,
        **spec.method_cfg,
        **summarize_accuracy_matrix(acc_matrix, spec.benchmark.n_experiences),
        **{f"final_{k}": v for k, v in final_geom.items() if k != "experience"},
        **{f"final_dyn_{k}": v for k, v in final_dyn.items() if k != "experience"},
    }
    row["mean_immediate_acc"] = sum(immediate_acc) / len(immediate_acc)
    row["mean_retention_gap"] = row["mean_immediate_acc"] - row["mean_final_acc"]
    if dynamics_history:
        for metric in [
            "step_count",
            "mean_realized_tangent_step_l2",
            "mean_realized_angular_step_deg",
            "mean_tangent_grad_norm",
            "mean_update_grad_alignment",
            "mean_amplification_ratio",
            "mean_head_lr",
        ]:
            row[f"run_{metric}"] = _mean_history(dynamics_history, metric)
    for i, v in enumerate(immediate_acc):
        row[f"exp{i+1}_immediate"] = v
    for hist in geometry_history:
        i = int(hist["experience"])
        for k, v in hist.items():
            if k != "experience":
                row[f"exp{i}_{k}"] = v
    for hist in dynamics_history:
        i = int(hist["experience"])
        for k, v in hist.items():
            if k != "experience":
                row[f"exp{i}_dyn_{k}"] = v
    csv_path = append_row_to_csv_locked(csv_name, row)
    save_run_json(spec, row, strategy_ctor_kwargs, dropped_kwargs)
    logger.info(f"Saved -> {csv_path}")
    return row


def run_all(runs: List[RunSpec] | None = None, csv_name: str = CSV_NAME) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec, csv_name=csv_name) for spec in selected]


if __name__ == "__main__":
    run_all()
