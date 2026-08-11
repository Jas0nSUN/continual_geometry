from __future__ import annotations

"""Supplementary experiment: post-hoc temperature scaling and old-bias correction."""

import time
from dataclasses import replace
from typing import Dict, List

from continual_geometry.core import apply_model_train_overrides, build_logger, build_optimizer, build_scheduler
from continual_geometry.metrics import compute_geometry_stats
from continual_geometry.models import build_model
from continual_geometry.presets import RunSpec, SEEDS_MAIN
from continual_geometry.strategies import build_classil_strategy
from continual_geometry.supplementary import (
    base_train_loop_header,
    benchmark_setup,
    build_seen_probe_dataset,
    compute_angular_structure_stats,
    eval_classil_bias_metrics,
    eval_classil_dataset_accuracy_with_bias,
    make_runs,
    maybe_skip_completed,
    old_new_classes,
    per_experience_geometry_row,
    save_row,
    seen_test_datasets,
    select_best_old_bias,
    select_best_temperature,
    select_best_temperature_and_bias,
    sync_device,
)
from continual_geometry.core import summarize_accuracy_matrix

DATASET_BUDGETS = {"SplitCIFAR100": [500, 1000, 2000]}
METHODS = ["spr", "er", "er_ace", "derpp", "vfs_spr_pp"]
VARIANTS = ["raw", "temperature", "old_bias_fix", "temp_plus_bias"]
TEMP_GRID = [0.75, 1.0, 1.25, 1.5, 2.0]
BIAS_GRID = [-0.50, -0.25, 0.0, 0.25, 0.50]
CALIBRATION_PER_CLASS = 20
CSV_NAME = "class_il_posthoc_calibration.csv"

_BASE_RUNS: List[RunSpec] = make_runs(
    dataset_budgets=DATASET_BUDGETS,
    task_type="classIL",
    methods=METHODS,
    seeds=SEEDS_MAIN[:3],
    suffix="posthoc",
    notes="Class-IL post-hoc calibration variants.",
)
RUNS: List[RunSpec] = []
for spec in _BASE_RUNS:
    for variant in VARIANTS:
        cfg = dict(spec.method_cfg)
        cfg["posthoc_variant"] = variant
        cfg["temperature_grid"] = list(TEMP_GRID)
        cfg["bias_grid"] = list(BIAS_GRID)
        cfg["calibration_per_class"] = CALIBRATION_PER_CLASS
        RUNS.append(replace(spec, run_name=f"{spec.run_name}_{variant}", method_cfg=cfg))


def _calibration_subset(datasets, per_class: int):
    from continual_geometry.core import collect_dataset_indices_per_class
    import torch
    xs, ys, ts = [], [], []
    for ds in datasets:
        local = collect_dataset_indices_per_class(ds, max_per_class=per_class)
        for idxs in local.values():
            for idx in idxs:
                x, y, t = ds[idx]
                xs.append(x)
                ys.append(int(y))
                ts.append(int(t))
    if not xs:
        return torch.utils.data.TensorDataset(torch.empty(0), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    return torch.utils.data.TensorDataset(torch.stack(xs), torch.tensor(ys, dtype=torch.long), torch.tensor(ts, dtype=torch.long))


def run_one(spec: RunSpec) -> Dict:
    logger = build_logger(spec.run_name)
    if maybe_skip_completed(spec, logger):
        return {"run_name": spec.run_name, "skipped_existing_json": True}

    logger.info("Starting post-hoc calibration run: %s", spec.run_name)
    device, benchmark, n_classes = benchmark_setup(spec)

    model = build_model(spec.method, spec.backbone_name, spec.feature_dim, n_classes, spec.method_cfg, benchmark_cfg=spec.benchmark).to(device)
    apply_model_train_overrides(model, spec.method_cfg)
    optimizer = build_optimizer(model, spec.train_cfg, method_cfg=spec.method_cfg)
    scheduler = build_scheduler(optimizer, spec.train_cfg)
    strategy, strategy_ctor_kwargs, dropped_kwargs = build_classil_strategy(spec, model, optimizer, device)

    acc_matrix = [[0.0 for _ in range(spec.benchmark.n_experiences)] for _ in range(spec.benchmark.n_experiences)]
    immediate_acc = [0.0 for _ in range(spec.benchmark.n_experiences)]
    geometry_history: List[Dict] = []
    calib_history: List[Dict] = []
    angle_history: List[Dict] = []
    selected_biases: List[float] = []
    selected_temps: List[float] = []
    total_train_time = 0.0
    total_train_experiences = 0
    ref_probe_embeddings = None
    ref_prototypes = None

    variant = str(spec.method_cfg.get("posthoc_variant", "raw"))
    bias_grid = [float(v) for v in spec.method_cfg.get("bias_grid", BIAS_GRID)]
    temp_grid = [float(v) for v in spec.method_cfg.get("temperature_grid", TEMP_GRID)]
    per_class = int(spec.method_cfg.get("calibration_per_class", CALIBRATION_PER_CLASS))

    for t, exp in enumerate(benchmark.train_stream):
        total_train_experiences += 1
        sync_device(device)
        t0 = time.perf_counter()
        strategy.train(exp, num_workers=int(spec.train_cfg.num_workers))
        sync_device(device)
        t1 = time.perf_counter()
        total_train_time += (t1 - t0)
        if scheduler is not None:
            scheduler.step()

        seen_classes, old_classes, new_classes = old_new_classes(benchmark, t)
        seen_datasets = seen_test_datasets(benchmark, t)
        calib_ds = _calibration_subset(seen_datasets, per_class=per_class)
        best_bias = 0.0
        best_temp = 1.0
        if variant == "temperature":
            best_temp, _ = select_best_temperature(
                strategy.model, [calib_ds], seen_classes, old_classes, new_classes, device, int(spec.train_cfg.eval_mb_size), 0, temp_grid
            )
        elif variant == "old_bias_fix" and old_classes:
            best_bias, _ = select_best_old_bias(
                strategy.model, [calib_ds], seen_classes, old_classes, new_classes, device, int(spec.train_cfg.eval_mb_size), 0, bias_grid
            )
        elif variant == "temp_plus_bias" and old_classes:
            best_temp, best_bias, _ = select_best_temperature_and_bias(
                strategy.model, [calib_ds], seen_classes, old_classes, new_classes, device, int(spec.train_cfg.eval_mb_size), 0, temp_grid, bias_grid
            )
        selected_biases.append(float(best_bias))
        selected_temps.append(float(best_temp))

        calib_metrics = eval_classil_bias_metrics(
            strategy.model,
            seen_datasets,
            seen_classes,
            old_classes,
            new_classes,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=int(spec.train_cfg.num_workers),
            old_bias=float(best_bias),
            temperature=float(best_temp),
        )
        calib_metrics["selected_old_bias"] = float(best_bias)
        calib_metrics["selected_temperature"] = float(best_temp)
        calib_history.append({"experience": t + 1, **calib_metrics})

        immediate_acc[t], _, _ = eval_classil_dataset_accuracy_with_bias(
            strategy.model,
            benchmark.test_stream[t].dataset,
            seen_classes,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=int(spec.train_cfg.num_workers),
            old_classes=old_classes,
            old_bias=float(best_bias),
            temperature=float(best_temp),
        )
        for k in range(t + 1):
            old_k = sorted({int(c) for i in range(k) for c in benchmark.train_stream[i].classes_in_this_experience})
            acc_matrix[t][k], _, _ = eval_classil_dataset_accuracy_with_bias(
                strategy.model,
                benchmark.test_stream[k].dataset,
                seen_classes,
                device=device,
                batch_size=int(spec.train_cfg.eval_mb_size),
                num_workers=int(spec.train_cfg.num_workers),
                old_classes=old_k,
                old_bias=float(best_bias),
                temperature=float(best_temp),
            )

        seen_probe = build_seen_probe_dataset(benchmark, t, probe_per_class=int(spec.method_cfg.get("probe_per_class", 8)))
        cur_geom = compute_geometry_stats(
            strategy.model,
            seen_probe,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=0,
            reference_embeddings=ref_probe_embeddings,
            reference_prototypes=ref_prototypes,
            max_samples=int(spec.method_cfg.get("max_geometry_samples", 4096)),
        )
        if ref_probe_embeddings is None and len(seen_probe) > 0:
            from continual_geometry.metrics import _encode_dataset
            ref_probe_embeddings, _ = _encode_dataset(strategy.model, seen_probe, device=device, batch_size=int(spec.train_cfg.eval_mb_size), num_workers=0, max_samples=int(spec.method_cfg.get("max_geometry_samples", 4096)))
            ref_prototypes = strategy.model.classifier_geometry().directions.detach()
            cur_geom.feature_drift = 0.0
            cur_geom.prototype_drift = 0.0
        geometry_history.append({"experience": t + 1, "pos_align": cur_geom.pos_align, "neg_align": cur_geom.neg_align, "margin": cur_geom.margin, "tracking_error_l2": cur_geom.tracking_error_l2, "tracking_error_angle_deg": cur_geom.tracking_error_angle_deg, "feature_drift": cur_geom.feature_drift, "prototype_drift": cur_geom.prototype_drift})
        ang = compute_angular_structure_stats(strategy.model, seen_probe, device=device, batch_size=int(spec.train_cfg.eval_mb_size), num_workers=0, max_samples=int(spec.method_cfg.get("max_geometry_samples", 4096)))
        angle_history.append({"experience": t + 1, **ang})
        logger.info("exp=%d/%d variant=%s temp=%.2f bias=%.2f cba=%.4f ece=%.4f", t + 1, spec.benchmark.n_experiences, variant, best_temp, best_bias, calib_metrics["class_balanced_acc"], calib_metrics["ece"])

    final_eval_total_ms = 0.0
    final_bias = selected_biases[-1] if selected_biases else 0.0
    final_temp = selected_temps[-1] if selected_temps else 1.0
    seen_final = sorted({int(c) for i in range(spec.benchmark.n_experiences) for c in benchmark.train_stream[i].classes_in_this_experience})
    for k in range(spec.benchmark.n_experiences):
        old_k = sorted({int(c) for i in range(k) for c in benchmark.train_stream[i].classes_in_this_experience})
        _, avg_ms, steps = eval_classil_dataset_accuracy_with_bias(
            strategy.model,
            benchmark.test_stream[k].dataset,
            seen_final,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=int(spec.train_cfg.num_workers),
            old_classes=old_k,
            old_bias=float(final_bias),
            temperature=float(final_temp),
        )
        final_eval_total_ms += avg_ms * steps

    row = base_train_loop_header(spec, strategy, total_train_time, total_train_experiences, final_eval_total_ms, extra={"strategy_ctor_cfg": str(strategy_ctor_kwargs), "dropped_ctor_cfg": str(dropped_kwargs), "comparison_family": "classil_posthoc_calibration", "posthoc_variant": variant})
    row.update(summarize_accuracy_matrix(acc_matrix, spec.benchmark.n_experiences))
    row["mean_immediate_acc"] = sum(immediate_acc) / len(immediate_acc)
    row["mean_retention_gap"] = row["mean_immediate_acc"] - row["mean_final_acc"]
    row["mean_selected_old_bias"] = float(sum(selected_biases) / max(len(selected_biases), 1))
    row["mean_selected_temperature"] = float(sum(selected_temps) / max(len(selected_temps), 1))

    row.update({f"final_{k}": v for k, v in geometry_history[-1].items() if k != "experience"})
    row.update({f"final_{k}": v for k, v in calib_history[-1].items() if k != "experience"})
    row.update({f"final_{k}": v for k, v in angle_history[-1].items() if k != "experience"})
    for i, v in enumerate(immediate_acc, start=1):
        row[f"exp{i}_immediate"] = v
        row[f"exp{i}_selected_old_bias"] = selected_biases[i - 1]
        row[f"exp{i}_selected_temperature"] = selected_temps[i - 1]
    for i, g in enumerate(geometry_history, start=1):
        row.update(per_experience_geometry_row(f"exp{i}", {k: v for k, v in g.items() if k != "experience"}))
    for i, c in enumerate(calib_history, start=1):
        row.update(per_experience_geometry_row(f"exp{i}_cal", {k: v for k, v in c.items() if k != "experience"}))
    for i, a in enumerate(angle_history, start=1):
        row.update(per_experience_geometry_row(f"exp{i}_ang", {k: v for k, v in a.items() if k != "experience"}))

    csv_path = save_row(spec, row, strategy_ctor_kwargs, dropped_kwargs, CSV_NAME)
    logger.info("Saved -> %s", csv_path)
    return row


def run_all(runs: List[RunSpec] | None = None) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]


if __name__ == "__main__":
    run_all()
