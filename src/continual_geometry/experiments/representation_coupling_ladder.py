from __future__ import annotations

"""Task-IL coupling ladder: progressively restrict feature-side adaptation."""

import time
from dataclasses import replace
from typing import Dict, List

from continual_geometry.core import (
    build_logger,
    build_probe_dataset,
    build_scheduler,
    build_task_classes_map,
    eval_model_task_il,
)
from continual_geometry.metrics import compute_geometry_stats, compute_margin_decomposition_stats
from continual_geometry.models import build_model
from continual_geometry.presets import RunSpec, SEEDS_MAIN
from continual_geometry.strategies import build_taskil_strategy
from continual_geometry.supplementary import (
    base_train_loop_header,
    benchmark_setup,
    compute_angular_structure_stats,
    make_runs,
    maybe_skip_completed,
    per_experience_geometry_row,
    save_row,
    sync_device,
)
from continual_geometry.core import summarize_accuracy_matrix, build_optimizer

DATASET_BUDGETS = {
    "SplitCIFAR100": [1000],
    "SplitTinyImageNet": [2000],
}
METHODS = ["spr", "geo", "geo_rsgd", "cosine_er"]
VARIANT_OVERRIDES = {
    "full": {},
    "projection_frozen": {
        "projection_lr_mult": 0.0,
        "projection_momentum": 0.0,
        "projection_weight_decay": 0.0,
    },
    "backbone_frozen": {
        "backbone_lr_mult": 0.0,
        "backbone_momentum": 0.0,
        "backbone_weight_decay": 0.0,
    },
    "head_only": {
        "backbone_lr_mult": 0.0,
        "backbone_momentum": 0.0,
        "backbone_weight_decay": 0.0,
        "projection_lr_mult": 0.0,
        "projection_momentum": 0.0,
        "projection_weight_decay": 0.0,
    },
}
CSV_BY_DATASET = {
    "SplitCIFAR100": "task_il_coupling_ladder_cifar100.csv",
    "SplitTinyImageNet": "task_il_coupling_ladder_tiny.csv",
}

_BASE_RUNS: List[RunSpec] = make_runs(
    dataset_budgets=DATASET_BUDGETS,
    task_type="taskIL",
    methods=METHODS,
    seeds=SEEDS_MAIN,
    suffix="couplingladder",
    notes="Task-IL representation-coupling ladder with margin decomposition diagnostics.",
)
RUNS: List[RunSpec] = []
for spec in _BASE_RUNS:
    for variant_name, override in VARIANT_OVERRIDES.items():
        cfg = dict(spec.method_cfg)
        cfg.update(override)
        cfg["coupling_variant"] = variant_name
        cfg["comparison_family"] = "representation_coupling_ladder"
        RUNS.append(replace(spec, run_name=f"{spec.run_name}_{variant_name}", method_cfg=cfg))


def run_one(spec: RunSpec) -> Dict:
    logger = build_logger(spec.run_name)
    if maybe_skip_completed(spec, logger):
        return {"run_name": spec.run_name, "skipped_existing_json": True}

    logger.info("Starting representation-coupling ladder run: %s", spec.run_name)
    device, benchmark, n_classes = benchmark_setup(spec)
    task_classes_map = build_task_classes_map(benchmark)

    model = build_model(
        spec.method,
        spec.backbone_name,
        spec.feature_dim,
        n_classes,
        spec.method_cfg,
        benchmark_cfg=spec.benchmark,
    ).to(device)
    optimizer = build_optimizer(model, spec.train_cfg, method_cfg=spec.method_cfg)
    scheduler = build_scheduler(optimizer, spec.train_cfg)
    strategy, strategy_ctor_kwargs, dropped_kwargs = build_taskil_strategy(spec, model, optimizer, device, task_classes_map)

    probe_dataset = build_probe_dataset(benchmark.test_stream, probe_per_class=int(spec.method_cfg.get("probe_per_class", 8)))

    acc_matrix = [[0.0 for _ in range(spec.benchmark.n_experiences)] for _ in range(spec.benchmark.n_experiences)]
    immediate_acc = [0.0 for _ in range(spec.benchmark.n_experiences)]
    geometry_history: List[Dict] = []
    angle_history: List[Dict] = []
    margin_history: List[Dict] = []
    dynamics_history: List[Dict] = []
    total_train_time = 0.0
    total_train_experiences = 0
    ref_probe_embeddings = None
    ref_prototypes = None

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

        step_diag = {}
        if hasattr(strategy.model, "pop_step_diagnostics_summary_"):
            try:
                step_diag = dict(strategy.model.pop_step_diagnostics_summary_())
            except Exception:
                step_diag = {}
        if step_diag:
            dynamics_history.append({"experience": t + 1, **step_diag})

        task_id = int(getattr(exp, "task_label", t))
        acc, _, _ = eval_model_task_il(
            strategy.model,
            benchmark.test_stream[t].dataset,
            task_id=task_id,
            task_classes_map=task_classes_map,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=int(spec.train_cfg.num_workers),
        )
        immediate_acc[t] = acc
        for k in range(t + 1):
            tk = int(getattr(benchmark.train_stream[k], "task_label", k))
            acc, _, _ = eval_model_task_il(
                strategy.model,
                benchmark.test_stream[k].dataset,
                task_id=tk,
                task_classes_map=task_classes_map,
                device=device,
                batch_size=int(spec.train_cfg.eval_mb_size),
                num_workers=int(spec.train_cfg.num_workers),
            )
            acc_matrix[t][k] = acc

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
            ref_probe_embeddings, _ = _encode_dataset(
                strategy.model,
                probe_dataset,
                device=device,
                batch_size=int(spec.train_cfg.eval_mb_size),
                num_workers=0,
                max_samples=int(spec.method_cfg.get("max_geometry_samples", 4096)),
            )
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

        margin_stats = compute_margin_decomposition_stats(
            strategy.model,
            probe_dataset,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=0,
            reference_embeddings=ref_probe_embeddings,
            reference_prototypes=ref_prototypes,
            max_samples=int(spec.method_cfg.get("max_geometry_samples", 4096)),
            rival_mode=str(spec.method_cfg.get("margin_rival_mode", "current")),
        )
        margin_history.append({
            "experience": t + 1,
            "total_margin_delta": margin_stats.total_margin_delta,
            "feature_term": margin_stats.feature_term,
            "head_term": margin_stats.head_term,
            "interaction_term": margin_stats.interaction_term,
            "ref_margin": margin_stats.ref_margin,
            "cur_margin": margin_stats.cur_margin,
            "rival_agreement": margin_stats.rival_agreement,
            "margin_samples": margin_stats.n_samples,
        })

        ang = compute_angular_structure_stats(
            strategy.model,
            probe_dataset,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=0,
            max_samples=int(spec.method_cfg.get("max_geometry_samples", 4096)),
        )
        angle_history.append({"experience": t + 1, **ang})
        logger.info(
            "exp=%d/%d coupling=%s acc_now=%.4f feature=%.4f head=%.4f interact=%.4f",
            t + 1,
            spec.benchmark.n_experiences,
            spec.method_cfg.get("coupling_variant", "full"),
            immediate_acc[t],
            margin_stats.feature_term,
            margin_stats.head_term,
            margin_stats.interaction_term,
        )

    final_eval_total_ms = 0.0
    for k in range(spec.benchmark.n_experiences):
        tk = int(getattr(benchmark.train_stream[k], "task_label", k))
        _, avg_ms, steps = eval_model_task_il(
            strategy.model,
            benchmark.test_stream[k].dataset,
            task_id=tk,
            task_classes_map=task_classes_map,
            device=device,
            batch_size=int(spec.train_cfg.eval_mb_size),
            num_workers=int(spec.train_cfg.num_workers),
        )
        final_eval_total_ms += avg_ms * steps

    row = base_train_loop_header(
        spec,
        strategy,
        total_train_time,
        total_train_experiences,
        final_eval_total_ms,
        extra={
            "strategy_ctor_cfg": str(strategy_ctor_kwargs),
            "dropped_ctor_cfg": str(dropped_kwargs),
            "comparison_family": "representation_coupling_ladder",
            "coupling_variant": spec.method_cfg.get("coupling_variant", "full"),
        },
    )
    row.update(summarize_accuracy_matrix(acc_matrix, spec.benchmark.n_experiences))
    row["mean_immediate_acc"] = sum(immediate_acc) / len(immediate_acc)
    row["mean_retention_gap"] = row["mean_immediate_acc"] - row["mean_final_acc"]

    row.update({f"final_{k}": v for k, v in geometry_history[-1].items() if k != "experience"})
    row.update({f"final_{k}": v for k, v in angle_history[-1].items() if k != "experience"})
    row.update({f"final_{k}": v for k, v in margin_history[-1].items() if k != "experience"})
    if dynamics_history:
        row.update({f"final_dyn_{k}": v for k, v in dynamics_history[-1].items() if k != "experience"})
    for i, v in enumerate(immediate_acc, start=1):
        row[f"exp{i}_immediate"] = v
    for i, hist in enumerate(geometry_history, start=1):
        row.update(per_experience_geometry_row(f"exp{i}", {k: v for k, v in hist.items() if k != "experience"}))
    for i, hist in enumerate(angle_history, start=1):
        row.update(per_experience_geometry_row(f"exp{i}_ang", {k: v for k, v in hist.items() if k != "experience"}))
    for i, hist in enumerate(margin_history, start=1):
        row.update(per_experience_geometry_row(f"exp{i}_md", {k: v for k, v in hist.items() if k != "experience"}))
    for i, hist in enumerate(dynamics_history, start=1):
        row.update(per_experience_geometry_row(f"exp{i}_dyn", {k: v for k, v in hist.items() if k != "experience"}))

    csv_path = save_row(spec, row, strategy_ctor_kwargs, dropped_kwargs, CSV_BY_DATASET[spec.benchmark.dataset_name])
    logger.info("Saved -> %s", csv_path)
    return row


def run_all(runs: List[RunSpec] | None = None) -> List[Dict]:
    selected = RUNS if runs is None else runs
    return [run_one(spec) for spec in selected]


if __name__ == "__main__":
    run_all()
