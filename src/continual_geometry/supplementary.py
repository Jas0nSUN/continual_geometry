
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset

from continual_geometry.core import (
    append_row_to_csv_locked,
    build_benchmark,
    build_logger,
    build_optimizer,
    build_probe_dataset,
    build_scheduler,
    build_task_classes_map,
    collect_dataset_indices_per_class,
    count_trainable_parameters,
    eval_model_class_il,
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
from continual_geometry.metrics import _encode_dataset, compute_geometry_stats, empirical_class_means
from continual_geometry.models import BaseCLModel, HeadGeometry, l2_normalize
from continual_geometry.presets import DEVICE_IDS, RESULTS_JSON_ROOT, RunSpec, build_method_cfg, dataset_protocol, _paper_override_for


def default_gpu_id() -> int:
    return int(DEVICE_IDS[0]) if DEVICE_IDS else -1


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def has_completed_json(spec: RunSpec) -> bool:
    path = RESULTS_JSON_ROOT / f"{spec.run_name}.json"
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    row = payload.get("row", {})
    return isinstance(row, dict) and str(row.get("run_name")) == str(spec.run_name)


def maybe_skip_completed(spec: RunSpec, logger) -> bool:
    if has_completed_json(spec):
        logger.info("Skip existing completed run: %s", spec.run_name)
        return True
    return False


def _run_name(dataset_name: str, task_type: str, method: str, mem_size: int | None, seed: int, suffix: str) -> str:
    mem_tag = f"m{mem_size}" if mem_size is not None else "mNA"
    return f"{dataset_name}_{task_type}_{method}_{mem_tag}_s{seed}_{suffix}"


def make_runs(
    *,
    dataset_budgets: Mapping[str, Sequence[int]],
    task_type: str,
    methods: Sequence[str],
    seeds: Sequence[int],
    suffix: str,
    notes: str,
    method_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> List[RunSpec]:
    out: List[RunSpec] = []
    method_overrides = method_overrides or {}
    for dataset_name, budgets in dataset_budgets.items():
        proto = dataset_protocol(dataset_name)
        benchmark = build_benchmark_cfg(dataset_name, task_type)
        train_cfg = proto["train_cfg"]
        for method in methods:
            memory_grid = [None] if method in {"ewc", "si", "lwf"} else list(budgets)
            for mem_size in memory_grid:
                for seed in seeds:
                    actual_method = method if method not in {"running_mean_proto"} else "spr"
                    auto_override = _paper_override_for(dataset_name, task_type, actual_method) if task_type == "classIL" else {}
                    cfg = build_method_cfg(
                        actual_method,
                        mem_size,
                        train_cfg,
                        use_tuned_defaults=True if task_type == "classIL" else False,
                        tuning_override=auto_override,
                    )
                    cfg.update(dict(method_overrides.get(method, {})))
                    out.append(
                        RunSpec(
                            run_name=_run_name(dataset_name, task_type, method, mem_size, seed, suffix=suffix),
                            benchmark=benchmark,
                            method=str(method),
                            seed=int(seed),
                            gpu_id=default_gpu_id(),
                            feature_dim=int(proto["feature_dim"]),
                            backbone_name=str(proto["backbone_name"]),
                            train_cfg=train_cfg,
                            method_cfg=cfg,
                            notes=notes,
                        )
                    )
    return out


def build_benchmark_cfg(dataset_name: str, task_type: str):
    proto = dataset_protocol(dataset_name)
    from continual_geometry.presets import BenchmarkCfg
    return BenchmarkCfg(
        dataset_name=dataset_name,
        n_experiences=int(proto["n_experiences"]),
        task_type=task_type,
        image_size=int(proto["image_size"]),
        n_classes=int(proto["n_classes"]),
        fixed_class_order=None,
    )


def row_fixed_config(spec: RunSpec, *, extra: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    mcfg = dict(spec.method_cfg)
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
        "optimizer_name": spec.train_cfg.optimizer.name,
        "lr": spec.train_cfg.optimizer.lr,
        "weight_decay": spec.train_cfg.optimizer.weight_decay,
        "epochs_per_exp": spec.train_cfg.epochs_per_exp,
        "train_mb_size": spec.train_cfg.train_mb_size,
        "eval_mb_size": spec.train_cfg.eval_mb_size,
        "mem_size": mcfg.get("mem_size"),
        "replay_batch_size": mcfg.get("replay_batch_size"),
        "batch_size_mem": mcfg.get("batch_size_mem"),
        "alpha": mcfg.get("alpha"),
        "beta": mcfg.get("beta"),
        "subsample": mcfg.get("subsample"),
        "sample_size": mcfg.get("sample_size"),
        "tau": mcfg.get("tau"),
        "normalize_features": mcfg.get("normalize_features"),
        "normalize_head": mcfg.get("normalize_head"),
        "storage_policy": mcfg.get("storage_policy"),
        "avalanche_version": get_avalanche_version(),
    }
    if extra:
        row.update(dict(extra))
    return row


def benchmark_setup(spec: RunSpec):
    write_runtime_manifest()
    prepare_benchmark_data(spec.benchmark)
    set_seed(spec.seed)
    device = get_device(spec.gpu_id)
    benchmark = build_benchmark(spec.benchmark, seed=spec.seed, allow_download=False)
    n_classes = infer_num_classes(benchmark)
    return device, benchmark, n_classes


def seen_classes_until(benchmark, t: int) -> List[int]:
    seen = set()
    for i in range(t + 1):
        seen.update(int(c) for c in benchmark.train_stream[i].classes_in_this_experience)
    return sorted(seen)


def old_new_classes(benchmark, t: int) -> Tuple[List[int], List[int], List[int]]:
    seen = seen_classes_until(benchmark, t)
    new = sorted(int(c) for c in benchmark.train_stream[t].classes_in_this_experience)
    old = sorted(set(seen) - set(new))
    return seen, old, new


def seen_test_datasets(benchmark, t: int) -> List[Dataset]:
    return [benchmark.test_stream[i].dataset for i in range(t + 1)]


def build_seen_probe_dataset(benchmark, t: int, probe_per_class: int) -> Dataset:
    per_class_entries: Dict[int, List[Tuple[Dataset, int]]] = {}
    for i in range(t + 1):
        ds = benchmark.test_stream[i].dataset
        local = collect_dataset_indices_per_class(ds, max_per_class=probe_per_class)
        for cls_id, idxs in local.items():
            per_class_entries.setdefault(int(cls_id), []).extend((ds, int(j)) for j in idxs)
    xs, ys, ts = [], [], []
    for cls_id, entries in per_class_entries.items():
        for ds, idx in entries[:probe_per_class]:
            x, y, task = ds[idx]
            xs.append(x)
            ys.append(int(y))
            ts.append(int(task))
    if not xs:
        return TensorDataset(torch.empty(0), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))
    return TensorDataset(torch.stack(xs), torch.tensor(ys, dtype=torch.long), torch.tensor(ts, dtype=torch.long))


def _ece(conf: np.ndarray, corr: np.ndarray, bins: int = 15) -> float:
    if conf.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = conf.size
    ece = 0.0
    for b in range(bins):
        lo, hi = edges[b], edges[b + 1]
        if b == bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        acc = corr[mask].mean()
        c = conf[mask].mean()
        ece += float(mask.mean()) * abs(float(acc) - float(c))
    return float(ece)


@torch.no_grad()
def eval_classil_bias_metrics(
    model: BaseCLModel,
    datasets: Sequence[Dataset],
    seen_classes: Sequence[int],
    old_classes: Sequence[int],
    new_classes: Sequence[int],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    *,
    old_bias: float = 0.0,
    old_scale: float = 1.0,
    temperature: float = 1.0,
) -> Dict[str, float]:
    model.eval()
    seen_classes = [int(c) for c in seen_classes]
    old_classes = set(int(c) for c in old_classes)
    new_classes = set(int(c) for c in new_classes)
    if not seen_classes:
        return {
            "old_acc": float("nan"),
            "new_acc": float("nan"),
            "old_new_gap": float("nan"),
            "old_new_gap_abs": float("nan"),
            "class_balanced_acc": float("nan"),
            "ece": float("nan"),
            "old_true_logit_mean": float("nan"),
            "new_true_logit_mean": float("nan"),
            "old_top1_score_mean": float("nan"),
            "new_top1_score_mean": float("nan"),
        }

    cls = torch.tensor(seen_classes, dtype=torch.long, device=device)
    mapper = torch.full((int(max(seen_classes)) + 1,), -1, dtype=torch.long, device=device)
    mapper[cls] = torch.arange(cls.numel(), device=device)
    old_col_mask = torch.tensor([c in old_classes for c in seen_classes], dtype=torch.bool, device=device)

    n_seen = int(cls.numel())
    class_correct = torch.zeros(n_seen, dtype=torch.float64, device=device)
    class_count = torch.zeros(n_seen, dtype=torch.float64, device=device)
    old_correct = torch.zeros((), dtype=torch.float64, device=device)
    old_total = torch.zeros((), dtype=torch.float64, device=device)
    new_correct = torch.zeros((), dtype=torch.float64, device=device)
    new_total = torch.zeros((), dtype=torch.float64, device=device)
    old_true_sum = torch.zeros((), dtype=torch.float64, device=device)
    old_true_count = torch.zeros((), dtype=torch.float64, device=device)
    new_true_sum = torch.zeros((), dtype=torch.float64, device=device)
    new_true_count = torch.zeros((), dtype=torch.float64, device=device)
    old_top1_sum = torch.zeros((), dtype=torch.float64, device=device)
    old_top1_count = torch.zeros((), dtype=torch.float64, device=device)
    new_top1_sum = torch.zeros((), dtype=torch.float64, device=device)
    new_top1_count = torch.zeros((), dtype=torch.float64, device=device)

    ece_bins = 15
    ece_count = torch.zeros(ece_bins, dtype=torch.float64, device=device)
    ece_conf_sum = torch.zeros(ece_bins, dtype=torch.float64, device=device)
    ece_corr_sum = torch.zeros(ece_bins, dtype=torch.float64, device=device)

    old_label_mask = torch.zeros_like(mapper, dtype=torch.bool)
    new_label_mask = torch.zeros_like(mapper, dtype=torch.bool)
    for c in old_classes:
        if 0 <= int(c) < int(old_label_mask.numel()):
            old_label_mask[int(c)] = True
    for c in new_classes:
        if 0 <= int(c) < int(new_label_mask.numel()):
            new_label_mask[int(c)] = True

    for ds in datasets:
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
        for x, y, _t in loader:
            x = x.to(device, non_blocking=(device.type == "cuda"))
            y = y.to(device, non_blocking=(device.type == "cuda"))
            logits_full = model(x)
            logits = logits_full.index_select(1, cls)
            if float(temperature) != 1.0:
                logits = logits / float(temperature)
            if old_scale != 1.0 or old_bias != 0.0:
                logits = logits.clone()
                if old_col_mask.any():
                    logits[:, old_col_mask] = logits[:, old_col_mask] * float(old_scale) + float(old_bias)

            y_sub = mapper[y]
            valid_mask = y_sub >= 0
            if not valid_mask.all():
                y = y[valid_mask]
                y_sub = y_sub[valid_mask]
                logits = logits[valid_mask]
                if y.numel() == 0:
                    continue

            probs = torch.softmax(logits, dim=1)
            conf, pred_sub = probs.max(dim=1)
            pred = cls[pred_sub]
            corr = (pred == y)

            true_logits = logits.gather(1, y_sub.unsqueeze(1)).squeeze(1)

            corr_f = corr.to(torch.float64)
            class_count += torch.bincount(y_sub, minlength=n_seen).to(torch.float64)
            class_correct += torch.bincount(y_sub, weights=corr_f, minlength=n_seen).to(torch.float64)

            bin_idx = torch.clamp((conf * float(ece_bins)).to(torch.long), min=0, max=ece_bins - 1)
            ece_count += torch.bincount(bin_idx, minlength=ece_bins).to(torch.float64)
            ece_conf_sum += torch.bincount(bin_idx, weights=conf.to(torch.float64), minlength=ece_bins).to(torch.float64)
            ece_corr_sum += torch.bincount(bin_idx, weights=corr_f, minlength=ece_bins).to(torch.float64)

            old_mask = old_label_mask[y]
            new_mask = new_label_mask[y]

            if old_mask.any():
                old_correct += corr_f[old_mask].sum()
                old_total += old_mask.sum().to(torch.float64)
                old_true_sum += true_logits[old_mask].to(torch.float64).sum()
                old_true_count += old_mask.sum().to(torch.float64)
                old_top1_sum += conf[old_mask].to(torch.float64).sum()
                old_top1_count += old_mask.sum().to(torch.float64)
            if new_mask.any():
                new_correct += corr_f[new_mask].sum()
                new_total += new_mask.sum().to(torch.float64)
                new_true_sum += true_logits[new_mask].to(torch.float64).sum()
                new_true_count += new_mask.sum().to(torch.float64)
                new_top1_sum += conf[new_mask].to(torch.float64).sum()
                new_top1_count += new_mask.sum().to(torch.float64)

    valid_classes = class_count > 0
    class_balanced_acc = (
        (class_correct[valid_classes] / class_count[valid_classes]).mean()
        if valid_classes.any()
        else torch.full((), float("nan"), dtype=torch.float64, device=device)
    )

    old_acc_t = old_correct / old_total if old_total.item() > 0 else torch.full((), float("nan"), dtype=torch.float64, device=device)
    new_acc_t = new_correct / new_total if new_total.item() > 0 else torch.full((), float("nan"), dtype=torch.float64, device=device)
    gap_t = (
        new_acc_t - old_acc_t
        if old_total.item() > 0 and new_total.item() > 0
        else torch.full((), float("nan"), dtype=torch.float64, device=device)
    )

    nonempty_bins = ece_count > 0
    if nonempty_bins.any():
        bin_acc = ece_corr_sum[nonempty_bins] / ece_count[nonempty_bins]
        bin_conf = ece_conf_sum[nonempty_bins] / ece_count[nonempty_bins]
        ece_t = ((ece_count[nonempty_bins] / ece_count.sum().clamp_min(1.0)) * (bin_acc - bin_conf).abs()).sum()
    else:
        ece_t = torch.full((), float("nan"), dtype=torch.float64, device=device)

    def _mean_or_nan(total: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        if count.item() <= 0:
            return torch.full((), float("nan"), dtype=torch.float64, device=device)
        return total / count

    return {
        "old_acc": float(old_acc_t.item()),
        "new_acc": float(new_acc_t.item()),
        "old_new_gap": float(gap_t.item()),
        "old_new_gap_abs": abs(float(gap_t.item())) if not math.isnan(float(gap_t.item())) else float("nan"),
        "class_balanced_acc": float(class_balanced_acc.item()),
        "ece": float(ece_t.item()),
        "old_true_logit_mean": float(_mean_or_nan(old_true_sum, old_true_count).item()),
        "new_true_logit_mean": float(_mean_or_nan(new_true_sum, new_true_count).item()),
        "old_top1_score_mean": float(_mean_or_nan(old_top1_sum, old_top1_count).item()),
        "new_top1_score_mean": float(_mean_or_nan(new_top1_sum, new_top1_count).item()),
    }


@torch.no_grad()
def select_best_old_bias(
    model: BaseCLModel,
    calibration_datasets: Sequence[Dataset],
    seen_classes: Sequence[int],
    old_classes: Sequence[int],
    new_classes: Sequence[int],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    candidate_biases: Sequence[float],
    *,
    temperature: float = 1.0,
) -> Tuple[float, Dict[str, float]]:
    best_bias = 0.0
    best_metrics = eval_classil_bias_metrics(
        model, calibration_datasets, seen_classes, old_classes, new_classes, device, batch_size, num_workers, old_bias=0.0, temperature=float(temperature)
    )
    best_score = best_metrics.get("class_balanced_acc", float("-inf"))
    for b in candidate_biases:
        metrics = eval_classil_bias_metrics(
            model, calibration_datasets, seen_classes, old_classes, new_classes, device, batch_size, num_workers, old_bias=float(b), temperature=float(temperature)
        )
        score = metrics.get("class_balanced_acc", float("-inf"))
        if np.isnan(score):
            continue
        if (np.isnan(best_score)) or (score > best_score):
            best_score = score
            best_bias = float(b)
            best_metrics = metrics
    return best_bias, best_metrics


@torch.no_grad()
def compute_angular_structure_stats(
    model: BaseCLModel,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_samples: int | None = None,
) -> Dict[str, float]:
    emb, labels = _encode_dataset(model, dataset, device=device, batch_size=batch_size, num_workers=num_workers, max_samples=max_samples)
    if emb.numel() == 0 or labels.numel() == 0:
        return {
            "angle_to_class_mean": float("nan"),
            "intra_class_angular_var": float("nan"),
            "inter_class_angle_mean": float("nan"),
            "inter_class_angle_min": float("nan"),
            "inter_class_angle_p10": float("nan"),
            "prototype_spread": float("nan"),
        }
    emb = l2_normalize(emb)
    means = empirical_class_means(emb, labels)
    sample_angles = []
    intra_vars = []
    seen_ids = sorted(means.keys())
    head = l2_normalize(model.classifier_geometry().directions.detach().to(emb.device, non_blocking=True))

    for cls_id, mu in means.items():
        mask = labels == int(cls_id)
        z = emb[mask]
        cos = torch.clamp(z @ mu, -1.0, 1.0)
        ang = torch.rad2deg(torch.arccos(cos))
        sample_angles.append(ang)
        intra_vars.append(float(ang.var(unbiased=False).item()) if ang.numel() > 1 else 0.0)

    angle_to_class_mean = float(torch.cat(sample_angles).mean().item()) if sample_angles else float("nan")
    intra_class_angular_var = float(np.mean(intra_vars)) if intra_vars else float("nan")

    if len(seen_ids) < 2:
        return {
            "angle_to_class_mean": angle_to_class_mean,
            "intra_class_angular_var": intra_class_angular_var,
            "inter_class_angle_mean": float("nan"),
            "inter_class_angle_min": float("nan"),
            "inter_class_angle_p10": float("nan"),
            "prototype_spread": float("nan"),
        }

    anchors = l2_normalize(torch.stack([head[int(c)] for c in seen_ids], dim=0))
    sim = torch.clamp(anchors @ anchors.t(), -1.0, 1.0)
    angles = torch.rad2deg(torch.arccos(sim))
    upper = angles[torch.triu(torch.ones_like(angles, dtype=torch.bool), diagonal=1)]
    nearest = []
    for i in range(angles.size(0)):
        row = angles[i].clone()
        row[i] = float("inf")
        nearest.append(float(row.min().item()))
    return {
        "angle_to_class_mean": angle_to_class_mean,
        "intra_class_angular_var": intra_class_angular_var,
        "inter_class_angle_mean": float(upper.mean().item()),
        "inter_class_angle_min": float(upper.min().item()),
        "inter_class_angle_p10": float(np.percentile(upper.detach().cpu().numpy(), 10.0)),
        "prototype_spread": float(np.mean(nearest)),
    }




@torch.no_grad()
def eval_classil_dataset_accuracy_with_bias(
    model: BaseCLModel,
    dataset: Dataset,
    seen_classes: Sequence[int],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    *,
    old_classes: Sequence[int] = (),
    old_bias: float = 0.0,
    old_scale: float = 1.0,
    temperature: float = 1.0,
) -> Tuple[float, float, int]:
    model.eval()
    seen_classes = [int(c) for c in seen_classes]
    if not seen_classes:
        return float("nan"), 0.0, 0
    cls = torch.tensor(seen_classes, dtype=torch.long, device=device)
    mapper = torch.full((int(max(seen_classes)) + 1,), -1, dtype=torch.long, device=device)
    mapper[cls] = torch.arange(cls.numel(), device=device)
    old_classes = set(int(c) for c in old_classes)
    old_col_mask = torch.tensor([c in old_classes for c in seen_classes], dtype=torch.bool, device=device)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=(device.type == "cuda"))
    correct, total = 0, 0
    t0 = time.perf_counter()
    steps = 0
    for x, y, _t in loader:
        x = x.to(device, non_blocking=(device.type == "cuda"))
        y = y.to(device, non_blocking=(device.type == "cuda"))
        logits_full = model(x)
        logits = logits_full.index_select(1, cls)
        if float(temperature) != 1.0:
            logits = logits / float(temperature)
        if old_scale != 1.0 or old_bias != 0.0:
            logits = logits.clone()
            if old_col_mask.any():
                logits[:, old_col_mask] = logits[:, old_col_mask] * float(old_scale) + float(old_bias)
        y_sub = mapper[y]
        valid = y_sub >= 0
        if not valid.all():
            logits = logits[valid]
            y_sub = y_sub[valid]
        if y_sub.numel() == 0:
            continue
        pred = logits.argmax(dim=1)
        correct += int((pred == y_sub).sum().item())
        total += int(y_sub.numel())
        steps += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    return correct / max(total, 1), 1000.0 * (t1 - t0) / max(steps, 1), steps



@torch.no_grad()
def select_best_temperature(
    model: BaseCLModel,
    calibration_datasets: Sequence[Dataset],
    seen_classes: Sequence[int],
    old_classes: Sequence[int],
    new_classes: Sequence[int],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    candidate_temperatures: Sequence[float],
) -> Tuple[float, Dict[str, float]]:
    best_temp = 1.0
    best_metrics = eval_classil_bias_metrics(
        model, calibration_datasets, seen_classes, old_classes, new_classes, device, batch_size, num_workers, temperature=1.0
    )
    best_score = best_metrics.get("ece", float("inf"))
    for temp in candidate_temperatures:
        if float(temp) <= 0.0:
            continue
        metrics = eval_classil_bias_metrics(
            model, calibration_datasets, seen_classes, old_classes, new_classes, device, batch_size, num_workers, temperature=float(temp)
        )
        score = metrics.get("ece", float("inf"))
        if np.isnan(score):
            continue
        if np.isnan(best_score) or score < best_score:
            best_score = score
            best_temp = float(temp)
            best_metrics = metrics
    return best_temp, best_metrics


@torch.no_grad()
def select_best_temperature_and_bias(
    model: BaseCLModel,
    calibration_datasets: Sequence[Dataset],
    seen_classes: Sequence[int],
    old_classes: Sequence[int],
    new_classes: Sequence[int],
    device: torch.device,
    batch_size: int,
    num_workers: int,
    candidate_temperatures: Sequence[float],
    candidate_biases: Sequence[float],
) -> Tuple[float, float, Dict[str, float]]:
    best_temp, _, best_metrics = 1.0, 0.0, eval_classil_bias_metrics(
        model, calibration_datasets, seen_classes, old_classes, new_classes, device, batch_size, num_workers
    )
    best_score = (best_metrics.get("class_balanced_acc", float("-inf")), -best_metrics.get("ece", float("inf")))
    best_bias = 0.0
    for temp in candidate_temperatures:
        if float(temp) <= 0.0:
            continue
        for bias in candidate_biases:
            metrics = eval_classil_bias_metrics(
                model, calibration_datasets, seen_classes, old_classes, new_classes, device, batch_size, num_workers, old_bias=float(bias), temperature=float(temp)
            )
            score = (metrics.get("class_balanced_acc", float("-inf")), -metrics.get("ece", float("inf")))
            if any(np.isnan(v) for v in score):
                continue
            if score > best_score:
                best_score = score
                best_temp = float(temp)
                best_bias = float(bias)
                best_metrics = metrics
    return best_temp, best_bias, best_metrics

def per_experience_geometry_row(prefix: str, metrics: Mapping[str, Any]) -> Dict[str, Any]:
    return {f"{prefix}_{k}": v for k, v in metrics.items()}


def base_train_loop_header(spec: RunSpec, strategy, total_train_time: float, total_train_experiences: int, final_eval_total_ms: float, extra: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    row = row_fixed_config(spec, extra=extra)
    row.update(
        {
            "n_params": count_trainable_parameters(strategy.model),
            "train_total_experiences": total_train_experiences,
            "train_total_time_s": total_train_time,
            "avg_train_exp_ms": 1000.0 * total_train_time / max(total_train_experiences, 1),
            "final_eval_total_experiences": spec.benchmark.n_experiences,
            "final_eval_total_time_s": final_eval_total_ms / 1000.0,
            "final_eval_avg_exp_ms": final_eval_total_ms / max(spec.benchmark.n_experiences, 1),
        }
    )
    return row


def save_row(spec: RunSpec, row: Dict[str, Any], strategy_ctor_kwargs: Dict[str, Any], dropped_kwargs: Dict[str, Any], csv_name: str) -> Path:
    csv_path = append_row_to_csv_locked(csv_name, row)
    save_run_json(spec, row, strategy_ctor_kwargs, dropped_kwargs)
    return csv_path
