from __future__ import annotations

import csv
import inspect
import json
import logging
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from continual_geometry.models import BaseCLModel, count_trainable_parameters
from continual_geometry.presets import DATA_ROOT, FAIL_ROOT, LOCK_ROOT, LOG_ROOT, RESULTS_CSV_ROOT, RESULTS_JSON_ROOT, BenchmarkCfg, RunSpec, TrainCfg, dataset_root_for, ensure_output_dirs



def _truthy_env(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in {"0", "false", "no", "off"}


def _pin_memory_for(device: torch.device) -> bool:
    return device.type == "cuda" and _truthy_env("CG_PIN_MEMORY", "1")


def make_eval_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, device: torch.device) -> DataLoader:
    kwargs = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=_pin_memory_for(device),
    )
    if int(num_workers) > 0:
        kwargs["persistent_workers"] = _truthy_env("CG_PERSISTENT_WORKERS", "0")
    return DataLoader(dataset, **kwargs)

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if hasattr(torch.cuda, "manual_seed_all"):
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def get_device(gpu_id: int) -> torch.device:
    if not torch.cuda.is_available() or gpu_id < 0:
        return torch.device("cpu")
    visible = torch.cuda.device_count()
    if gpu_id >= visible:
        raise RuntimeError(f"Requested gpu_id={gpu_id}, but only {visible} CUDA devices are visible.")
    return torch.device(f"cuda:{gpu_id}")


@contextmanager
def file_lock(name: str, timeout_s: float = 600.0, poll_s: float = 0.2) -> Iterator[Path]:
    ensure_output_dirs()
    lock_path = LOCK_ROOT / f"{name}.lock"
    start = time.time()
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"pid={os.getpid()} time={time.time()}\n".encode("utf-8"))
            os.close(fd)
            break
        except FileExistsError:
            if time.time() - start > timeout_s:
                raise TimeoutError(f"Timed out acquiring lock: {lock_path}")
            time.sleep(poll_s)
    try:
        yield lock_path
    finally:
        try:
            lock_path.unlink(missing_ok=True)
        except Exception:
            pass


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> Path:
    ensure_output_dirs()
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding=encoding)
    tmp.replace(path)
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    return atomic_write_text(path, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2, default=str))


def append_row_to_csv_locked(csv_name: str, row: Dict[str, Any]) -> Path:
    """Append a row while preserving a valid union-column CSV.

    Earlier experiment logs can have method-specific fields. The original writer
    appended each row with its own field order, which produced malformed CSVs
    whenever later rows introduced new keys. This implementation rewrites the
    small aggregate CSV with the union of existing and new columns when needed;
    JSON run files remain the authoritative per-run records.
    """
    ensure_output_dirs()
    path = RESULTS_CSV_ROOT / csv_name
    with file_lock(f"csv_{csv_name.replace('.', '_')}"):
        exists = path.exists() and path.stat().st_size > 0
        if not exists:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction="ignore")
                writer.writeheader()
                writer.writerow(row)
                f.flush()
                os.fsync(f.fileno())
            return path

        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            old_fields = list(reader.fieldnames or [])
            old_rows = list(reader)
        fields = list(old_fields)
        for k in row.keys():
            if k not in fields:
                fields.append(k)
        if fields == old_fields:
            with path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                writer.writerow(row)
                f.flush()
                os.fsync(f.fileno())
        else:
            tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(old_rows)
                writer.writerow(row)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(path)
    return path


def save_run_json(spec: RunSpec, row: Dict[str, Any], strategy_ctor_kwargs: Dict[str, Any], dropped_kwargs: Dict[str, Any]) -> Path:
    ensure_output_dirs()
    path = RESULTS_JSON_ROOT / f"{spec.run_name}.json"
    payload = {"spec": str(spec), "row": row, "strategy_ctor_kwargs": strategy_ctor_kwargs, "dropped_kwargs": dropped_kwargs}
    with file_lock(f"json_{spec.run_name}"):
        atomic_write_json(path, payload)
    return path


def get_runtime_versions() -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", "unknown"),
        "cuda_runtime": getattr(torch.version, "cuda", None),
        "cudnn": int(torch.backends.cudnn.version()) if hasattr(torch.backends, "cudnn") and torch.backends.cudnn.is_available() else None,
    }
    try:
        import torchvision  # type: ignore
        out["torchvision"] = getattr(torchvision, "__version__", "unknown")
    except Exception:
        out["torchvision"] = "unavailable"
    try:
        import torchaudio  # type: ignore
        out["torchaudio"] = getattr(torchaudio, "__version__", "unknown")
    except Exception:
        out["torchaudio"] = "unavailable"
    try:
        import avalanche  # type: ignore
        out["avalanche"] = getattr(avalanche, "__version__", "unknown")
    except Exception:
        out["avalanche"] = "unavailable"
    out["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if torch.cuda.is_available() else []
    out["paper_protocol_name"] = "neurips_avalanche_locked"
    out["paper_protocol_version"] = "2026-04-02"
    out["exploratory_overrides_enabled"] = os.getenv("CG_ALLOW_EXPLORATORY_OVERRIDES", "0") in {"1", "true", "True"}
    return out


def get_avalanche_version() -> str:
    return str(get_runtime_versions().get("avalanche", "unknown"))


def write_runtime_manifest() -> Path:
    ensure_output_dirs()
    path = RESULTS_JSON_ROOT / "runtime_versions.json"
    payload = get_runtime_versions()
    with file_lock("runtime_manifest"):
        if path.exists():
            try:
                previous = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(previous, dict):
                    previous.update(payload)
                    payload = previous
            except Exception:
                pass
        atomic_write_json(path, payload)
    return path


def build_logger(run_name: str) -> logging.Logger:
    ensure_output_dirs()
    logger = logging.getLogger(run_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    fh = logging.FileHandler(LOG_ROOT / f"{run_name}.log", encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger


def log_failure(run_name: str, exc: BaseException) -> Path:
    ensure_output_dirs()
    path = FAIL_ROOT / f"{run_name}.txt"
    return atomic_write_text(path, f"{type(exc).__name__}: {exc}\n")


def build_transforms(dataset_name: str):
    from torchvision import transforms
    key = dataset_name.lower()
    if key == "splitcifar10":
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)])
        eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return train_tf, eval_tf
    if key == "splitcifar100":
        mean = (0.5071, 0.4867, 0.4408)
        std = (0.2675, 0.2565, 0.2761)
        train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)])
        eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return train_tf, eval_tf
    if key == "splittinyimagenet":
        mean = (0.4802, 0.4481, 0.3975)
        std = (0.2302, 0.2265, 0.2262)
        train_tf = transforms.Compose([transforms.RandomCrop(64, padding=8), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)])
        eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
        return train_tf, eval_tf
    if key == "splitmnist":
        mean = (0.1307,)
        std = (0.3081,)
        class _SafeToTensor:
            def __call__(self, x):
                if isinstance(x, torch.Tensor):
                    return x
                return transforms.ToTensor()(x)
        train_tf = transforms.Compose([_SafeToTensor(), transforms.Normalize(mean, std)])
        eval_tf = transforms.Compose([_SafeToTensor(), transforms.Normalize(mean, std)])
        return train_tf, eval_tf
    raise ValueError(f"Unsupported dataset: {dataset_name}")





def _classic_benchmarks():
    try:
        from avalanche.benchmarks.classic import SplitCIFAR10, SplitCIFAR100, SplitTinyImageNet, SplitMNIST
    except Exception as e:
        raise RuntimeError(
            "Avalanche is required to build benchmarks. Install avalanche-lib before executing training suites."
        ) from e
    return SplitCIFAR10, SplitCIFAR100, SplitTinyImageNet, SplitMNIST

def _signature_names(fn: Any) -> set[str]:
    try:
        return set(inspect.signature(fn).parameters.keys())
    except Exception:
        return set()


def _inject_dataset_root(kwargs: Dict[str, Any], dataset_name: str, fn: Any) -> Dict[str, Any]:
    names = _signature_names(fn)
    root = dataset_root_for(dataset_name)
    root.mkdir(parents=True, exist_ok=True)
    if "dataset_root" in names:
        kwargs["dataset_root"] = str(root)
    if "dataset_root_cifar100" in names:
        kwargs["dataset_root_cifar100"] = str(root)
    if "dataset_root_cifar10" in names:
        kwargs["dataset_root_cifar10"] = str(DATA_ROOT / "cifar10")
    if "dataset_root_mnist" in names:
        kwargs["dataset_root_mnist"] = str(DATA_ROOT / "mnist")
    return kwargs


def _inject_download(kwargs: Dict[str, Any], fn: Any, allow_download: bool) -> Dict[str, Any]:
    if "download" in _signature_names(fn):
        kwargs["download"] = bool(allow_download)
    return kwargs


def build_benchmark(cfg: BenchmarkCfg, seed: int, *, allow_download: bool = False):
    SplitCIFAR10, SplitCIFAR100, SplitTinyImageNet, SplitMNIST = _classic_benchmarks()
    train_tf, eval_tf = build_transforms(cfg.dataset_name)
    common = dict(n_experiences=int(cfg.n_experiences), return_task_id=cfg.task_type.lower() == "taskil", seed=int(seed), train_transform=train_tf, eval_transform=eval_tf)
    if cfg.fixed_class_order is not None:
        common["fixed_class_order"] = list(cfg.fixed_class_order)
    if cfg.dataset_name == "SplitCIFAR10":
        common = _inject_dataset_root(common, cfg.dataset_name, SplitCIFAR10)
        common = _inject_download(common, SplitCIFAR10, allow_download)
        return SplitCIFAR10(**common)
    if cfg.dataset_name == "SplitCIFAR100":
        common = _inject_dataset_root(common, cfg.dataset_name, SplitCIFAR100)
        common = _inject_download(common, SplitCIFAR100, allow_download)
        return SplitCIFAR100(**common)
    if cfg.dataset_name == "SplitTinyImageNet":
        common = _inject_dataset_root(common, cfg.dataset_name, SplitTinyImageNet)
        common = _inject_download(common, SplitTinyImageNet, allow_download)
        return SplitTinyImageNet(**common)
    if cfg.dataset_name == "SplitMNIST":
        common = _inject_dataset_root(common, cfg.dataset_name, SplitMNIST)
        common = _inject_download(common, SplitMNIST, allow_download)
        return SplitMNIST(**common)
    raise ValueError(f"Unknown dataset: {cfg.dataset_name}")


def prepare_benchmark_data(cfg: BenchmarkCfg) -> Path:
    ensure_output_dirs()
    sentinel = DATA_ROOT / f"{cfg.dataset_name}.ready.json"
    with file_lock(f"dataset_prepare_{cfg.dataset_name.lower()}", timeout_s=7200.0, poll_s=0.5):
        if sentinel.exists():
            return sentinel
        bench = build_benchmark(cfg, seed=0, allow_download=True)
        _ = len(bench.train_stream)
        if len(bench.train_stream) > 0:
            _ = bench.train_stream[0].dataset[0]
        atomic_write_json(sentinel, {"dataset": cfg.dataset_name, "prepared_at": time.time(), "root": str(dataset_root_for(cfg.dataset_name))})
    return sentinel


def prepare_all_unique_datasets(specs: Sequence[RunSpec], logger: logging.Logger | None = None) -> List[Path]:
    seen = set()
    out: List[Path] = []
    for spec in specs:
        dataset_name = spec.benchmark.dataset_name
        if dataset_name in seen:
            continue
        seen.add(dataset_name)
        if logger is not None:
            logger.info(f"Preparing dataset once: {dataset_name}")
        out.append(prepare_benchmark_data(spec.benchmark))
    return out


def infer_num_classes(benchmark) -> int:
    seen = set()
    for exp in benchmark.train_stream:
        seen.update(exp.classes_in_this_experience)
    return len(seen)


def build_task_classes_map(benchmark) -> Dict[int, List[int]]:
    out: Dict[int, List[int]] = {}
    for idx, exp in enumerate(benchmark.train_stream):
        task_label = int(getattr(exp, "task_label", idx))
        out[task_label] = list(exp.classes_in_this_experience)
    return out


def apply_model_train_overrides(model: nn.Module, method_cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    cfg = dict(method_cfg or {})
    applied: Dict[str, Any] = {}
    for attr, flag_key in (("backbone", "freeze_backbone"), ("proj", "freeze_projection"), ("head", "freeze_head")):
        freeze_flag = bool(cfg.get(flag_key, False))
        module = getattr(model, attr, None)
        if module is None:
            continue
        if isinstance(module, nn.Module):
            for p in module.parameters():
                p.requires_grad = not freeze_flag
            applied[flag_key] = freeze_flag
    if hasattr(model, "prototype_raw"):
        freeze_proto = bool(cfg.get("freeze_head", False))
        try:
            model.prototype_raw.requires_grad = not freeze_proto
            applied["freeze_head"] = freeze_proto
        except Exception:
            pass
    return applied


def _parameter_groups_for_optimizer(model: nn.Module, train_cfg: TrainCfg, method_cfg: Dict[str, Any] | None = None):
    cfg = dict(method_cfg or {})
    opt = train_cfg.optimizer
    base_lr = float(opt.lr)
    base_wd = float(opt.weight_decay)
    base_momentum = float(opt.momentum)
    base_nesterov = bool(opt.nesterov)

    def _params_of(module_or_param):
        if module_or_param is None:
            return []
        if isinstance(module_or_param, nn.Parameter):
            return [module_or_param] if module_or_param.requires_grad else []
        if isinstance(module_or_param, nn.Module):
            return [p for p in module_or_param.parameters() if p.requires_grad]
        return []

    backbone_params = _params_of(getattr(model, "backbone", None))
    projection_params = _params_of(getattr(model, "proj", None))
    if hasattr(model, "prototype_raw"):
        head_params = _params_of(getattr(model, "prototype_raw"))
    else:
        head_params = _params_of(getattr(model, "head", None))

    seen = {id(p) for p in backbone_params + projection_params + head_params}
    other_params = [p for p in model.parameters() if p.requires_grad and id(p) not in seen]

    group_specs = [
        ("backbone", backbone_params, float(cfg.get("backbone_lr_mult", 1.0)), cfg.get("backbone_weight_decay", base_wd), cfg.get("backbone_momentum", base_momentum), cfg.get("backbone_nesterov", base_nesterov)),
        ("projection", projection_params, float(cfg.get("projection_lr_mult", 1.0)), cfg.get("projection_weight_decay", base_wd), cfg.get("projection_momentum", base_momentum), cfg.get("projection_nesterov", base_nesterov)),
        ("head", head_params, float(cfg.get("head_lr_mult", 1.0)), cfg.get("head_weight_decay", base_wd), cfg.get("head_momentum", base_momentum), cfg.get("head_nesterov", base_nesterov)),
        ("other", other_params, float(cfg.get("other_lr_mult", 1.0)), cfg.get("other_weight_decay", base_wd), cfg.get("other_momentum", base_momentum), cfg.get("other_nesterov", base_nesterov)),
    ]
    groups = []
    for group_name, params, lr_mult, wd, momentum, nesterov in group_specs:
        if not params:
            continue
        entry = {"params": params, "lr": base_lr * float(lr_mult), "weight_decay": float(wd)}
        if opt.name.lower() == "sgd":
            entry["momentum"] = float(momentum)
            entry["nesterov"] = bool(nesterov)
        entry["group_name"] = group_name
        groups.append(entry)
    return groups


def build_optimizer(model: nn.Module, train_cfg: TrainCfg, method_cfg: Dict[str, Any] | None = None):
    opt = train_cfg.optimizer
    param_groups = _parameter_groups_for_optimizer(model, train_cfg, method_cfg=method_cfg)
    if opt.name.lower() == "sgd":
        return torch.optim.SGD(param_groups, lr=float(opt.lr), momentum=float(opt.momentum), weight_decay=float(opt.weight_decay), nesterov=bool(opt.nesterov))
    if opt.name.lower() == "adam":
        return torch.optim.Adam(param_groups, lr=float(opt.lr), weight_decay=float(opt.weight_decay))
    if opt.name.lower() == "adamw":
        return torch.optim.AdamW(param_groups, lr=float(opt.lr), weight_decay=float(opt.weight_decay))
    raise KeyError(f"Unsupported optimizer: {opt.name}")


def build_scheduler(optimizer, train_cfg: TrainCfg):
    sched = train_cfg.scheduler
    if sched.name.lower() == "none":
        return None
    if sched.name.lower() == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(sched.t_max_epochs), 1), eta_min=float(sched.eta_min))
    if sched.name.lower() == "multistep":
        return torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(int(m) for m in sched.milestones), gamma=float(sched.gamma))
    raise KeyError(f"Unsupported scheduler: {sched.name}")


def maybe_scheduler_step(scheduler) -> None:
    if scheduler is not None:
        scheduler.step()


def mask_logits_task_il(logits_full: torch.Tensor, y: torch.Tensor, task_classes: Sequence[int]):
    device = logits_full.device
    cls = torch.tensor(list(task_classes), dtype=torch.long, device=device)
    logits_sub = logits_full.index_select(dim=1, index=cls)
    mapper = torch.full((logits_full.size(1),), -1, dtype=torch.long, device=device)
    mapper[cls] = torch.arange(cls.numel(), device=device)
    y_sub = mapper[y]
    return logits_sub, y_sub


@torch.no_grad()
def eval_model_task_il(model: BaseCLModel, exp_dataset, task_id: int, task_classes_map: Dict[int, List[int]], device: torch.device, batch_size: int, num_workers: int) -> Tuple[float, float, int]:
    model.eval()
    loader = make_eval_loader(exp_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, device=device)
    pin = _pin_memory_for(device)
    correct, total = 0, 0
    t0 = time.perf_counter()
    steps = 0
    for x, y, _t in loader:
        x = x.to(device, non_blocking=pin)
        y = y.to(device, non_blocking=pin)
        logits = model(x)
        logits_sub, y_sub = mask_logits_task_il(logits, y, task_classes_map[int(task_id)])
        pred = logits_sub.argmax(dim=1)
        correct += (pred == y_sub).sum().item()
        total += y_sub.numel()
        steps += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    return correct / max(total, 1), 1000.0 * (t1 - t0) / max(steps, 1), steps


@torch.no_grad()
def eval_model_class_il(model: BaseCLModel, exp_dataset, device: torch.device, batch_size: int, num_workers: int) -> Tuple[float, float, int]:
    model.eval()
    loader = make_eval_loader(exp_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, device=device)
    pin = _pin_memory_for(device)
    correct, total = 0, 0
    t0 = time.perf_counter()
    steps = 0
    for x, y, _t in loader:
        x = x.to(device, non_blocking=pin)
        y = y.to(device, non_blocking=pin)
        pred = model(x).argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
        steps += 1
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    return correct / max(total, 1), 1000.0 * (t1 - t0) / max(steps, 1), steps


@torch.no_grad()
def collect_dataset_indices_per_class(dataset, max_per_class: int) -> Dict[int, List[int]]:
    buckets: Dict[int, List[int]] = {}
    for idx in range(len(dataset)):
        _x, y, _t = dataset[idx]
        y_int = int(y)
        buckets.setdefault(y_int, [])
        if len(buckets[y_int]) < max_per_class:
            buckets[y_int].append(idx)
    return buckets


@torch.no_grad()
def build_probe_dataset(test_stream, probe_per_class: int):
    per_class_indices: Dict[int, List[Tuple[Any, int]]] = {}
    for exp in test_stream:
        local = collect_dataset_indices_per_class(exp.dataset, max_per_class=probe_per_class)
        for cls_id, idxs in local.items():
            per_class_indices.setdefault(int(cls_id), []).extend((exp.dataset, i) for i in idxs)
    probe_x, probe_y, probe_t = [], [], []
    for cls_id, entries in per_class_indices.items():
        for ds, idx in entries[:probe_per_class]:
            x, y, t = ds[idx]
            probe_x.append(x)
            probe_y.append(int(y))
            probe_t.append(int(t))
    tensor_x = torch.stack(probe_x) if probe_x else torch.empty(0)
    tensor_y = torch.tensor(probe_y, dtype=torch.long)
    tensor_t = torch.tensor(probe_t, dtype=torch.long)
    return torch.utils.data.TensorDataset(tensor_x, tensor_y, tensor_t)


@torch.no_grad()
def load_probe_batches(dataset: Dataset, batch_size: int):
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)


def summarize_accuracy_matrix(acc_matrix: List[List[float]], n_experiences: int) -> Dict[str, float]:
    final_t = n_experiences - 1
    best_list, final_list, forget_list = [], [], []
    for k in range(n_experiences):
        best = max(acc_matrix[t][k] for t in range(k, n_experiences))
        final = acc_matrix[final_t][k]
        best_list.append(best)
        final_list.append(final)
        forget_list.append(best - final)
    mean_final_acc = float(np.mean(final_list))
    mean_forgetting = float(np.mean(forget_list))
    bwt = float(np.mean([acc_matrix[final_t][k] - acc_matrix[k][k] for k in range(n_experiences)]))
    row = {"mean_final_acc": mean_final_acc, "mean_forgetting": mean_forgetting, "bwt": bwt}
    for k in range(n_experiences):
        row[f"exp{k+1}_best"] = best_list[k]
        row[f"exp{k+1}_final"] = final_list[k]
        row[f"exp{k+1}_forget"] = forget_list[k]
    return row
