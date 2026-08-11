from __future__ import annotations

"""Explicit paper presets for SPR and baseline experiments.

All configuration lives in this file. No terminal flags are required.
"""

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from continual_geometry.auto_tuning import (
    _latest_json_mtime,
    select_baseline_manifest_from_json,
    select_vfs_manifest_from_json,
    select_head_combo_manifest_from_json,
)
import itertools
import os

PACKAGE_ROOT = Path(__file__).resolve().parent


def _resolve_project_root() -> Path:
    env_root = os.getenv("CG_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()
    repo_root = PACKAGE_ROOT.parents[1]
    if (repo_root / "pyproject.toml").exists():
        return repo_root
    return Path.cwd().resolve()


PROJECT_ROOT = _resolve_project_root()
CONFIG_ROOT = Path(os.getenv("CG_CONFIG_ROOT", PROJECT_ROOT / "configs")).expanduser().resolve()
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
RESULTS_JSON_ROOT = OUTPUT_ROOT / "results" / "json"
RESULTS_CSV_ROOT = OUTPUT_ROOT / "results" / "csv"
RESULTS_ROOT = OUTPUT_ROOT / "results"
PLOTS_ROOT = OUTPUT_ROOT / "plots"
LOG_ROOT = OUTPUT_ROOT / "logs"
CACHE_ROOT = OUTPUT_ROOT / "cache"
FAIL_ROOT = OUTPUT_ROOT / "fail_logs"
LOCK_ROOT = OUTPUT_ROOT / "locks"

SEEDS_MAIN: List[int] = [0, 1, 2, 3, 4]
SEEDS_TUNING: List[int] = [0]
SEEDS_FAST_DEBUG: List[int] = [0]
_DEVICE_IDS_ENV = os.getenv("CG_DEVICE_IDS", "0")
DEVICE_IDS: List[int] = [int(x.strip()) for x in _DEVICE_IDS_ENV.split(",") if x.strip()]

PAPER_PROTOCOL_NAME: str = "neurips_avalanche_locked"
PAPER_PROTOCOL_VERSION: str = "2026-04-02"
AVALANCHE_VERSION_PIN: str = "0.6.0"
CG_ALLOW_EXPLORATORY_OVERRIDES: bool = os.getenv("CG_ALLOW_EXPLORATORY_OVERRIDES", "0") in {"1", "true", "True"}

BASELINE_PROTOCOL_SOURCE: Dict[str, str] = {
    "er": "Avalanche ReplayPlugin + ClassBalancedBuffer under the matched protocol",
    "er_ace": "Avalanche official strategy, frozen around CL-Baselines/Avalanche defaults",
    "derpp": "Avalanche official strategy, frozen around CL-Baselines/Avalanche defaults",
    "mir": "Avalanche official strategy, frozen around CL-Baselines/Avalanche defaults",
    "agem": "Avalanche official strategy, frozen around CL-Baselines/Avalanche defaults",
    "gdumb": "Avalanche official strategy",
    "ewc": "Avalanche official strategy",
    "si": "Avalanche official strategy",
    "lwf": "Avalanche official strategy",
}

CUSTOM_PROTOCOL_SOURCE: Dict[str, str] = {
    "cosine_er": "Avalanche SupervisedTemplate + ReplayPlugin with custom cosine head realization",
    "spr": "Avalanche SupervisedTemplate + ReplayPlugin with spherical retraction head",
    "geo": "Avalanche SupervisedTemplate + ReplayPlugin with geodesic head",
    "geo_rsgd": "Avalanche SupervisedTemplate + ReplayPlugin with optimizer-coupled geodesic head realization",
    "spr_local": "Avalanche SupervisedTemplate + ReplayPlugin with SPR base + local conflict suppression",
    "spr_local_global": "Avalanche SupervisedTemplate + ReplayPlugin with SPR base + local conflict suppression + global score-field control",
    "vfs_spr": "Avalanche SupervisedTemplate + ReplayPlugin with local VFS controller",
    "vfs_spr_plus": "Avalanche SupervisedTemplate + ReplayPlugin with local+global VFS controller",
    "vfs_spr_pp": "Avalanche SupervisedTemplate + ReplayPlugin with full VFS-SPR++ controller",
}

TASKIL_MAIN_METHODS: List[str] = ["cosine_er", "spr", "geo", "geo_rsgd"]
CLASSIL_MAIN_METHODS: List[str] = ["er", "er_ace", "derpp", "spr", "vfs_spr_pp"]

# Section 3.1 / 3.2 composition suites: keep the replay/loss family fixed
# (ER-ACE or DER++) while swapping only the classifier-side head realization.
HEAD_COMBO_BASE_HEADS: List[str] = ["cosine_er", "spr", "geo", "geo_rsgd", "vfs_spr_pp"]
HEAD_ERACE_COMBO_METHODS: List[str] = ["erace_cosine", "erace_spr", "erace_geo", "erace_geo_rsgd", "erace_vfs_spr_pp"]
HEAD_DERPP_COMBO_METHODS: List[str] = ["derpp_cosine", "derpp_spr", "derpp_geo", "derpp_geo_rsgd", "derpp_vfs_spr_pp"]
# Optional pure-DER control: same distillation memory but beta=0.0. Not part of the default paper suite.
HEAD_DER_COMBO_METHODS: List[str] = ["der_cosine", "der_spr", "der_geo", "der_geo_rsgd", "der_vfs_spr_pp"]
HEAD_COMBO_ALL_METHODS: List[str] = HEAD_ERACE_COMBO_METHODS + HEAD_DERPP_COMBO_METHODS

# TinyImageNet-only selected defaults from the strict/common-head representative tuning
# (SplitTinyImageNet, Class-IL, m=2000, seed=0). These are hard-coded so
# normal composition suites do not depend on an external tuning manifest.
# Disable with CG_USE_TINYIMAGENET_BEST_DEFAULTS=0.
TINYIMAGENET_HEAD_COMBO_BEST_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "erace_cosine": {"batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0},
    "erace_spr": {"batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0},
    "erace_geo": {"batch_size_mem": 64, "tau": 0.10, "head_lr_mult": 4.0},
    "erace_geo_rsgd": {"batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0},
    "erace_vfs_spr_pp": {
        "batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0,
        "conflict_eta": 0.90, "conflict_lambda_min": 0.22,
        "field_balance_eta": 0.12, "field_balance_max_bias": 1.0,
        "field_deficit_weight": 0.80, "trust_region_min_deg": 8.0,
        "trust_region_max_deg": 28.0, "vulnerability_alpha": 0.45,
        "vulnerability_beta": 0.20, "state_ema_beta": 0.90,
    },
    "derpp_cosine": {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 32, "tau": 0.10, "head_lr_mult": 1.0},
    "derpp_spr": {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0},
    "derpp_geo": {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 32, "tau": 0.10, "head_lr_mult": 1.0},
    "derpp_geo_rsgd": {"alpha": 0.30, "beta": 0.50, "batch_size_mem": 64, "tau": 0.10, "head_lr_mult": 1.0},
    "derpp_vfs_spr_pp": {
        "alpha": 0.10, "beta": 0.50, "batch_size_mem": 64,
        "tau": 0.10, "head_lr_mult": 4.0,
        "conflict_eta": 0.90, "conflict_lambda_min": 0.22,
        "field_balance_eta": 0.12, "field_balance_max_bias": 1.0,
        "field_deficit_weight": 0.80, "trust_region_min_deg": 8.0,
        "trust_region_max_deg": 28.0, "vulnerability_alpha": 0.45,
        "vulnerability_beta": 0.20, "state_ema_beta": 0.90,
    },
}

# CIFAR100 selected defaults are opt-in only. The default package keeps CIFAR100
# on its original frozen settings and uses tuning there only as sensitivity analysis.
CIFAR100_HEAD_COMBO_BEST_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "erace_cosine": {"batch_size_mem": 64, "tau": 0.10, "head_lr_mult": 1.0},
    "erace_spr": {"batch_size_mem": 32, "tau": 0.10, "head_lr_mult": 1.0},
    "erace_geo": {"batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0},
    "erace_geo_rsgd": {"batch_size_mem": 128, "tau": 0.10, "head_lr_mult": 1.0},
    "erace_vfs_spr_pp": {"batch_size_mem": 32, "tau": 0.10, "head_lr_mult": 1.0},
    "derpp_cosine": {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0},
    "derpp_spr": {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0},
    "derpp_geo": {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "tau": 0.07, "head_lr_mult": 1.0},
    "derpp_geo_rsgd": {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 128, "tau": 0.10, "head_lr_mult": 1.0},
    "derpp_vfs_spr_pp": {"alpha": 0.30, "beta": 0.50, "batch_size_mem": 64, "tau": 0.10, "head_lr_mult": 1.0},
}

for _m in HEAD_ERACE_COMBO_METHODS:
    CUSTOM_PROTOCOL_SOURCE[_m] = "ER-ACE replay/loss family crossed with a controlled classifier-side head realization"
for _m in HEAD_DERPP_COMBO_METHODS:
    CUSTOM_PROTOCOL_SOURCE[_m] = "DER++ replay-supervision family crossed with a controlled classifier-side head realization"
for _m in HEAD_DER_COMBO_METHODS:
    CUSTOM_PROTOCOL_SOURCE[_m] = "DER replay-supervision family crossed with a controlled classifier-side head realization"
CLASSIL_COMPONENT_ABLATION_METHODS: List[str] = ["spr", "spr_local", "spr_local_global", "vfs_spr_pp"]
TASKIL_BROADER_BASELINE_METHODS: List[str] = ["er", "mir", "derpp", "er_ace"]
BASELINE_TUNING_METHODS: List[str] = ["er_ace", "derpp", "mir"]
GEO_METHODS: List[str] = ["geo", "geo_rsgd"]
EXTENDED_METHODS: List[str] = ["agem", "gdumb", "ewc", "si", "lwf"]
ABLATION_METHODS: List[str] = ["spr", "geo", "geo_rsgd", "spr_no_feat_norm", "spr_no_proto_norm", "cosine_er", "linear_er"]

_METHOD_ALIASES: Dict[str, str] = {
    "cosin": "cosine_er",
    "cosine": "cosine_er",
    "erace": "er_ace",
    "der++": "derpp",
    "der_pp": "derpp",
}


def canonical_method(method: str) -> str:
    key = str(method).lower()
    return _METHOD_ALIASES.get(key, key)


@dataclass(frozen=True)
class OptimizerCfg:
    name: str
    lr: float
    weight_decay: float = 0.0
    momentum: float = 0.9
    nesterov: bool = False


@dataclass(frozen=True)
class SchedulerCfg:
    name: str = "none"
    t_max_epochs: int = 0
    eta_min: float = 0.0
    milestones: Sequence[int] = field(default_factory=tuple)
    gamma: float = 0.1


@dataclass(frozen=True)
class TrainCfg:
    epochs_per_exp: int
    train_mb_size: int
    eval_mb_size: int
    num_workers: int
    optimizer: OptimizerCfg
    scheduler: SchedulerCfg
    gradient_clip_norm: float | None = None
    amp: bool = False
    pin_memory: bool = True


@dataclass(frozen=True)
class BenchmarkCfg:
    dataset_name: str
    n_experiences: int
    task_type: str
    image_size: int
    n_classes: int
    fixed_class_order: Sequence[int] | None = None


@dataclass(frozen=True)
class RunSpec:
    run_name: str
    benchmark: BenchmarkCfg
    method: str
    seed: int
    gpu_id: int
    feature_dim: int
    backbone_name: str
    train_cfg: TrainCfg
    method_cfg: Dict[str, Any]
    notes: str = ""



_DATASET_PROTOCOLS: Dict[str, Dict[str, Any]] = {
    "SplitCIFAR10": {
        "image_size": 32,
        "n_classes": 10,
        "n_experiences": 5,
        "feature_dim": 256,
        "backbone_name": "resnet18",
        "dataset_root": DATA_ROOT / "cifar10",
        "train_cfg": TrainCfg(
            epochs_per_exp=20,
            train_mb_size=64,
            eval_mb_size=256,
            num_workers=0,
            optimizer=OptimizerCfg(name="sgd", lr=0.03, weight_decay=2e-4, momentum=0.9),
            scheduler=SchedulerCfg(name="cosine", t_max_epochs=20, eta_min=1e-5),
            amp=False,
            pin_memory=True,
        ),
        "memory_budgets": [50, 100, 200, 500, 1000],
        "retained_targets": [0.60, 0.70, 0.80],
        "tuning_budget": 200,
    },
    "SplitCIFAR100": {
        "image_size": 32,
        "n_classes": 100,
        "n_experiences": 10,
        "feature_dim": 256,
        "backbone_name": "resnet18",
        "dataset_root": DATA_ROOT / "cifar100",
        "train_cfg": TrainCfg(
            epochs_per_exp=20,
            train_mb_size=64,
            eval_mb_size=256,
            num_workers=0,
            optimizer=OptimizerCfg(name="sgd", lr=0.03, weight_decay=2e-4, momentum=0.9),
            scheduler=SchedulerCfg(name="cosine", t_max_epochs=20, eta_min=1e-5),
            amp=False,
            pin_memory=True,
        ),
        "memory_budgets": [200, 500, 1000, 2000, 5000],
        "retained_targets": [0.40, 0.50, 0.60],
        "tuning_budget": 1000,
    },
    "SplitTinyImageNet": {
        "image_size": 64,
        "n_classes": 200,
        "n_experiences": 20,
        "feature_dim": 256,
        "backbone_name": "resnet18",
        "dataset_root": DATA_ROOT / "tinyimagenet",
        "train_cfg": TrainCfg(
            epochs_per_exp=50,
            train_mb_size=64,
            eval_mb_size=256,
            num_workers=0,
            optimizer=OptimizerCfg(name="sgd", lr=0.03, weight_decay=2e-4, momentum=0.9),
            scheduler=SchedulerCfg(name="cosine", t_max_epochs=50, eta_min=1e-5),
            amp=False,
            pin_memory=True,
        ),
        "memory_budgets": [500, 1000, 2000, 4000, 8000],
        "retained_targets": [0.20, 0.30, 0.40],
        "tuning_budget": 2000,
    },
    "SplitMNIST": {
        "image_size": 28,
        "n_classes": 10,
        "n_experiences": 5,
        "feature_dim": 128,
        "backbone_name": "mlp",
        "dataset_root": DATA_ROOT / "mnist",
        "train_cfg": TrainCfg(
            epochs_per_exp=10,
            train_mb_size=128,
            eval_mb_size=256,
            num_workers=0,
            optimizer=OptimizerCfg(name="sgd", lr=0.03, weight_decay=0.0, momentum=0.9),
            scheduler=SchedulerCfg(name="cosine", t_max_epochs=10, eta_min=1e-5),
            amp=False,
            pin_memory=True,
        ),
        "memory_budgets": [50, 100, 200, 500, 1000],
        "retained_targets": [0.80, 0.85, 0.90],
        "tuning_budget": 200,
    },
}

_METHOD_TEMPLATE: Dict[str, Dict[str, Any]] = {
    "spr": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "proto_er": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "spr_no_feat_norm": {"head_type": "prototype", "normalize_features": False, "normalize_head": True, "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "spr_no_proto_norm": {"head_type": "prototype", "normalize_features": True, "normalize_head": False, "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "geo": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "geodesic", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "geodesic_er": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "geodesic", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "geo_rsgd": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "geodesic_rsgd", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "optimizer_coupled_geodesic": True},
    "spr_local": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "conflict_surgery": True, "conflict_lambda_min": 0.22, "conflict_eta": 0.90},
    "spr_local_global": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "conflict_surgery": True, "conflict_lambda_min": 0.22, "conflict_eta": 0.90, "field_balance": True, "field_balance_eta": 0.12, "field_balance_beta": 0.9, "field_balance_max_bias": 1.0, "field_balance_norm_eps": 1e-6},
    "spr_age": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "age_plasticity": True, "age_decay": "exp", "age_lambda_min": 0.25, "age_lambda_max": 1.0, "age_tau": 3.0, "age_linear_window": 5.0, "neg_damping_ratio": 0.2, "score_balance": True, "score_balance_lambda": 0.05, "anchor_reg_lambda": 0.006, "anchor_age_tau": 3.0},
    "spr_age_v2": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "age_plasticity": True, "age_decay": "exp", "age_lambda_min": 0.25, "age_lambda_max": 1.0, "age_tau": 3.0, "age_linear_window": 5.0, "neg_damping_ratio": 0.2, "score_balance": True, "score_balance_lambda": 0.05, "anchor_reg_lambda": 0.006, "anchor_age_tau": 3.0},
    "spr_age_v3": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "age_plasticity": True, "age_decay": "exp", "age_lambda_min": 0.25, "age_lambda_max": 1.0, "age_tau": 3.0, "age_linear_window": 5.0, "neg_damping_ratio": 0.2, "score_balance": True, "score_balance_lambda": 0.05, "anchor_reg_lambda": 0.006, "anchor_age_tau": 3.0, "replay_boost": True, "replay_boost_min": 1.0, "replay_boost_max": 1.8, "replay_boost_tau": 3.0, "dominance_margin": 1.5},
    "spr_age_v4": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "age_plasticity": True, "age_decay": "exp", "age_lambda_min": 0.25, "age_lambda_max": 1.0, "age_tau": 3.0, "age_linear_window": 5.0, "neg_damping_ratio": 0.2, "score_balance": True, "score_balance_lambda": 0.05, "anchor_reg_lambda": 0.006, "anchor_age_tau": 3.0, "replay_boost": True, "replay_boost_min": 1.0, "replay_boost_max": 1.5, "replay_boost_tau": 3.0, "dominance_margin": 1.5, "soft_dominance": True, "soft_dominance_lambda": 0.05, "soft_dominance_ema_beta": 0.9},
    "spr_age_v5": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "age_plasticity": False, "age_decay": "exp", "age_lambda_min": 0.25, "age_lambda_max": 1.0, "age_tau": 3.0, "age_linear_window": 5.0, "neg_damping_ratio": 1.0, "score_balance": True, "score_balance_lambda": 0.05, "anchor_reg_lambda": 0.006, "anchor_age_tau": 3.0, "replay_boost": False, "replay_boost_min": 1.0, "replay_boost_max": 1.0, "replay_boost_tau": 3.0, "dominance_margin": 1.5, "soft_dominance": False, "soft_dominance_lambda": 0.0, "soft_dominance_ema_beta": 0.9, "conflict_surgery": True, "conflict_lambda_min": 0.25, "conflict_eta": 0.8, "good_boost_eta": 0.25, "good_boost_floor": 1.08, "good_boost_norm_ratio": 0.7, "good_boost_dir_threshold": 0.0, "state_ema_beta": 0.9},
    "vfs_spr": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "age_plasticity": False, "age_decay": "exp", "age_lambda_min": 0.25, "age_lambda_max": 1.0, "age_tau": 3.0, "age_linear_window": 5.0, "neg_damping_ratio": 1.0, "score_balance": False, "score_balance_lambda": 0.0, "anchor_reg_lambda": 0.006, "anchor_age_tau": 3.0, "replay_boost": False, "replay_boost_min": 1.0, "replay_boost_max": 1.0, "replay_boost_tau": 3.0, "dominance_margin": 1.5, "soft_dominance": False, "soft_dominance_lambda": 0.0, "soft_dominance_ema_beta": 0.9, "conflict_surgery": True, "conflict_lambda_min": 0.25, "conflict_eta": 0.9, "good_boost_eta": 0.0, "good_boost_floor": 1.0, "good_boost_norm_ratio": 1.0, "good_boost_dir_threshold": 1.0, "state_ema_beta": 0.9, "use_vulnerability": True, "vulnerability_alpha": 0.5, "field_balance": True, "field_balance_eta": 0.05, "field_balance_beta": 0.9, "field_balance_max_bias": 1.5},
    "vfs_spr_plus": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "conflict_surgery": True, "conflict_lambda_min": 0.20, "conflict_eta": 0.95, "state_ema_beta": 0.9, "use_vulnerability": True, "vulnerability_alpha": 0.65, "vulnerability_old_only": True, "field_balance": True, "field_balance_eta": 0.10, "field_balance_beta": 0.9, "field_balance_max_bias": 1.0, "field_balance_norm_eps": 1e-6, "trust_region": True, "trust_region_min_deg": 10.0, "trust_region_max_deg": 32.0},
    "vfs_spr_pp": {"head_type": "prototype", "normalize_features": True, "normalize_head": True, "head_update_mode": "retract", "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8, "conflict_surgery": True, "conflict_lambda_min": 0.22, "conflict_eta": 0.90, "state_ema_beta": 0.9, "use_vulnerability": True, "vulnerability_alpha": 0.45, "vulnerability_beta": 0.20, "vulnerability_old_only": True, "field_balance": True, "field_balance_eta": 0.12, "field_balance_beta": 0.9, "field_balance_max_bias": 1.0, "field_balance_norm_eps": 1e-6, "field_deficit_weight": 0.80, "trust_region": True, "trust_region_min_deg": 8.0, "trust_region_max_deg": 28.0},
    # ----- Section 3.1: ER-ACE + controlled head realization -----
    "erace_cosine": {"strategy_family": "er_ace", "head_family_method": "cosine_er", "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "erace_spr": {"strategy_family": "er_ace", "head_family_method": "spr", "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "erace_geo": {"strategy_family": "er_ace", "head_family_method": "geo", "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "erace_geo_rsgd": {"strategy_family": "er_ace", "head_family_method": "geo_rsgd", "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "erace_vfs_spr_pp": {"strategy_family": "er_ace", "head_family_method": "vfs_spr_pp", "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},

    # ----- Section 3.2: DER++ + controlled head realization -----
    "derpp_cosine": {"strategy_family": "derpp", "head_family_method": "cosine_er", "alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "derpp_spr": {"strategy_family": "derpp", "head_family_method": "spr", "alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "derpp_geo": {"strategy_family": "derpp", "head_family_method": "geo", "alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "derpp_geo_rsgd": {"strategy_family": "derpp", "head_family_method": "geo_rsgd", "alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "derpp_vfs_spr_pp": {"strategy_family": "derpp", "head_family_method": "vfs_spr_pp", "alpha": 0.10, "beta": 0.50, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},

    # Optional pure-DER controls (beta=0.0): run SUITE_NAME=class_il_head_der_composition.
    "der_cosine": {"strategy_family": "der", "head_family_method": "cosine_er", "alpha": 0.10, "beta": 0.0, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "der_spr": {"strategy_family": "der", "head_family_method": "spr", "alpha": 0.10, "beta": 0.0, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "der_geo": {"strategy_family": "der", "head_family_method": "geo", "alpha": 0.10, "beta": 0.0, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "der_geo_rsgd": {"strategy_family": "der", "head_family_method": "geo_rsgd", "alpha": 0.10, "beta": 0.0, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},
    "der_vfs_spr_pp": {"strategy_family": "der", "head_family_method": "vfs_spr_pp", "alpha": 0.10, "beta": 0.0, "batch_size_mem": 64, "mem_size": None, "tau": 0.10, "max_geometry_samples": 4096, "probe_per_class": 8},

    "cosine_er": {"head_type": "cosine", "normalize_features": True, "normalize_head": True, "tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "linear_er": {"head_type": "linear", "normalize_features": False, "normalize_head": False, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "er": {"head_type": "linear", "normalize_features": False, "normalize_head": False, "storage_policy": "class_balanced", "replay_batch_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "der": {"alpha": 0.1, "beta": 0.0, "batch_size_mem": None, "mem_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "derpp": {"alpha": 0.1, "beta": 0.5, "batch_size_mem": None, "mem_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "er_ace": {"batch_size_mem": 10, "mem_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "mir": {"batch_size_mem": None, "mem_size": None, "subsample": 256, "max_geometry_samples": 4096, "probe_per_class": 8},
    "agem": {"mem_size": None, "sample_size": 256, "max_geometry_samples": 4096, "probe_per_class": 8},
    "gdumb": {"mem_size": None, "max_geometry_samples": 4096, "probe_per_class": 8},
    "ewc": {"ewc_lambda": 0.4, "mode": "separate", "decay_factor": None, "keep_importance_data": True, "max_geometry_samples": 4096, "probe_per_class": 8},
    "si": {"si_lambda": 1.0, "eps": 1e-7, "max_geometry_samples": 4096, "probe_per_class": 8},
    "lwf": {"alpha": 1.0, "temperature": 2.0, "max_geometry_samples": 4096, "probe_per_class": 8},
}

_LITPKG_TUNED_OVERRIDES: Dict[str, Dict[str, Any]] = {
    "derpp": {"alpha": 0.1, "beta": 0.5, "batch_size_mem": 64},
    "er_ace": {"batch_size_mem": 64},
    "mir": {"batch_size_mem": 64, "subsample": 512},
    "agem": {"sample_size": 512},
    "ewc": {"ewc_lambda": 5.0, "mode": "separate", "keep_importance_data": True},
    "si": {"si_lambda": 5.0, "eps": 1e-7},
    "lwf": {"alpha": 1.0, "temperature": 2.0},
}

_TUNING_SPACES: Dict[str, Dict[str, Sequence[Any]]] = {
    "derpp": {"alpha": [0.05, 0.1, 0.3, 0.5], "beta": [0.3, 0.5, 0.7, 1.0], "batch_size_mem": [32, 64]},
    "er_ace": {"batch_size_mem": [10, 20, 32, 64]},
    "mir": {"batch_size_mem": [32, 64], "subsample": [128, 256, 512]},
    "agem": {"sample_size": [128, 256, 512, 1024]},
    "ewc": {"ewc_lambda": [0.1, 0.4, 1.0, 5.0, 10.0], "mode": ["separate", "online"], "decay_factor": [None, 0.9]},
    "si": {"si_lambda": [0.1, 0.4, 1.0, 5.0, 10.0], "eps": [1e-7, 1e-6]},
    "lwf": {"alpha": [0.5, 1.0, 2.0], "temperature": [2.0, 4.0]},
}


def dataset_protocol(dataset_name: str) -> Dict[str, Any]:
    return dict(_DATASET_PROTOCOLS[dataset_name])


def method_template(method: str) -> Dict[str, Any]:
    method = canonical_method(method)
    if method not in _METHOD_TEMPLATE:
        raise KeyError(f"Unknown method preset: {method}")
    return dict(_METHOD_TEMPLATE[method])


def tuning_space_catalog() -> Dict[str, Dict[str, Sequence[Any]]]:
    return {k: dict(v) for k, v in _TUNING_SPACES.items()}


def _apply_train_dependent_defaults(cfg: Dict[str, Any], method: str, mem_size: int | None, train_cfg: TrainCfg) -> Dict[str, Any]:
    out = dict(cfg)
    if mem_size is not None:
        out["mem_size"] = int(mem_size)
    if "replay_batch_size" in out and out["replay_batch_size"] is None:
        out["replay_batch_size"] = int(train_cfg.train_mb_size)
    if "batch_size_mem" in out and out["batch_size_mem"] is None:
        out["batch_size_mem"] = int(train_cfg.train_mb_size)
    if method == "mir":
        out["subsample"] = max(int(out.get("subsample", 256)), int(train_cfg.train_mb_size) * 4)
    if method == "agem" and mem_size is not None:
        out["sample_size"] = min(int(out.get("sample_size", 256)), int(mem_size))
    return out


def build_method_cfg(method: str, mem_size: int | None, train_cfg: TrainCfg, *, use_tuned_defaults: bool = False, tuning_override: Mapping[str, Any] | None = None) -> Dict[str, Any]:
    canonical = canonical_method(method)
    cfg = method_template(canonical)
    head_family = cfg.get("head_family_method")
    if head_family:
        # Composition methods inherit the full classifier-side configuration from
        # the requested head realization, then overlay the replay/loss-family fields.
        head_cfg = method_template(str(head_family))
        head_cfg.update(cfg)
        cfg = head_cfg
    strategy_family = str(cfg.get("strategy_family", canonical))
    if use_tuned_defaults and strategy_family in _LITPKG_TUNED_OVERRIDES:
        # Composition methods inherit the same frozen ER-ACE / DER++ replay-supervision
        # defaults as their base strategy; head realization remains the intended intervention.
        cfg.update(_LITPKG_TUNED_OVERRIDES[strategy_family])
    elif use_tuned_defaults and canonical in _LITPKG_TUNED_OVERRIDES:
        cfg.update(_LITPKG_TUNED_OVERRIDES[canonical])
    if tuning_override:
        cfg.update(dict(tuning_override))
    if canonical in {"spr_age", "spr_age_v2", "spr_age_v3", "spr_age_v4", "spr_age_v5", "vfs_spr", "vfs_spr_plus", "vfs_spr_pp", "spr_local", "spr_local_global"} and CG_ALLOW_EXPLORATORY_OVERRIDES:
        decay_mode = os.getenv("CG_AGE_DECAY_MODE", "").strip().lower()
        if decay_mode in {"exp", "linear"}:
            cfg["age_decay"] = decay_mode
        if os.getenv("CG_SCORE_BALANCE_LAMBDA"):
            try:
                cfg["score_balance_lambda"] = float(os.getenv("CG_SCORE_BALANCE_LAMBDA"))
            except Exception:
                pass
        if os.getenv("CG_NEG_DAMPING_RATIO"):
            try:
                cfg["neg_damping_ratio"] = float(os.getenv("CG_NEG_DAMPING_RATIO"))
            except Exception:
                pass
        if os.getenv("CG_ANCHOR_REG_LAMBDA"):
            try:
                cfg["anchor_reg_lambda"] = float(os.getenv("CG_ANCHOR_REG_LAMBDA"))
            except Exception:
                pass
        if os.getenv("CG_REPLAY_BOOST_MAX"):
            try:
                cfg["replay_boost_max"] = float(os.getenv("CG_REPLAY_BOOST_MAX"))
            except Exception:
                pass
        if os.getenv("CG_REPLAY_BOOST_MIN"):
            try:
                cfg["replay_boost_min"] = float(os.getenv("CG_REPLAY_BOOST_MIN"))
            except Exception:
                pass
        if os.getenv("CG_DOMINANCE_MARGIN"):
            try:
                cfg["dominance_margin"] = float(os.getenv("CG_DOMINANCE_MARGIN"))
            except Exception:
                pass
        if os.getenv("CG_SOFT_DOMINANCE_LAMBDA"):
            try:
                cfg["soft_dominance_lambda"] = float(os.getenv("CG_SOFT_DOMINANCE_LAMBDA"))
            except Exception:
                pass
        if os.getenv("CG_SOFT_DOMINANCE_EMA_BETA"):
            try:
                cfg["soft_dominance_ema_beta"] = float(os.getenv("CG_SOFT_DOMINANCE_EMA_BETA"))
            except Exception:
                pass
        if os.getenv("CG_CONFLICT_LAMBDA_MIN"):
            try:
                cfg["conflict_lambda_min"] = float(os.getenv("CG_CONFLICT_LAMBDA_MIN"))
            except Exception:
                pass
        if os.getenv("CG_CONFLICT_ETA"):
            try:
                cfg["conflict_eta"] = float(os.getenv("CG_CONFLICT_ETA"))
            except Exception:
                pass
        if os.getenv("CG_GOOD_BOOST_ETA"):
            try:
                cfg["good_boost_eta"] = float(os.getenv("CG_GOOD_BOOST_ETA"))
            except Exception:
                pass
        if os.getenv("CG_GOOD_BOOST_FLOOR"):
            try:
                cfg["good_boost_floor"] = float(os.getenv("CG_GOOD_BOOST_FLOOR"))
            except Exception:
                pass
        if os.getenv("CG_GOOD_BOOST_NORM_RATIO"):
            try:
                cfg["good_boost_norm_ratio"] = float(os.getenv("CG_GOOD_BOOST_NORM_RATIO"))
            except Exception:
                pass
        if os.getenv("CG_GOOD_BOOST_DIR_THRESHOLD"):
            try:
                cfg["good_boost_dir_threshold"] = float(os.getenv("CG_GOOD_BOOST_DIR_THRESHOLD"))
            except Exception:
                pass
        if os.getenv("CG_STATE_EMA_BETA"):
            try:
                cfg["state_ema_beta"] = float(os.getenv("CG_STATE_EMA_BETA"))
            except Exception:
                pass
        if os.getenv("CG_VULNERABILITY_ALPHA"):
            try:
                cfg["vulnerability_alpha"] = float(os.getenv("CG_VULNERABILITY_ALPHA"))
            except Exception:
                pass
            try:
                cfg["vulnerability_beta"] = float(os.getenv("CG_VULNERABILITY_BETA"))
            except Exception:
                pass
            try:
                cfg["vulnerability_beta"] = float(os.getenv("CG_VULNERABILITY_BETA"))
            except Exception:
                pass
        if os.getenv("CG_FIELD_BALANCE_ETA"):
            try:
                cfg["field_balance_eta"] = float(os.getenv("CG_FIELD_BALANCE_ETA"))
            except Exception:
                pass
        if os.getenv("CG_FIELD_BALANCE_BETA"):
            try:
                cfg["field_balance_beta"] = float(os.getenv("CG_FIELD_BALANCE_BETA"))
            except Exception:
                pass
        if os.getenv("CG_FIELD_BALANCE_MAX_BIAS"):
            try:
                cfg["field_balance_max_bias"] = float(os.getenv("CG_FIELD_BALANCE_MAX_BIAS"))
            except Exception:
                pass
            try:
                cfg["field_deficit_weight"] = float(os.getenv("CG_FIELD_DEFICIT_WEIGHT"))
            except Exception:
                pass
            try:
                cfg["field_deficit_weight"] = float(os.getenv("CG_FIELD_DEFICIT_WEIGHT"))
            except Exception:
                pass
        if os.getenv("CG_TRUST_REGION_MIN_DEG"):
            try:
                cfg["trust_region_min_deg"] = float(os.getenv("CG_TRUST_REGION_MIN_DEG"))
            except Exception:
                pass
        if os.getenv("CG_TRUST_REGION_MAX_DEG"):
            try:
                cfg["trust_region_max_deg"] = float(os.getenv("CG_TRUST_REGION_MAX_DEG"))
            except Exception:
                pass
    if method in {"vfs_spr_plus", "vfs_spr_pp"} and CG_ALLOW_EXPLORATORY_OVERRIDES:
        if os.getenv("CG_CONFLICT_LAMBDA_MIN"):
            try:
                cfg["conflict_lambda_min"] = float(os.getenv("CG_CONFLICT_LAMBDA_MIN"))
            except Exception:
                pass
        if os.getenv("CG_CONFLICT_ETA"):
            try:
                cfg["conflict_eta"] = float(os.getenv("CG_CONFLICT_ETA"))
            except Exception:
                pass
        if os.getenv("CG_STATE_EMA_BETA"):
            try:
                cfg["state_ema_beta"] = float(os.getenv("CG_STATE_EMA_BETA"))
            except Exception:
                pass
        if os.getenv("CG_VULNERABILITY_ALPHA"):
            try:
                cfg["vulnerability_alpha"] = float(os.getenv("CG_VULNERABILITY_ALPHA"))
            except Exception:
                pass
        if os.getenv("CG_FIELD_BALANCE_ETA"):
            try:
                cfg["field_balance_eta"] = float(os.getenv("CG_FIELD_BALANCE_ETA"))
            except Exception:
                pass
        if os.getenv("CG_FIELD_BALANCE_BETA"):
            try:
                cfg["field_balance_beta"] = float(os.getenv("CG_FIELD_BALANCE_BETA"))
            except Exception:
                pass
        if os.getenv("CG_FIELD_BALANCE_MAX_BIAS"):
            try:
                cfg["field_balance_max_bias"] = float(os.getenv("CG_FIELD_BALANCE_MAX_BIAS"))
            except Exception:
                pass
        if os.getenv("CG_TRUST_REGION_MIN_DEG"):
            try:
                cfg["trust_region_min_deg"] = float(os.getenv("CG_TRUST_REGION_MIN_DEG"))
            except Exception:
                pass
        if os.getenv("CG_TRUST_REGION_MAX_DEG"):
            try:
                cfg["trust_region_max_deg"] = float(os.getenv("CG_TRUST_REGION_MAX_DEG"))
            except Exception:
                pass
    cfg = _apply_train_dependent_defaults(cfg, method, mem_size, train_cfg)
    cfg.setdefault("paper_protocol_name", PAPER_PROTOCOL_NAME)
    cfg.setdefault("paper_protocol_version", PAPER_PROTOCOL_VERSION)
    cfg.setdefault("avalanche_version_pin", AVALANCHE_VERSION_PIN)
    cfg.setdefault("exploratory_overrides_enabled", bool(CG_ALLOW_EXPLORATORY_OVERRIDES))
    strategy_family = str(cfg.get("strategy_family", method))
    if method in _LITPKG_TUNED_OVERRIDES or strategy_family in _LITPKG_TUNED_OVERRIDES:
        cfg.setdefault("tuning_source", "avalanche_cl_baselines_locked")
    elif method in BASELINE_PROTOCOL_SOURCE or strategy_family in BASELINE_PROTOCOL_SOURCE:
        cfg.setdefault("tuning_source", "avalanche_default_locked")
    else:
        cfg.setdefault("tuning_source", "custom_from_user_results_locked")
    cfg.setdefault("protocol_source", CUSTOM_PROTOCOL_SOURCE.get(canonical, BASELINE_PROTOCOL_SOURCE.get(strategy_family, BASELINE_PROTOCOL_SOURCE.get(canonical, CUSTOM_PROTOCOL_SOURCE.get(canonical, "custom")))))
    return cfg


def _make_run_name(dataset_name: str, task_type: str, method: str, mem_size: int | None, seed: int, suffix: str = "") -> str:
    mem_tag = f"m{mem_size}" if mem_size is not None else "mNA"
    extra = f"_{suffix}" if suffix else ""
    return f"{dataset_name}_{task_type}_{method}_{mem_tag}_s{seed}{extra}"


def _base_benchmark(dataset_name: str, task_type: str) -> BenchmarkCfg:
    proto = _DATASET_PROTOCOLS[dataset_name]
    return BenchmarkCfg(dataset_name=dataset_name, n_experiences=int(proto["n_experiences"]), task_type=task_type, image_size=int(proto["image_size"]), n_classes=int(proto["n_classes"]), fixed_class_order=None)


def _default_gpu_id() -> int:
    return int(DEVICE_IDS[0]) if DEVICE_IDS else -1


def _build_runs(*, dataset_names: Sequence[str], task_type: str, methods: Sequence[str], seeds: Sequence[int], notes: str, use_tuned_defaults: bool = False, use_auto_frozen_overrides: bool = False) -> List[RunSpec]:
    runs: List[RunSpec] = []
    for dataset_name in dataset_names:
        proto = _DATASET_PROTOCOLS[dataset_name]
        benchmark = _base_benchmark(dataset_name, task_type)
        train_cfg: TrainCfg = proto["train_cfg"]
        budgets: List[int] = list(proto["memory_budgets"])
        for method in methods:
            memory_grid: List[int | None] = [None] if method in {"ewc", "si", "lwf"} else list(budgets)
            for mem_size in memory_grid:
                for seed in seeds:
                    auto_override = _paper_override_for(dataset_name, task_type, method) if use_auto_frozen_overrides else {}
                    method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=use_tuned_defaults, tuning_override=auto_override)
                    runs.append(RunSpec(run_name=_make_run_name(dataset_name, task_type, method, mem_size, seed), benchmark=benchmark, method=method, seed=int(seed), gpu_id=_default_gpu_id(), feature_dim=int(proto["feature_dim"]), backbone_name=str(proto["backbone_name"]), train_cfg=train_cfg, method_cfg=method_cfg, notes=notes))
    return runs


def _iter_tuning_overrides(method: str) -> Iterable[Dict[str, Any]]:
    if method not in _TUNING_SPACES:
        return [dict()]
    keys = list(_TUNING_SPACES[method].keys())
    values = [_TUNING_SPACES[method][k] for k in keys]
    combos = []
    for vals in itertools.product(*values):
        combos.append({k: v for k, v in zip(keys, vals)})
    return combos


def _build_tuning_search_runs(*, dataset_names: Sequence[str], task_type: str, methods: Sequence[str], seeds: Sequence[int], notes: str) -> List[RunSpec]:
    runs: List[RunSpec] = []
    for dataset_name in dataset_names:
        proto = _DATASET_PROTOCOLS[dataset_name]
        benchmark = _base_benchmark(dataset_name, task_type)
        train_cfg: TrainCfg = proto["train_cfg"]
        tuning_budget = int(proto["tuning_budget"])
        for method in methods:
            for tuning_id, override in enumerate(_iter_tuning_overrides(method)):
                mem_size = None if method in {"ewc", "si", "lwf"} else tuning_budget
                for seed in seeds:
                    method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=False, tuning_override=override)
                    suffix = f"tune{tuning_id:03d}"
                    runs.append(RunSpec(run_name=_make_run_name(dataset_name, task_type, method, mem_size, seed, suffix=suffix), benchmark=benchmark, method=method, seed=int(seed), gpu_id=_default_gpu_id(), feature_dim=int(proto["feature_dim"]), backbone_name=str(proto["backbone_name"]), train_cfg=train_cfg, method_cfg=method_cfg, notes=notes))
    return runs


def build_main_taskil_runs() -> List[RunSpec]:
    return _build_runs(dataset_names=["SplitCIFAR100", "SplitTinyImageNet"], task_type="taskIL", methods=TASKIL_MAIN_METHODS, seeds=SEEDS_MAIN, notes="Task-IL mechanism-identification runs under the matched cosine-head protocol.")


def build_main_classil_runs() -> List[RunSpec]:
    return _build_runs(dataset_names=["SplitCIFAR100", "SplitTinyImageNet"], task_type="classIL", methods=CLASSIL_MAIN_METHODS, seeds=SEEDS_MAIN, notes="Class-IL main runs with final baselines and VFS-SPR++.", use_tuned_defaults=True, use_auto_frozen_overrides=True)


def build_classil_ablation_runs() -> List[RunSpec]:
    return _build_runs(dataset_names=["SplitCIFAR100", "SplitTinyImageNet"], task_type="classIL", methods=["spr", "vfs_spr", "vfs_spr_plus", "vfs_spr_pp"], seeds=SEEDS_MAIN, notes="Legacy Class-IL VFS-SPR family ablation runs.")


def build_classil_component_ablation_runs() -> List[RunSpec]:
    return _build_runs(dataset_names=["SplitCIFAR100", "SplitTinyImageNet"], task_type="classIL", methods=CLASSIL_COMPONENT_ABLATION_METHODS, seeds=SEEDS_MAIN, notes="Class-IL VFS-SPR++ component ablation: SPR, SPR+local, SPR+local+global, VFS-SPR++ full.", use_tuned_defaults=True, use_auto_frozen_overrides=True)


def build_taskil_broader_baseline_runs() -> List[RunSpec]:
    return _build_runs(dataset_names=["SplitCIFAR100", "SplitTinyImageNet"], task_type="taskIL", methods=TASKIL_BROADER_BASELINE_METHODS, seeds=SEEDS_MAIN, notes="Task-IL broader baseline context for appendix only.", use_tuned_defaults=True, use_auto_frozen_overrides=True)


def build_classil_mechanism_compare_runs() -> List[RunSpec]:
    target_budgets = {"SplitCIFAR100": [1000], "SplitTinyImageNet": [2000]}
    runs: List[RunSpec] = []
    for dataset_name, budgets in target_budgets.items():
        benchmark = _base_benchmark(dataset_name, "classIL")
        proto = _DATASET_PROTOCOLS[dataset_name]
        train_cfg: TrainCfg = proto["train_cfg"]
        for method in ["spr", "er_ace", "derpp", "vfs_spr_pp"]:
            for mem_size in budgets:
                for seed in SEEDS_MAIN:
                    auto_override = _paper_override_for(dataset_name, "classIL", method)
                    method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=True, tuning_override=auto_override)
                    method_cfg["mechanism_compare"] = True
                    runs.append(RunSpec(
                        run_name=_make_run_name(dataset_name, "classIL", method, mem_size, seed, suffix="mechcmp"),
                        benchmark=benchmark,
                        method=method,
                        seed=int(seed),
                        gpu_id=_default_gpu_id(),
                        feature_dim=int(proto["feature_dim"]),
                        backbone_name=str(proto["backbone_name"]),
                        train_cfg=train_cfg,
                        method_cfg=method_cfg,
                        notes="Representative Class-IL mechanism comparison against strong baselines.",
                    ))
    return runs


def build_extended_taskil_runs() -> List[RunSpec]:
    return _build_runs(dataset_names=["SplitCIFAR100", "SplitTinyImageNet"], task_type="taskIL", methods=EXTENDED_METHODS, seeds=SEEDS_MAIN, notes="Extended Task-IL runs.", use_tuned_defaults=True)


def build_extended_classil_runs() -> List[RunSpec]:
    return _build_runs(dataset_names=["SplitCIFAR100", "SplitTinyImageNet"], task_type="classIL", methods=EXTENDED_METHODS, seeds=SEEDS_MAIN, notes="Extended Class-IL runs.", use_tuned_defaults=True)


def build_ablation_runs() -> List[RunSpec]:
    return _build_runs(dataset_names=["SplitCIFAR100", "SplitTinyImageNet"], task_type="taskIL", methods=ABLATION_METHODS, seeds=SEEDS_MAIN, notes="Task-IL ablation suite.")


def build_geo_runs() -> List[RunSpec]:
    runs: List[RunSpec] = []
    runs.extend(_build_runs(dataset_names=["SplitCIFAR10", "SplitCIFAR100", "SplitTinyImageNet", "SplitMNIST"], task_type="taskIL", methods=GEO_METHODS, seeds=SEEDS_MAIN, notes="Geodesic head-update control under matched replay protocol."))
    runs.extend(_build_runs(dataset_names=["SplitCIFAR10", "SplitCIFAR100", "SplitTinyImageNet", "SplitMNIST"], task_type="classIL", methods=GEO_METHODS, seeds=SEEDS_MAIN, notes="Geodesic head-update control under matched replay protocol."))
    return runs


def _combo_override_for(dataset_name: str, task_type: str, method: str) -> Dict[str, Any]:
    """Return frozen base-strategy and VFS-head overrides for composition methods."""
    canonical = canonical_method(method)
    template = method_template(canonical)
    strategy_family = str(template.get("strategy_family", canonical))
    head_family = str(template.get("head_family_method", ""))
    override: Dict[str, Any] = {}
    if strategy_family in {"er_ace", "derpp", "der"}:
        override.update(_paper_override_for(dataset_name, task_type, strategy_family))
    if head_family == "vfs_spr_pp":
        # Preserve the tuned VFS controller while changing only the replay-supervision family.
        override.update(_paper_override_for(dataset_name, task_type, "vfs_spr_pp"))
    return override


def _use_selected_head_combo_defaults() -> bool:
    # Manifest-based selected defaults are off by default for normal suites.
    # TinyImageNet best defaults below are hard-coded to avoid silently missing the manifest.
    return os.getenv("CG_USE_SELECTED_HEAD_COMBO_DEFAULTS", "0") not in {"0", "false", "False"}


def _use_tinyimagenet_best_defaults() -> bool:
    return os.getenv("CG_USE_TINYIMAGENET_BEST_DEFAULTS", "1") not in {"0", "false", "False"}


def _use_cifar100_selected_defaults() -> bool:
    # CIFAR100 selected defaults are opt-in sensitivity settings.
    return os.getenv("CG_USE_CIFAR100_SELECTED_DEFAULTS", "0") not in {"0", "false", "False"}


def _head_combo_dataset_default_override(dataset_name: str, method: str) -> Dict[str, Any]:
    if dataset_name == "SplitTinyImageNet" and _use_tinyimagenet_best_defaults():
        return dict(TINYIMAGENET_HEAD_COMBO_BEST_DEFAULTS.get(method, {}))
    if dataset_name == "SplitCIFAR100" and _use_cifar100_selected_defaults():
        return dict(CIFAR100_HEAD_COMBO_BEST_DEFAULTS.get(method, {}))
    return {}


def _build_head_composition_runs(methods: Sequence[str], *, notes: str, suffix: str = "hcombo") -> List[RunSpec]:
    runs: List[RunSpec] = []
    manifest = _ensure_head_combo_tuning_manifest() if _use_selected_head_combo_defaults() else {}
    for dataset_name in ["SplitCIFAR100", "SplitTinyImageNet"]:
        proto = _DATASET_PROTOCOLS[dataset_name]
        benchmark = _base_benchmark(dataset_name, "classIL")
        train_cfg: TrainCfg = proto["train_cfg"]
        budgets: List[int] = list(proto["memory_budgets"])
        for method in methods:
            selected_default_override = _head_combo_dataset_default_override(dataset_name, method)
            if not selected_default_override and _use_selected_head_combo_defaults():
                selected_default_override = _head_combo_tuned_override_for(dataset_name, "classIL", method)
            for mem_size in budgets:
                override = _combo_override_for(dataset_name, "classIL", method)
                override.update(selected_default_override)
                method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=True, tuning_override=override)
                method_cfg["composition_suite"] = suffix
                method_cfg["composition_intended_intervention"] = "classifier_head_realization_with_dataset_best_defaults"
                method_cfg["tinyimagenet_best_defaults_enabled"] = bool(dataset_name == "SplitTinyImageNet" and selected_default_override)
                method_cfg["cifar100_selected_defaults_enabled"] = bool(dataset_name == "SplitCIFAR100" and selected_default_override)
                method_cfg["selected_head_combo_defaults_enabled"] = bool(selected_default_override)
                method_cfg["selected_head_combo_defaults_source"] = (
                    "hardcoded_tinyimagenet_best" if dataset_name == "SplitTinyImageNet" and selected_default_override
                    else "hardcoded_cifar100_selected" if dataset_name == "SplitCIFAR100" and selected_default_override
                    else "manifest" if manifest else "none"
                )
                method_cfg["selected_head_combo_defaults_manifest"] = str(HEAD_COMBO_TUNING_MANIFEST_JSON)
                method_cfg["selected_head_combo_defaults_manifest_found"] = bool(manifest)
                for seed in SEEDS_MAIN:
                    runs.append(RunSpec(
                        run_name=_make_run_name(dataset_name, "classIL", method, mem_size, seed, suffix=suffix),
                        benchmark=benchmark,
                        method=method,
                        seed=int(seed),
                        gpu_id=_default_gpu_id(),
                        feature_dim=int(proto["feature_dim"]),
                        backbone_name=str(proto["backbone_name"]),
                        train_cfg=train_cfg,
                        method_cfg=method_cfg,
                        notes=notes,
                    ))
    return runs


def build_classil_head_erace_composition_runs() -> List[RunSpec]:
    return _build_head_composition_runs(
        HEAD_ERACE_COMBO_METHODS,
        notes="Section 3.1: ER-ACE combined with controlled classifier-side head realizations.",
        suffix="erace_hcombo",
    )


def build_classil_head_derpp_composition_runs() -> List[RunSpec]:
    return _build_head_composition_runs(
        HEAD_DERPP_COMBO_METHODS,
        notes="Section 3.2: DER++ combined with controlled classifier-side head realizations.",
        suffix="derpp_hcombo",
    )


def build_classil_head_der_composition_runs() -> List[RunSpec]:
    return _build_head_composition_runs(
        HEAD_DER_COMBO_METHODS,
        notes="Optional pure-DER control: DER (beta=0) combined with controlled classifier-side head realizations.",
        suffix="der_hcombo",
    )


def build_classil_head_combo_frontier_runs() -> List[RunSpec]:
    return _build_head_composition_runs(
        HEAD_COMBO_ALL_METHODS,
        notes="Combined Section 3.1+3.2 suite: ER-ACE and DER++ crossed with controlled classifier-side head realizations.",
        suffix="frontier_hcombo",
    )


ECE_GAP_LOGGING_REP_BUDGETS: Dict[str, int] = {
    "SplitCIFAR100": 1000,
    "SplitTinyImageNet": 2000,
}


def build_classil_head_erace_ece_gap_runs() -> List[RunSpec]:
    base_runs = _build_head_composition_runs(
        HEAD_ERACE_COMBO_METHODS,
        notes="Focused ER-ACE head-composition rerun with ECE and old/new-gap logging.",
        suffix="erace_hcombo_ecegap",
    )
    out: List[RunSpec] = []
    for spec in base_runs:
        dataset_name = spec.benchmark.dataset_name
        target_mem = ECE_GAP_LOGGING_REP_BUDGETS.get(dataset_name)
        if target_mem is None:
            continue
        mem_size = spec.method_cfg.get("mem_size")
        if mem_size is None or int(mem_size) != int(target_mem):
            continue
        method_cfg = dict(spec.method_cfg)
        method_cfg["log_ece_old_new_gap"] = True
        method_cfg["scorefield_logging_enabled"] = True
        method_cfg["scorefield_logging_scope"] = "seen_test_stream_model_logits_per_experience"
        method_cfg["representative_memory"] = int(target_mem)
        out.append(replace(spec, method_cfg=method_cfg))
    return out


# =========================
# Head-composition tuning and tuned resweep builders
# =========================

HEAD_COMBO_TUNING_OUTPUT_DIR = Path(
    os.getenv("CG_HEAD_COMBO_TUNING_DIR", CONFIG_ROOT / "head_combo_tuning")
).expanduser().resolve()
HEAD_COMBO_TUNING_MANIFEST_JSON = HEAD_COMBO_TUNING_OUTPUT_DIR / "head_combo_best_configs.json"
HEAD_COMBO_TUNING_JSON_ROOT = RESULTS_JSON_ROOT
HEAD_COMBO_TUNING_REP_BUDGETS: Dict[str, int] = {
    "SplitCIFAR100": 1000,
    "SplitTinyImageNet": 2000,
}
HEAD_COMBO_TUNING_KEYS: tuple[str, ...] = (
    "batch_size_mem",
    "alpha",
    "beta",
    "tau",
    "head_lr_mult",
    "head_momentum",
    "head_weight_decay",
    "conflict_eta",
    "field_balance_eta",
    "trust_region_min_deg",
    "vulnerability_alpha",
)
HEAD_COMBO_TUNING_SEARCH_KEYS: Dict[str, tuple[str, ...]] = {
    method: HEAD_COMBO_TUNING_KEYS for method in (HEAD_ERACE_COMBO_METHODS + HEAD_DERPP_COMBO_METHODS)
}


def _combo_strategy_family(method: str) -> str:
    template = method_template(canonical_method(method))
    return str(template.get("strategy_family", canonical_method(method)))


def _combo_head_family(method: str) -> str:
    template = method_template(canonical_method(method))
    return str(template.get("head_family_method", canonical_method(method)))


def _combo_strategy_default(strategy_family: str) -> Dict[str, Any]:
    if strategy_family == "er_ace":
        return {"batch_size_mem": 64}
    if strategy_family == "derpp":
        return {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 64}
    if strategy_family == "der":
        return {"alpha": 0.10, "beta": 0.0, "batch_size_mem": 64}
    return {}


def _combo_strategy_candidates(strategy_family: str) -> List[Dict[str, Any]]:
    """Bounded representative-memory search around the paper-tuned defaults."""
    if strategy_family == "er_ace":
        return [
            {"batch_size_mem": 32},
            {"batch_size_mem": 64},
            {"batch_size_mem": 128},
        ]
    if strategy_family == "derpp":
        return [
            {"alpha": 0.05, "beta": 0.30, "batch_size_mem": 64},
            {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 64},
            {"alpha": 0.30, "beta": 0.50, "batch_size_mem": 64},
            {"alpha": 0.10, "beta": 1.00, "batch_size_mem": 64},
            {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 32},
            {"alpha": 0.10, "beta": 0.50, "batch_size_mem": 128},
        ]
    if strategy_family == "der":
        return [
            {"alpha": 0.05, "beta": 0.0, "batch_size_mem": 64},
            {"alpha": 0.10, "beta": 0.0, "batch_size_mem": 64},
            {"alpha": 0.30, "beta": 0.0, "batch_size_mem": 64},
            {"alpha": 0.10, "beta": 0.0, "batch_size_mem": 32},
            {"alpha": 0.10, "beta": 0.0, "batch_size_mem": 128},
        ]
    return [{}]


def _combo_common_head_candidates() -> List[Dict[str, Any]]:
    # One-axis search over the two common classifier-side realization knobs.
    # The default is tau=0.10 and head_lr_mult=1.0.
    return [
        {"tau": 0.10, "head_lr_mult": 1.0},
        {"tau": 0.07, "head_lr_mult": 1.0},
        {"tau": 0.15, "head_lr_mult": 1.0},
        {"tau": 0.10, "head_lr_mult": 0.5},
        {"tau": 0.10, "head_lr_mult": 2.0},
        {"tau": 0.10, "head_lr_mult": 4.0},
    ]


def _combo_vfs_controller_candidates() -> List[Dict[str, Any]]:
    # Optional method-specific one-axis controller ranges inherited from the
    # original VFS-SPR++ tuning audit. They are only materialized for VFS heads.
    return [
        {"conflict_eta": 0.75},
        {"conflict_eta": 1.05},
        {"field_balance_eta": 0.08},
        {"field_balance_eta": 0.16},
        {"trust_region_min_deg": 6.0},
        {"trust_region_min_deg": 10.0},
        {"vulnerability_alpha": 0.30},
        {"vulnerability_alpha": 0.60},
    ]


def _canonicalize_candidate(candidate: Mapping[str, Any]) -> tuple[tuple[str, Any], ...]:
    items = []
    for k, v in sorted(dict(candidate).items()):
        if isinstance(v, float):
            v = round(v, 8)
        items.append((k, v))
    return tuple(items)


def _combo_tuning_candidates(method: str, *, include_vfs_controller: bool = False) -> List[Dict[str, Any]]:
    """Return a compact fair tuning grid for one composition method.

    The grid is deliberately one-axis around the paper defaults instead of a full
    Cartesian product. This keeps HPO budget bounded and avoids giving the new
    combination suite an unfair exhaustive search relative to the rest of the paper.
    """
    strategy_family = _combo_strategy_family(method)
    head_family = _combo_head_family(method)
    base_default = _combo_strategy_default(strategy_family)
    common_default = {"tau": 0.10, "head_lr_mult": 1.0}
    candidates: List[Dict[str, Any]] = []

    # Base replay/loss-family search at the default head setting.
    for base in _combo_strategy_candidates(strategy_family):
        cand = dict(base)
        cand.update(common_default)
        cand["composition_tuning_family"] = "base_strategy"
        candidates.append(cand)

    # Common classifier-side search at the base replay/loss default.
    for head in _combo_common_head_candidates():
        cand = dict(base_default)
        cand.update(head)
        cand["composition_tuning_family"] = "common_head"
        candidates.append(cand)

    # Method-specific VFS controller sensitivity, kept explicit in the metadata.
    if include_vfs_controller and head_family == "vfs_spr_pp":
        for ctrl in _combo_vfs_controller_candidates():
            cand = dict(base_default)
            cand.update(common_default)
            cand.update(ctrl)
            cand["composition_tuning_family"] = "vfs_controller"
            candidates.append(cand)

    unique: List[Dict[str, Any]] = []
    seen = set()
    for cand in candidates:
        key = _canonicalize_candidate({k: v for k, v in cand.items() if k != "composition_tuning_family"})
        if key in seen:
            continue
        seen.add(key)
        unique.append(cand)
    return unique


def _build_head_combo_tuning_runs(methods: Sequence[str], *, notes: str, suffix: str) -> List[RunSpec]:
    runs: List[RunSpec] = []
    for dataset_name, mem_size in HEAD_COMBO_TUNING_REP_BUDGETS.items():
        proto = _DATASET_PROTOCOLS[dataset_name]
        benchmark = _base_benchmark(dataset_name, "classIL")
        train_cfg: TrainCfg = proto["train_cfg"]
        for method in methods:
            candidates = _combo_tuning_candidates(method, include_vfs_controller=False)
            for idx, override in enumerate(candidates):
                # Start from the same frozen paper defaults used by the normal composition suite,
                # then overlay the bounded composition-tuning candidate.
                base_override = _combo_override_for(dataset_name, "classIL", method)
                materialized = dict(base_override)
                materialized.update({k: v for k, v in override.items() if k != "composition_tuning_family"})
                method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=True, tuning_override=materialized)
                method_cfg["composition_suite"] = suffix
                method_cfg["composition_tuning_stage"] = "search"
                method_cfg["tuning_stage"] = "search"
                method_cfg["composition_tuning_index"] = int(idx)
                method_cfg["composition_tuning_family"] = str(override.get("composition_tuning_family", "unknown"))
                method_cfg["composition_tuning_keys"] = ",".join(HEAD_COMBO_TUNING_KEYS)
                method_cfg["head_combo_tuning_keys"] = ",".join(HEAD_COMBO_TUNING_KEYS)
                method_cfg["representative_memory"] = int(mem_size)
                method_cfg["composition_intended_intervention"] = "tune_then_freeze_head_composition"
                for seed in SEEDS_TUNING:
                    runs.append(RunSpec(
                        run_name=_make_run_name(dataset_name, "classIL", method, mem_size, int(seed), suffix=f"{suffix}_tune{idx:03d}"),
                        benchmark=benchmark,
                        method=method,
                        seed=int(seed),
                        gpu_id=_default_gpu_id(),
                        feature_dim=int(proto["feature_dim"]),
                        backbone_name=str(proto["backbone_name"]),
                        train_cfg=train_cfg,
                        method_cfg=method_cfg,
                        notes=notes,
                    ))
    return runs


def _ensure_head_combo_tuning_manifest() -> Dict[str, Any]:
    latest_json = _latest_json_mtime(HEAD_COMBO_TUNING_JSON_ROOT)
    if _AUTO_TUNING_REFRESH and latest_json > 0 and (
        (not HEAD_COMBO_TUNING_MANIFEST_JSON.exists())
        or latest_json >= HEAD_COMBO_TUNING_MANIFEST_JSON.stat().st_mtime
    ):
        return select_head_combo_manifest_from_json(
            HEAD_COMBO_TUNING_JSON_ROOT,
            manifest_path=HEAD_COMBO_TUNING_MANIFEST_JSON,
            search_keys=HEAD_COMBO_TUNING_SEARCH_KEYS,
            method_allowlist=HEAD_ERACE_COMBO_METHODS + HEAD_DERPP_COMBO_METHODS,
        )
    return _load_json_if_exists(HEAD_COMBO_TUNING_MANIFEST_JSON)


def _head_combo_tuned_override_for(dataset_name: str, task_type: str, method: str) -> Dict[str, Any]:
    manifest = _ensure_head_combo_tuning_manifest()
    node = manifest.get(dataset_name, {}).get(task_type, {}).get(method, {})
    if isinstance(node, dict):
        override = node.get("override", {}) if "override" in node else node
        if isinstance(override, dict):
            return dict(override)
    return {}


def _build_head_composition_tuned_resweep_runs(methods: Sequence[str], *, notes: str, suffix: str) -> List[RunSpec]:
    runs: List[RunSpec] = []
    manifest = _ensure_head_combo_tuning_manifest()
    for dataset_name in ["SplitCIFAR100", "SplitTinyImageNet"]:
        proto = _DATASET_PROTOCOLS[dataset_name]
        benchmark = _base_benchmark(dataset_name, "classIL")
        train_cfg: TrainCfg = proto["train_cfg"]
        budgets: List[int] = list(proto["memory_budgets"])
        for method in methods:
            tuned_override = _head_combo_tuned_override_for(dataset_name, "classIL", method)
            for mem_size in budgets:
                override = _combo_override_for(dataset_name, "classIL", method)
                override.update(tuned_override)
                method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=True, tuning_override=override)
                method_cfg["composition_suite"] = suffix
                method_cfg["composition_tuning_stage"] = "tuned_resweep"
                method_cfg["tuning_stage"] = "tuned_resweep"
                method_cfg["composition_tuning_manifest"] = str(HEAD_COMBO_TUNING_MANIFEST_JSON)
                method_cfg["composition_tuning_manifest_found"] = bool(manifest)
                method_cfg["composition_intended_intervention"] = "classifier_head_realization_only_after_frozen_combo_tuning"
                for seed in SEEDS_MAIN:
                    runs.append(RunSpec(
                        run_name=_make_run_name(dataset_name, "classIL", method, mem_size, int(seed), suffix=suffix),
                        benchmark=benchmark,
                        method=method,
                        seed=int(seed),
                        gpu_id=_default_gpu_id(),
                        feature_dim=int(proto["feature_dim"]),
                        backbone_name=str(proto["backbone_name"]),
                        train_cfg=train_cfg,
                        method_cfg=method_cfg,
                        notes=notes,
                    ))
    return runs


def build_classil_head_erace_composition_tuning_runs() -> List[RunSpec]:
    return _build_head_combo_tuning_runs(
        HEAD_ERACE_COMBO_METHODS,
        notes="Representative-memory tuning for Section 3.1 ER-ACE + controlled head realization.",
        suffix="erace_hcombo_tuning",
    )


def build_classil_head_derpp_composition_tuning_runs() -> List[RunSpec]:
    return _build_head_combo_tuning_runs(
        HEAD_DERPP_COMBO_METHODS,
        notes="Representative-memory tuning for Section 3.2 DER++ + controlled head realization.",
        suffix="derpp_hcombo_tuning",
    )


def build_classil_head_combo_tuning_runs() -> List[RunSpec]:
    return _build_head_combo_tuning_runs(
        HEAD_COMBO_ALL_METHODS,
        notes="Representative-memory tuning for both Section 3.1 and Section 3.2 head-composition suites.",
        suffix="frontier_hcombo_tuning",
    )


def build_classil_head_erace_composition_tuned_resweep_runs() -> List[RunSpec]:
    return _build_head_composition_tuned_resweep_runs(
        HEAD_ERACE_COMBO_METHODS,
        notes="Frozen full-grid resweep for Section 3.1 after head-composition tuning.",
        suffix="erace_hcombo_tuned",
    )


def build_classil_head_derpp_composition_tuned_resweep_runs() -> List[RunSpec]:
    return _build_head_composition_tuned_resweep_runs(
        HEAD_DERPP_COMBO_METHODS,
        notes="Frozen full-grid resweep for Section 3.2 after head-composition tuning.",
        suffix="derpp_hcombo_tuned",
    )


def build_classil_head_combo_tuned_frontier_runs() -> List[RunSpec]:
    return _build_head_composition_tuned_resweep_runs(
        HEAD_COMBO_ALL_METHODS,
        notes="Combined 3.1+3.2 full-grid resweep after representative-memory head-composition tuning.",
        suffix="frontier_hcombo_tuned",
    )


def build_debug_runs() -> List[RunSpec]:
    runs = _build_runs(dataset_names=["SplitCIFAR100"], task_type="classIL", methods=["spr", "cosine_er", "er"], seeds=SEEDS_FAST_DEBUG, notes="Fast smoke-test runs.")
    out: List[RunSpec] = []
    for spec in runs:
        method_cfg = dict(spec.method_cfg)
        if "mem_size" in method_cfg and method_cfg["mem_size"] is not None:
            method_cfg["mem_size"] = 200
        if "replay_batch_size" in method_cfg:
            method_cfg["replay_batch_size"] = 32
        if "batch_size_mem" in method_cfg and method_cfg["batch_size_mem"] is not None:
            method_cfg["batch_size_mem"] = min(int(method_cfg["batch_size_mem"]), 32)
        small_train = replace(spec.train_cfg, epochs_per_exp=1, train_mb_size=32, eval_mb_size=64, num_workers=0, scheduler=SchedulerCfg(name="none"))
        out.append(replace(spec, run_name=spec.run_name + "_debug", gpu_id=_default_gpu_id(), train_cfg=small_train, method_cfg=build_method_cfg(spec.method, method_cfg.get("mem_size"), small_train, tuning_override=method_cfg)))
    return out


def retained_targets_for(dataset_name: str) -> List[float]:
    return list(_DATASET_PROTOCOLS[dataset_name]["retained_targets"])


def dataset_root_for(dataset_name: str) -> Path:
    return Path(_DATASET_PROTOCOLS[dataset_name]["dataset_root"])


def ensure_output_dirs() -> None:
    for path in [DATA_ROOT, OUTPUT_ROOT, RESULTS_ROOT, RESULTS_JSON_ROOT, RESULTS_CSV_ROOT, PLOTS_ROOT, LOG_ROOT, CACHE_ROOT, FAIL_ROOT, LOCK_ROOT]:
        path.mkdir(parents=True, exist_ok=True)


def limit_runs_by_indices(runs: Sequence[RunSpec], keep_indices: Iterable[int]) -> List[RunSpec]:
    keep = set(int(i) for i in keep_indices)
    return [spec for idx, spec in enumerate(runs) if idx in keep]


import json

# =========================
# Paper baseline / VFS tuning and frozen resweep builders
# =========================

PAPER_BASELINE_TUNING_OUTPUT_DIR = Path(
    os.getenv("CG_PAPER_TUNING_DIR", CONFIG_ROOT / "paper_tuning")
).expanduser().resolve()
PAPER_BASELINE_FROZEN_MANIFEST_JSON = PAPER_BASELINE_TUNING_OUTPUT_DIR / "paper_baseline_frozen_manifest.json"
PAPER_VFS_FROZEN_MANIFEST_JSON = PAPER_BASELINE_TUNING_OUTPUT_DIR / "paper_vfs_frozen_manifest.json"
PAPER_TUNING_JSON_ROOT = RESULTS_JSON_ROOT
_BASELINE_SEARCH_KEYS = {
    "er_ace": ("batch_size_mem",),
    "derpp": ("alpha", "beta", "batch_size_mem"),
    "mir": ("batch_size_mem", "subsample"),
}
_VFS_TUNING_AXES = ("conflict_eta", "field_balance_eta", "trust_region_min_deg", "vulnerability_alpha")
_AUTO_TUNING_REFRESH = os.getenv("CG_AUTO_TUNING_REFRESH", "0") not in {"0", "false", "False"}




def _load_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists() or not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except Exception:
        return {}


def _ensure_paper_baseline_manifest() -> Dict[str, Any]:
    latest_json = _latest_json_mtime(PAPER_TUNING_JSON_ROOT)
    if _AUTO_TUNING_REFRESH and latest_json > 0 and (
        (not PAPER_BASELINE_FROZEN_MANIFEST_JSON.exists())
        or latest_json >= PAPER_BASELINE_FROZEN_MANIFEST_JSON.stat().st_mtime
    ):
        return select_baseline_manifest_from_json(
            PAPER_TUNING_JSON_ROOT,
            manifest_path=PAPER_BASELINE_FROZEN_MANIFEST_JSON,
            search_keys=_BASELINE_SEARCH_KEYS,
        )
    return _load_json_if_exists(PAPER_BASELINE_FROZEN_MANIFEST_JSON)


def _ensure_paper_vfs_manifest() -> Dict[str, Any]:
    base_defaults = build_method_cfg(
        "vfs_spr_pp",
        _DATASET_PROTOCOLS["SplitCIFAR100"]["memory_budgets"][2],
        _DATASET_PROTOCOLS["SplitCIFAR100"]["train_cfg"],
        use_tuned_defaults=True,
    )
    latest_json = _latest_json_mtime(PAPER_TUNING_JSON_ROOT)
    if _AUTO_TUNING_REFRESH and latest_json > 0 and (
        (not PAPER_VFS_FROZEN_MANIFEST_JSON.exists())
        or latest_json >= PAPER_VFS_FROZEN_MANIFEST_JSON.stat().st_mtime
    ):
        return select_vfs_manifest_from_json(
            PAPER_TUNING_JSON_ROOT,
            manifest_path=PAPER_VFS_FROZEN_MANIFEST_JSON,
            base_override=base_defaults,
            axis_names=_VFS_TUNING_AXES,
        )
    return _load_json_if_exists(PAPER_VFS_FROZEN_MANIFEST_JSON)


def _paper_override_for(dataset_name: str, task_type: str, method: str) -> Dict[str, Any]:
    canonical = canonical_method(method)
    if task_type == "classIL" and canonical in _BASELINE_SEARCH_KEYS:
        manifest = _ensure_paper_baseline_manifest()
        node = manifest.get(dataset_name, {}).get(task_type, {}).get(canonical, {})
        if isinstance(node, dict):
            override = node.get("override", {}) if "override" in node else node
            if isinstance(override, dict):
                return dict(override)
    if canonical == "vfs_spr_pp":
        manifest = _ensure_paper_vfs_manifest()
        node = manifest.get(dataset_name) or manifest.get("global") or {}
        if isinstance(node, dict):
            override = node.get("override", {}) if "override" in node else node
            if isinstance(override, dict):
                # only keep true hyperparameter overrides, not bookkeeping
                return {k: v for k, v in override.items() if k not in {"paper_protocol_name", "paper_protocol_version", "avalanche_version_pin", "protocol_source", "tuning_source", "exploratory_overrides_enabled", "mem_size", "replay_batch_size", "batch_size_mem", "max_geometry_samples", "probe_per_class"}}
    return {}

def build_baseline_tuning_runs() -> List[RunSpec]:
    runs: List[RunSpec] = []
    search_spaces: Dict[str, List[Dict[str, Any]]] = {
        "er_ace": [
            {"batch_size_mem": 32},
            {"batch_size_mem": 64},
            {"batch_size_mem": 128},
        ],
        "derpp": [
            {"alpha": 0.05, "beta": 0.3, "batch_size_mem": 64},
            {"alpha": 0.10, "beta": 0.5, "batch_size_mem": 64},
            {"alpha": 0.30, "beta": 0.5, "batch_size_mem": 64},
            {"alpha": 0.10, "beta": 1.0, "batch_size_mem": 64},
            {"alpha": 0.10, "beta": 0.5, "batch_size_mem": 32},
            {"alpha": 0.10, "beta": 0.5, "batch_size_mem": 128},
        ],
        "mir": [
            {"batch_size_mem": 64, "subsample": 128},
            {"batch_size_mem": 64, "subsample": 256},
            {"batch_size_mem": 64, "subsample": 512},
        ],
    }
    rep_budgets = {"SplitCIFAR100": 1000, "SplitTinyImageNet": 2000}
    for dataset_name, mem_size in rep_budgets.items():
        proto = _DATASET_PROTOCOLS[dataset_name]
        benchmark = _base_benchmark(dataset_name, "classIL")
        train_cfg: TrainCfg = proto["train_cfg"]
        for method, overrides in search_spaces.items():
            for idx, override in enumerate(overrides):
                method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=False, tuning_override=override)
                method_cfg["tuning_stage"] = "search"
                method_cfg["tuning_index"] = idx
                method_cfg["representative_memory"] = mem_size
                runs.append(RunSpec(
                    run_name=_make_run_name(dataset_name, "classIL", method, mem_size, SEEDS_TUNING[0], suffix=f"btune{idx:03d}"),
                    benchmark=benchmark,
                    method=method,
                    seed=int(SEEDS_TUNING[0]),
                    gpu_id=_default_gpu_id(),
                    feature_dim=int(proto["feature_dim"]),
                    backbone_name=str(proto["backbone_name"]),
                    train_cfg=train_cfg,
                    method_cfg=method_cfg,
                    notes="Paper baseline tuning search at the representative Class-IL memory setting.",
                ))
    return runs


def build_baseline_resweep_frozen_runs() -> List[RunSpec]:
    runs: List[RunSpec] = []
    manifest: Dict[str, Any] = {}
    methods = ["er", "er_ace", "derpp", "mir"]
    for dataset_name in ["SplitCIFAR100", "SplitTinyImageNet"]:
        proto = _DATASET_PROTOCOLS[dataset_name]
        budgets = list(proto["memory_budgets"])
        train_cfg: TrainCfg = proto["train_cfg"]
        for task_type in ["classIL"]:
            benchmark = _base_benchmark(dataset_name, task_type)
            for method in methods:
                manifest.setdefault(dataset_name, {}).setdefault(task_type, {})[method] = build_method_cfg(method, budgets[0] if method != "er" else budgets[0], train_cfg, use_tuned_defaults=True)
                for mem_size in budgets:
                    auto_override = _paper_override_for(dataset_name, "classIL", method)
                    method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=True, tuning_override=auto_override)
                    method_cfg["tuning_stage"] = "frozen_resweep"
                    for seed in SEEDS_MAIN:
                        runs.append(RunSpec(
                            run_name=_make_run_name(dataset_name, task_type, method, mem_size, seed, suffix="bfrozen"),
                            benchmark=benchmark,
                            method=method,
                            seed=int(seed),
                            gpu_id=_default_gpu_id(),
                            feature_dim=int(proto["feature_dim"]),
                            backbone_name=str(proto["backbone_name"]),
                            train_cfg=train_cfg,
                            method_cfg=method_cfg,
                            notes="Paper baseline frozen full-grid resweep after representative-memory tuning.",
                        ))
    PAPER_BASELINE_TUNING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_BASELINE_FROZEN_MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return runs


def build_vfs_tuning_runs() -> List[RunSpec]:
    runs: List[RunSpec] = []
    dataset_name = "SplitCIFAR100"
    mem_size = 1000
    proto = _DATASET_PROTOCOLS[dataset_name]
    benchmark = _base_benchmark(dataset_name, "classIL")
    train_cfg: TrainCfg = proto["train_cfg"]
    sweeps: List[tuple[str, List[float]]] = [
        ("conflict_eta", [0.75, 0.90, 1.05]),
        ("field_balance_eta", [0.08, 0.12, 0.16]),
        ("trust_region_min_deg", [6.0, 8.0, 10.0]),
        ("vulnerability_alpha", [0.30, 0.45, 0.60]),
    ]
    for axis, values in sweeps:
        for idx, value in enumerate(values):
            override = {axis: value}
            method_cfg = build_method_cfg("vfs_spr_pp", mem_size, train_cfg, use_tuned_defaults=True, tuning_override=override)
            method_cfg["tuning_stage"] = "search"
            method_cfg["tuning_axis"] = axis
            method_cfg["tuning_index"] = idx
            runs.append(RunSpec(
                run_name=_make_run_name(dataset_name, "classIL", "vfs_spr_pp", mem_size, SEEDS_TUNING[0], suffix=f"vtune_{axis}_{idx}"),
                benchmark=benchmark,
                method="vfs_spr_pp",
                seed=int(SEEDS_TUNING[0]),
                gpu_id=_default_gpu_id(),
                feature_dim=int(proto["feature_dim"]),
                backbone_name=str(proto["backbone_name"]),
                train_cfg=train_cfg,
                method_cfg=method_cfg,
                notes="Representative-memory VFS-SPR++ sensitivity search.",
            ))
    return runs


def build_vfs_resweep_frozen_runs() -> List[RunSpec]:
    runs: List[RunSpec] = []
    manifest: Dict[str, Any] = {}
    for dataset_name in ["SplitCIFAR100", "SplitTinyImageNet"]:
        proto = _DATASET_PROTOCOLS[dataset_name]
        budgets = list(proto["memory_budgets"])
        train_cfg: TrainCfg = proto["train_cfg"]
        benchmark = _base_benchmark(dataset_name, "classIL")
        auto_override = _paper_override_for(dataset_name, "classIL", "vfs_spr_pp")
        manifest[dataset_name] = {"override": dict(auto_override)}
        for mem_size in budgets:
            method_cfg = build_method_cfg("vfs_spr_pp", mem_size, train_cfg, use_tuned_defaults=True, tuning_override=auto_override)
            method_cfg["tuning_stage"] = "frozen_resweep"
            for seed in SEEDS_MAIN:
                runs.append(RunSpec(
                    run_name=_make_run_name(dataset_name, "classIL", "vfs_spr_pp", mem_size, seed, suffix="vfrozen"),
                    benchmark=benchmark,
                    method="vfs_spr_pp",
                    seed=int(seed),
                    gpu_id=_default_gpu_id(),
                    feature_dim=int(proto["feature_dim"]),
                    backbone_name=str(proto["backbone_name"]),
                    train_cfg=train_cfg,
                    method_cfg=method_cfg,
                    notes="Frozen full-grid VFS-SPR++ resweep after representative-memory tuning.",
                ))
    PAPER_BASELINE_TUNING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PAPER_VFS_FROZEN_MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return runs

# =========================
# Mechanism-baseline preset-driven tuning / resweep builders
# =========================

MECHANISM_CORE_METHODS: List[str] = ["er", "cosine_er"]
MECHANISM_BOUNDARY_METHODS: List[str] = ["er_ace", "derpp", "mir"]
MECHANISM_EXTRA_RESWEEP_METHODS: List[str] = []

MECHANISM_BASELINE_OUTPUT_DIR = OUTPUT_ROOT / "mechanism_baseline_tuning"
MECHANISM_BASELINE_BEST_JSON = MECHANISM_BASELINE_OUTPUT_DIR / "mechanism_baseline_best_configs.json"
MECHANISM_BASELINE_RESWEEP_MANIFEST_JSON = MECHANISM_BASELINE_OUTPUT_DIR / "mechanism_baseline_resweep_manifest.json"

_MECHANISM_TRAIN_SWEEPS: Dict[str, List[Dict[str, Any]]] = {
    "SplitCIFAR10": [
        {
            "tag": "base",
            "epochs_per_exp": 20,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.03, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 20, "eta_min": 1e-5},
        },
        {
            "tag": "lr005",
            "epochs_per_exp": 20,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.05, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 20, "eta_min": 1e-5},
        },
    ],
    "SplitCIFAR100": [
        {
            "tag": "base",
            "epochs_per_exp": 20,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.03, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 50, "eta_min": 1e-5},
        },
        {
            "tag": "lr005",
            "epochs_per_exp": 20,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.05, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 50, "eta_min": 1e-5},
        },
        {
            "tag": "lr001",
            "epochs_per_exp": 20,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.01, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 50, "eta_min": 1e-5},
        },
        {
            "tag": "wd5e4",
            "epochs_per_exp": 20,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.03, "weight_decay": 5e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 50, "eta_min": 1e-5},
        },
        {
            "tag": "ep30",
            "epochs_per_exp": 30,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.03, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 60, "eta_min": 1e-5},
        },
    ],
    "SplitTinyImageNet": [
        {
            "tag": "base",
            "epochs_per_exp": 50,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.03, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 50, "eta_min": 1e-5},
        },
        {
            "tag": "lr005",
            "epochs_per_exp": 50,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.05, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 50, "eta_min": 1e-5},
        },
        {
            "tag": "lr001",
            "epochs_per_exp": 50,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.01, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 50, "eta_min": 1e-5},
        },
        {
            "tag": "wd5e4",
            "epochs_per_exp": 50,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.03, "weight_decay": 5e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 50, "eta_min": 1e-5},
        },
        {
            "tag": "ep70",
            "epochs_per_exp": 70,
            "train_mb_size": 64,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.03, "weight_decay": 2e-4, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 70, "eta_min": 1e-5},
        },
    ],
    "SplitMNIST": [
        {
            "tag": "base",
            "epochs_per_exp": 10,
            "train_mb_size": 128,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.03, "weight_decay": 0.0, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 10, "eta_min": 1e-5},
        },
        {
            "tag": "lr01",
            "epochs_per_exp": 10,
            "train_mb_size": 128,
            "eval_mb_size": 256,
            "optimizer": {"name": "sgd", "lr": 0.01, "weight_decay": 0.0, "momentum": 0.9, "nesterov": False},
            "scheduler": {"name": "cosine", "t_max_epochs": 10, "eta_min": 1e-5},
        },
    ],
}

_MECHANISM_METHOD_SWEEPS: Dict[str, List[Dict[str, Any]]] = {
    "er": [
        {"storage_policy": "class_balanced", "replay_batch_size": "half_mb"},
        {"storage_policy": "class_balanced", "replay_batch_size": "same_mb"},
        {"storage_policy": "class_balanced", "replay_batch_size": "double_mb"},
        {"storage_policy": "experience_balanced", "replay_batch_size": "half_mb"},
        {"storage_policy": "experience_balanced", "replay_batch_size": "same_mb"},
        {"storage_policy": "experience_balanced", "replay_batch_size": "double_mb"},
    ],
    "cosine_er": [
        {"tau": 0.05, "storage_policy": "class_balanced", "replay_batch_size": "same_mb"},
        {"tau": 0.10, "storage_policy": "class_balanced", "replay_batch_size": "same_mb"},
        {"tau": 0.20, "storage_policy": "class_balanced", "replay_batch_size": "same_mb"},
        {"tau": 0.05, "storage_policy": "class_balanced", "replay_batch_size": "half_mb"},
        {"tau": 0.10, "storage_policy": "experience_balanced", "replay_batch_size": "same_mb"},
        {"tau": 0.20, "storage_policy": "experience_balanced", "replay_batch_size": "double_mb"},
    ],
    "er_ace": [
        {"batch_size_mem": "half_mb"},
        {"batch_size_mem": "same_mb"},
        {"batch_size_mem": "double_mb"},
    ],
    "derpp": [
        {"alpha": 0.05, "beta": 0.3, "batch_size_mem": "same_mb"},
        {"alpha": 0.10, "beta": 0.5, "batch_size_mem": "same_mb"},
        {"alpha": 0.30, "beta": 0.5, "batch_size_mem": "same_mb"},
        {"alpha": 0.10, "beta": 1.0, "batch_size_mem": "same_mb"},
        {"alpha": 0.10, "beta": 0.5, "batch_size_mem": "half_mb"},
    ],
    "mir": [
        {"batch_size_mem": "half_mb", "subsample": 128},
        {"batch_size_mem": "same_mb", "subsample": 256},
        {"batch_size_mem": "same_mb", "subsample": 512},
        {"batch_size_mem": "double_mb", "subsample": 512},
    ],
}


def _mechanism_train_cfg_from_variant(base_train_cfg: TrainCfg, variant: Mapping[str, Any]) -> TrainCfg:
    opt = variant.get("optimizer", {})
    sch = variant.get("scheduler", {})
    return TrainCfg(
        epochs_per_exp=int(variant.get("epochs_per_exp", base_train_cfg.epochs_per_exp)),
        train_mb_size=int(variant.get("train_mb_size", base_train_cfg.train_mb_size)),
        eval_mb_size=int(variant.get("eval_mb_size", base_train_cfg.eval_mb_size)),
        num_workers=int(variant.get("num_workers", base_train_cfg.num_workers)),
        optimizer=OptimizerCfg(
            name=str(opt.get("name", base_train_cfg.optimizer.name)),
            lr=float(opt.get("lr", base_train_cfg.optimizer.lr)),
            weight_decay=float(opt.get("weight_decay", base_train_cfg.optimizer.weight_decay)),
            momentum=float(opt.get("momentum", base_train_cfg.optimizer.momentum)),
            nesterov=bool(opt.get("nesterov", base_train_cfg.optimizer.nesterov)),
        ),
        scheduler=SchedulerCfg(
            name=str(sch.get("name", base_train_cfg.scheduler.name)),
            t_max_epochs=int(sch.get("t_max_epochs", base_train_cfg.scheduler.t_max_epochs)),
            eta_min=float(sch.get("eta_min", base_train_cfg.scheduler.eta_min)),
            milestones=tuple(int(x) for x in sch.get("milestones", base_train_cfg.scheduler.milestones)),
            gamma=float(sch.get("gamma", base_train_cfg.scheduler.gamma)),
        ),
        gradient_clip_norm=base_train_cfg.gradient_clip_norm,
        amp=base_train_cfg.amp,
        pin_memory=base_train_cfg.pin_memory,
    )


def _mechanism_resolve_relative(value: Any, train_mb_size: int, mem_size: int | None) -> Any:
    if value == "half_mb":
        return max(int(train_mb_size) // 2, 1)
    if value == "same_mb":
        return int(train_mb_size)
    if value == "double_mb":
        out = int(train_mb_size) * 2
        if mem_size is not None:
            out = min(out, int(mem_size))
        return max(out, 1)
    return value


def _mechanism_materialize_override(override: Mapping[str, Any], train_mb_size: int, mem_size: int | None) -> Dict[str, Any]:
    return {k: _mechanism_resolve_relative(v, train_mb_size, mem_size) for k, v in override.items()}


def _mechanism_parse_best_value(key: str, value: Any) -> Any:
    if key == "storage_policy":
        return str(value)
    if key in {"replay_batch_size", "batch_size_mem", "subsample"}:
        return int(float(value))
    return float(value)


def _build_mechanism_baseline_tuning_runs() -> List[RunSpec]:
    runs: List[RunSpec] = []
    methods = MECHANISM_CORE_METHODS + MECHANISM_BOUNDARY_METHODS
    for dataset_name in ["SplitCIFAR10", "SplitCIFAR100", "SplitTinyImageNet", "SplitMNIST"]:
        proto = _DATASET_PROTOCOLS[dataset_name]
        base_train_cfg: TrainCfg = proto["train_cfg"]
        tuning_budget = int(proto["tuning_budget"])
        for task_type in ["taskIL", "classIL"]:
            benchmark = _base_benchmark(dataset_name, task_type)
            for method in methods:
                for train_variant in _MECHANISM_TRAIN_SWEEPS[dataset_name]:
                    train_cfg = _mechanism_train_cfg_from_variant(base_train_cfg, train_variant)
                    for cfg_id, override in enumerate(_MECHANISM_METHOD_SWEEPS[method]):
                        materialized = _mechanism_materialize_override(override, train_cfg.train_mb_size, tuning_budget)
                        method_cfg = build_method_cfg(method, tuning_budget, train_cfg, use_tuned_defaults=False, tuning_override=materialized)
                        for seed in SEEDS_TUNING:
                            suffix = f"mech_{train_variant['tag']}_cfg{cfg_id:03d}"
                            runs.append(RunSpec(
                                run_name=_make_run_name(dataset_name, task_type, method, tuning_budget, seed, suffix=suffix),
                                benchmark=benchmark,
                                method=method,
                                seed=int(seed),
                                gpu_id=_default_gpu_id(),
                                feature_dim=int(proto["feature_dim"]),
                                backbone_name=str(proto["backbone_name"]),
                                train_cfg=train_cfg,
                                method_cfg=method_cfg,
                                notes="Mechanism-baseline tuning search preset-driven runs.",
                            ))
    return runs


def _build_mechanism_baseline_resweep_runs(best_json_path: Path | None = None) -> List[RunSpec]:
    best_json_path = MECHANISM_BASELINE_BEST_JSON if best_json_path is None else Path(best_json_path)
    if not best_json_path.exists():
        raise FileNotFoundError(f"Mechanism baseline best-config JSON not found: {best_json_path}")
    payload = json.loads(best_json_path.read_text(encoding="utf-8"))
    runs: List[RunSpec] = []
    manifest: Dict[str, Any] = {}
    target_methods = MECHANISM_CORE_METHODS + MECHANISM_EXTRA_RESWEEP_METHODS
    for dataset_name in ["SplitCIFAR10", "SplitCIFAR100", "SplitTinyImageNet", "SplitMNIST"]:
        proto = _DATASET_PROTOCOLS[dataset_name]
        budgets = list(proto["memory_budgets"])
        base_train_cfg: TrainCfg = proto["train_cfg"]
        for task_type in ["taskIL", "classIL"]:
            benchmark = _base_benchmark(dataset_name, task_type)
            for method in target_methods:
                entry = payload.get(dataset_name, {}).get(task_type, {}).get(method)
                if entry is None:
                    continue
                block = entry["train_cfg"]
                train_cfg = _mechanism_train_cfg_from_variant(base_train_cfg, {
                    "epochs_per_exp": int(block["epochs_per_exp"]),
                    "train_mb_size": int(block["train_mb_size"]),
                    "eval_mb_size": int(block.get("eval_mb_size", base_train_cfg.eval_mb_size)),
                    "optimizer": {
                        "name": base_train_cfg.optimizer.name,
                        "lr": float(block["lr"]),
                        "weight_decay": float(block["weight_decay"]),
                        "momentum": base_train_cfg.optimizer.momentum,
                        "nesterov": base_train_cfg.optimizer.nesterov,
                    },
                    "scheduler": {
                        "name": base_train_cfg.scheduler.name,
                        "t_max_epochs": max(int(block["epochs_per_exp"]), base_train_cfg.scheduler.t_max_epochs),
                        "eta_min": base_train_cfg.scheduler.eta_min,
                        "milestones": list(base_train_cfg.scheduler.milestones),
                        "gamma": base_train_cfg.scheduler.gamma,
                    },
                })
                raw_override = {k: _mechanism_parse_best_value(k, v) for k, v in entry.get("method_cfg", {}).items()}
                manifest.setdefault(dataset_name, {}).setdefault(task_type, {})[method] = {
                    "train_cfg": entry["train_cfg"],
                    "method_cfg": raw_override,
                    "budgets": budgets,
                }
                for mem_size in budgets:
                    method_cfg = build_method_cfg(method, mem_size, train_cfg, use_tuned_defaults=False, tuning_override=raw_override)
                    for seed in SEEDS_MAIN:
                        runs.append(RunSpec(
                            run_name=_make_run_name(dataset_name, task_type, method, mem_size, seed, suffix="mech_bestcfg"),
                            benchmark=benchmark,
                            method=method,
                            seed=int(seed),
                            gpu_id=_default_gpu_id(),
                            feature_dim=int(proto["feature_dim"]),
                            backbone_name=str(proto["backbone_name"]),
                            train_cfg=train_cfg,
                            method_cfg=method_cfg,
                            notes="Mechanism-baseline full memory resweep from preset-driven best configs.",
                        ))
    MECHANISM_BASELINE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MECHANISM_BASELINE_RESWEEP_MANIFEST_JSON.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return runs


def build_mechanism_baseline_runs(search_stage: str = "tune") -> List[RunSpec]:
    stage = str(search_stage).lower().strip()
    if stage == "tune":
        return _build_mechanism_baseline_tuning_runs()
    if stage == "resweep":
        return _build_mechanism_baseline_resweep_runs()
    raise KeyError(f"Unknown mechanism-baseline search stage: {search_stage}")
