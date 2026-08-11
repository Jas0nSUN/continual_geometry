from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _AvalanchePlaceholder:
    def __init__(self, *args, **kwargs):
        raise RuntimeError(
            "Avalanche is required to instantiate training strategies. Install avalanche-lib before executing training suites."
        )


try:
    from avalanche.core import SupervisedPlugin as _AvalancheSupervisedPlugin
except Exception:
    class _AvalancheSupervisedPlugin:
        def __init__(self, *args, **kwargs):
            super().__init__()


try:
    from avalanche.training.templates import SupervisedTemplate as _AvalancheSupervisedTemplate
except Exception:
    class _AvalancheSupervisedTemplate(_AvalanchePlaceholder):
        pass


SupervisedPlugin = _AvalancheSupervisedPlugin
SupervisedTemplate = _AvalancheSupervisedTemplate


def _require_avalanche_training():
    try:
        from avalanche.training.plugins import ReplayPlugin
        from avalanche.training.storage_policy import ClassBalancedBuffer, ExperienceBalancedBuffer
        from avalanche.training.templates import SupervisedTemplate
        return ReplayPlugin, ClassBalancedBuffer, ExperienceBalancedBuffer, SupervisedTemplate
    except Exception as e:
        raise RuntimeError(
            "Avalanche is required to instantiate training strategies. Install avalanche-lib before executing training suites."
        ) from e

from continual_geometry.core import mask_logits_task_il
from continual_geometry.models import BaseCLModel
from continual_geometry.presets import RunSpec, canonical_method


def _training_module():
    try:
        import avalanche.training as T
    except Exception as e:
        raise RuntimeError(
            "Avalanche is required to instantiate training strategies. Install avalanche-lib before executing training suites."
        ) from e
    return T


def _build_storage_policy(policy_name: str, mem_size: int):
    _ReplayPlugin, ClassBalancedBuffer, ExperienceBalancedBuffer, _SupervisedTemplate = _require_avalanche_training()
    name = str(policy_name).lower()
    if name == "class_balanced":
        return ClassBalancedBuffer(max_size=int(mem_size), adaptive_size=True)
    if name == "experience_balanced":
        return ExperienceBalancedBuffer(max_size=int(mem_size), adaptive_size=True)
    raise KeyError(f"Unsupported storage policy: {policy_name}")


class TaskILMaskPlugin(SupervisedPlugin):
    def __init__(self, task_classes_map: Dict[int, List[int]]):
        super().__init__()
        self.task_classes_map = {int(k): [int(v) for v in vals] for k, vals in task_classes_map.items()}

    def before_training(self, strategy, **kwargs):
        self._patch_criterion(strategy)

    def before_training_exp(self, strategy, **kwargs):
        self._patch_criterion(strategy)

    def _patch_criterion(self, strategy):
        if getattr(strategy, "_taskil_mask_installed", False):
            return

        def _criterion(self_):
            logits = self_.mb_output
            y = self_.mb_y
            task_ids = self_.mb_task_id
            if task_ids is None:
                return F.cross_entropy(logits, y)
            if not torch.is_tensor(task_ids):
                task_ids_t = torch.as_tensor(task_ids, device=y.device)
            else:
                task_ids_t = task_ids.to(y.device)
            losses = []
            for task_id in task_ids_t.unique().tolist():
                task_id = int(task_id)
                mask = task_ids_t == task_id
                logits_sub, y_sub = mask_logits_task_il(logits[mask], y[mask], self.task_classes_map[task_id])
                losses.append(F.cross_entropy(logits_sub, y_sub))
            return torch.stack(losses).mean() if losses else F.cross_entropy(logits, y)

        strategy.criterion = _criterion.__get__(strategy, type(strategy))
        strategy._taskil_mask_installed = True


class ManagedReplayStrategy(SupervisedTemplate):
    def __init__(self, *, model: BaseCLModel, optimizer, mem_size: int, replay_batch_size: Optional[int], storage_policy_name: str, train_mb_size: int, train_epochs: int, eval_mb_size: int, device, plugins: Optional[List[SupervisedPlugin]] = None):
        ReplayPlugin, _ClassBalancedBuffer, _ExperienceBalancedBuffer, _SupervisedTemplate = _require_avalanche_training()
        strategy_plugins = list(plugins) if plugins is not None else []
        rp = ReplayPlugin(mem_size=int(mem_size), batch_size=None, batch_size_mem=None if replay_batch_size is None else int(replay_batch_size), task_balanced_dataloader=False, storage_policy=_build_storage_policy(storage_policy_name, int(mem_size)))
        strategy_plugins.append(rp)
        super().__init__(model=model, optimizer=optimizer, criterion=nn.CrossEntropyLoss(), train_mb_size=int(train_mb_size), train_epochs=int(train_epochs), eval_mb_size=int(eval_mb_size), device=device, plugins=strategy_plugins, evaluator=None, eval_every=-1)

    def optimizer_step(self, **kwargs):
        if hasattr(self.model, "before_optimizer_step_"):
            self.model.before_optimizer_step_(optimizer=self.optimizer)
        super().optimizer_step(**kwargs)
        if hasattr(self.model, "after_optimizer_step_"):
            self.model.after_optimizer_step_(optimizer=self.optimizer)
        elif hasattr(self.model, "retract_head_"):
            self.model.retract_head_()


class ClassILAgeSPRPlugin(SupervisedPlugin):
    def __init__(self):
        super().__init__()

    def before_training(self, strategy, **kwargs):
        self._patch_criterion(strategy)

    def before_training_exp(self, strategy, **kwargs):
        self._patch_criterion(strategy)
        exp = getattr(strategy, 'experience', None)
        model = getattr(strategy, 'model', None)
        if model is not None and hasattr(model, 'advance_class_ages_') and exp is not None:
            try:
                model.advance_class_ages_(getattr(exp, 'classes_in_this_experience', []))
            except Exception:
                pass

    def after_training_exp(self, strategy, **kwargs):
        model = getattr(strategy, 'model', None)
        if model is not None and hasattr(model, 'snapshot_anchor_reference_'):
            try:
                model.snapshot_anchor_reference_()
            except Exception:
                pass

    def _patch_criterion(self, strategy):
        if getattr(strategy, '_classil_age_spr_installed', False):
            return

        def _criterion(self_):
            logits = self_.mb_output
            y = self_.mb_y
            model = self_.model
            conflict_surgery = bool(getattr(model, 'conflict_surgery', False))
            if hasattr(model, 'update_score_field_state_'):
                model.update_score_field_state_(logits, y)
            if conflict_surgery and hasattr(model, 'prepare_conflict_state_'):
                model.prepare_conflict_state_(y)
            used_logits = logits
            if (not conflict_surgery) and hasattr(model, 'apply_negative_damping_to_logits'):
                used_logits = model.apply_negative_damping_to_logits(logits, y)
            losses = F.cross_entropy(used_logits, y, reduction="none")
            if (not conflict_surgery) and hasattr(model, 'replay_sample_weights'):
                weights = model.replay_sample_weights(y).to(losses.device, losses.dtype)
                if weights.numel() == losses.numel():
                    losses = losses * weights
            loss = losses.mean()
            if hasattr(model, 'score_balance_regularizer'):
                loss = loss + model.score_balance_regularizer(used_logits, y)
            if hasattr(model, 'anchor_regularizer'):
                loss = loss + model.anchor_regularizer()
            if (not conflict_surgery) and hasattr(model, 'soft_dominance_regularizer'):
                loss = loss + model.soft_dominance_regularizer(used_logits, y)
            return loss

        strategy.criterion = _criterion.__get__(strategy, type(strategy))
        strategy._classil_age_spr_installed = True


class OptimizerHeadLifecyclePlugin(SupervisedPlugin):
    """Wrap optimizer.step so official Avalanche strategies respect custom head realization.

    ManagedReplayStrategy already calls these hooks. This plugin is only used for
    composition suites that instantiate official ER-ACE / DER / DER++ strategies
    with a custom cosine/prototype head.
    """

    def __init__(self):
        super().__init__()

    def before_training(self, strategy, **kwargs):
        self._patch_optimizer(strategy)

    def before_training_exp(self, strategy, **kwargs):
        self._patch_optimizer(strategy)

    def _patch_optimizer(self, strategy) -> None:
        optimizer = getattr(strategy, "optimizer", None)
        if optimizer is None or getattr(optimizer, "_cg_head_lifecycle_wrapped", False):
            return
        original_step = optimizer.step

        def _wrapped_step(*args, **kwargs):
            model = getattr(strategy, "model", None)
            if model is not None and hasattr(model, "before_optimizer_step_"):
                model.before_optimizer_step_(optimizer=optimizer)
            out = original_step(*args, **kwargs)
            model = getattr(strategy, "model", None)
            if model is not None and hasattr(model, "after_optimizer_step_"):
                model.after_optimizer_step_(optimizer=optimizer)
            elif model is not None and hasattr(model, "retract_head_"):
                model.retract_head_()
            return out

        optimizer.step = _wrapped_step
        optimizer._cg_head_lifecycle_wrapped = True


class ClassILHeadStatePlugin(SupervisedPlugin):
    """Maintain class-age/state variables for VFS-SPR++ under official strategies.

    It does not replace the ER-ACE / DER++ objective. It only updates the
    classifier-side state used by VFS-SPR++: class ages, score-field state,
    conflict state, and old-class anchors.
    """

    def __init__(self):
        super().__init__()

    def before_training_exp(self, strategy, **kwargs):
        exp = getattr(strategy, "experience", None)
        model = getattr(strategy, "model", None)
        if model is not None and hasattr(model, "advance_class_ages_") and exp is not None:
            try:
                model.advance_class_ages_(getattr(exp, "classes_in_this_experience", []))
            except Exception:
                pass

    def before_backward(self, strategy, **kwargs):
        model = getattr(strategy, "model", None)
        logits = getattr(strategy, "mb_output", None)
        y = getattr(strategy, "mb_y", None)
        if model is None or logits is None or y is None:
            return
        if hasattr(model, "update_score_field_state_"):
            try:
                model.update_score_field_state_(logits, y)
            except Exception:
                pass
        if hasattr(model, "prepare_conflict_state_"):
            try:
                model.prepare_conflict_state_(y)
            except Exception:
                pass

    def after_training_exp(self, strategy, **kwargs):
        model = getattr(strategy, "model", None)
        if model is not None and hasattr(model, "snapshot_anchor_reference_"):
            try:
                model.snapshot_anchor_reference_()
            except Exception:
                pass


def _common_strategy_kwargs(spec: RunSpec, model: BaseCLModel, optimizer, device, plugins: Optional[List[SupervisedPlugin]]) -> Dict[str, Any]:
    return {"model": model, "optimizer": optimizer, "criterion": nn.CrossEntropyLoss(), "train_mb_size": int(spec.train_cfg.train_mb_size), "train_epochs": int(spec.train_cfg.epochs_per_exp), "eval_mb_size": int(spec.train_cfg.eval_mb_size), "device": device, "plugins": plugins}


def _resolve_strategy(name: str):
    T = _training_module()
    candidates = {"der": ["DER"], "derpp": ["DER"], "er_ace": ["ER_ACE", "ERACE"], "mir": ["MIR"], "agem": ["AGEM"], "gdumb": ["GDumb"], "ewc": ["EWC"], "si": ["SynapticIntelligence", "SI"], "lwf": ["LwF"]}.get(name)
    if candidates is None:
        raise KeyError(f"Unknown strategy name: {name}")
    for cand in candidates:
        if hasattr(T, cand):
            return getattr(T, cand)
    raise AttributeError(f"Could not resolve Avalanche strategy for method={name}")


def _patterns_per_experience(mem_size: int, n_experiences: int) -> int:
    return max(int(mem_size) // max(int(n_experiences), 1), 1)


def _build_official_strategy(spec: RunSpec, method: str, model: BaseCLModel, optimizer, device, plugins: Optional[List[SupervisedPlugin]]):
    Strategy = _resolve_strategy(method)
    mcfg = dict(spec.method_cfg)
    kwargs = _common_strategy_kwargs(spec, model, optimizer, device, plugins)
    if method == "der":
        kwargs.update({"mem_size": int(mcfg["mem_size"]), "batch_size_mem": int(mcfg["batch_size_mem"]), "alpha": float(mcfg.get("alpha", 0.1)), "beta": 0.0})
    elif method == "derpp":
        kwargs.update({"mem_size": int(mcfg["mem_size"]), "batch_size_mem": int(mcfg["batch_size_mem"]), "alpha": float(mcfg.get("alpha", 0.1)), "beta": float(mcfg.get("beta", 0.5))})
    elif method == "er_ace":
        kwargs.update({"mem_size": int(mcfg["mem_size"]), "batch_size_mem": int(mcfg["batch_size_mem"])})
    elif method == "mir":
        kwargs.update({"mem_size": int(mcfg["mem_size"]), "batch_size_mem": int(mcfg["batch_size_mem"]), "subsample": int(mcfg.get("subsample", max(spec.train_cfg.train_mb_size * 4, 256)))})
    elif method == "agem":
        kwargs.update({"patterns_per_experience": int(_patterns_per_experience(int(mcfg["mem_size"]), spec.benchmark.n_experiences)), "sample_size": int(mcfg.get("sample_size", min(int(mcfg["mem_size"]), 256)))})
    elif method == "gdumb":
        kwargs.update({"mem_size": int(mcfg["mem_size"])})
    elif method == "ewc":
        kwargs.update({"ewc_lambda": float(mcfg.get("ewc_lambda", 0.4)), "mode": str(mcfg.get("mode", "separate"))})
        if mcfg.get("decay_factor") is not None:
            kwargs["decay_factor"] = float(mcfg["decay_factor"])
        if mcfg.get("keep_importance_data") is not None:
            kwargs["keep_importance_data"] = bool(mcfg["keep_importance_data"])
    elif method == "si":
        kwargs.update({"si_lambda": float(mcfg.get("si_lambda", 1.0)), "eps": float(mcfg.get("eps", 1e-7))})
    elif method == "lwf":
        kwargs.update({"alpha": float(mcfg.get("alpha", 1.0)), "temperature": float(mcfg.get("temperature", 2.0))})
    else:
        raise KeyError(method)
    strategy = Strategy(**kwargs)
    return strategy, kwargs


def build_taskil_strategy(spec: RunSpec, model: BaseCLModel, optimizer, device, task_classes_map: Dict[int, List[int]]):
    method = canonical_method(spec.method.lower())
    plugins: List[SupervisedPlugin] = [TaskILMaskPlugin(task_classes_map)]
    mcfg = dict(spec.method_cfg)
    if method in {"spr", "spr_local", "spr_local_global", "proto_er", "spr_no_feat_norm", "spr_no_proto_norm", "geodesic_er", "geo", "geo_rsgd", "er", "linear_er", "cosine_er", "spr_age", "spr_age_v2", "spr_age_v3", "spr_age_v4", "spr_age_v5", "vfs_spr", "vfs_spr_plus", "vfs_spr_pp"}:
        strategy = ManagedReplayStrategy(model=model, optimizer=optimizer, mem_size=int(mcfg["mem_size"]), replay_batch_size=int(mcfg.get("replay_batch_size", spec.train_cfg.train_mb_size)), storage_policy_name=str(mcfg.get("storage_policy", "class_balanced")), train_mb_size=int(spec.train_cfg.train_mb_size), train_epochs=int(spec.train_cfg.epochs_per_exp), eval_mb_size=int(spec.train_cfg.eval_mb_size), device=device, plugins=plugins)
        used = {"impl": "ManagedReplayStrategy", "mem_size": int(mcfg["mem_size"]), "replay_batch_size": int(mcfg.get("replay_batch_size", spec.train_cfg.train_mb_size)), "storage_policy": str(mcfg.get("storage_policy", "class_balanced"))}
        return strategy, used, {}
    strategy, used = _build_official_strategy(spec, method, model, optimizer, device, plugins)
    return strategy, used, {}


def build_classil_strategy(spec: RunSpec, model: BaseCLModel, optimizer, device):
    method = canonical_method(spec.method.lower())
    plugins: List[SupervisedPlugin] = []
    mcfg = dict(spec.method_cfg)
    strategy_family = str(mcfg.get("strategy_family", method)).lower()
    head_family = str(mcfg.get("head_family_method", method)).lower()

    # Composition suites: use the official ER-ACE / DER / DER++ replay-supervision
    # family, but instantiate the requested custom head and ensure its head-update
    # hooks are called after every optimizer step.
    if strategy_family in {"er_ace", "der", "derpp"} and strategy_family != method:
        plugins.append(OptimizerHeadLifecyclePlugin())
        if head_family in {"vfs_spr_pp", "vfs_spr", "vfs_spr_plus", "spr_local", "spr_local_global"}:
            plugins.append(ClassILHeadStatePlugin())
        strategy, used = _build_official_strategy(spec, strategy_family, model, optimizer, device, plugins)
        used = dict(used)
        used["impl"] = f"official_{strategy_family}_with_custom_head"
        used["strategy_family"] = strategy_family
        used["head_family_method"] = head_family
        used["head_lifecycle_plugin"] = True
        used["head_state_plugin"] = head_family in {"vfs_spr_pp", "vfs_spr", "vfs_spr_plus", "spr_local", "spr_local_global"}
        return strategy, used, {}

    if method in {"spr_local", "spr_local_global", "spr_age", "spr_age_v2", "spr_age_v3", "spr_age_v4", "spr_age_v5", "vfs_spr", "vfs_spr_plus", "vfs_spr_pp"}:
        plugins.append(ClassILAgeSPRPlugin())
    if method in {"spr", "spr_local", "spr_local_global", "proto_er", "spr_no_feat_norm", "spr_no_proto_norm", "geodesic_er", "geo", "geo_rsgd", "er", "linear_er", "cosine_er", "spr_age", "spr_age_v2", "spr_age_v3", "spr_age_v4", "spr_age_v5", "vfs_spr", "vfs_spr_plus", "vfs_spr_pp"}:
        strategy = ManagedReplayStrategy(model=model, optimizer=optimizer, mem_size=int(mcfg["mem_size"]), replay_batch_size=int(mcfg.get("replay_batch_size", spec.train_cfg.train_mb_size)), storage_policy_name=str(mcfg.get("storage_policy", "class_balanced")), train_mb_size=int(spec.train_cfg.train_mb_size), train_epochs=int(spec.train_cfg.epochs_per_exp), eval_mb_size=int(spec.train_cfg.eval_mb_size), device=device, plugins=plugins)
        used = {"impl": "ManagedReplayStrategy", "mem_size": int(mcfg["mem_size"]), "replay_batch_size": int(mcfg.get("replay_batch_size", spec.train_cfg.train_mb_size)), "storage_policy": str(mcfg.get("storage_policy", "class_balanced"))}
        if method in {"spr_age", "spr_age_v2", "spr_age_v3", "spr_age_v4", "spr_age_v5", "vfs_spr", "vfs_spr_plus", "vfs_spr_pp"}:
            used["age_decay"] = str(mcfg.get("age_decay", "exp"))
            used["score_balance_lambda"] = float(mcfg.get("score_balance_lambda", 0.05))
            used["neg_damping_ratio"] = float(mcfg.get("neg_damping_ratio", 0.2))
            used["anchor_reg_lambda"] = float(mcfg.get("anchor_reg_lambda", 0.006))
        return strategy, used, {}
    strategy, used = _build_official_strategy(spec, method, model, optimizer, device, plugins)
    return strategy, used, {}
