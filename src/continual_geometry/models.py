from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import math
import torch.nn.functional as F

import torch
import torch.nn as nn

from continual_geometry.backbones import build_backbone
from continual_geometry.presets import canonical_method


def l2_normalize(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return x / x.norm(dim=dim, keepdim=True).clamp_min(eps)


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


@dataclass(frozen=True)
class HeadGeometry:
    directions: torch.Tensor
    normalized: bool
    classifier_family: str


class BaseCLModel(nn.Module):
    classifier_family: str = "unknown"

    def encode_backbone(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def encode_embedding(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def classifier_geometry(self) -> HeadGeometry:
        raise NotImplementedError

    def before_optimizer_step_(self, optimizer=None) -> None:
        return

    def after_optimizer_step_(self, optimizer=None) -> None:
        self.retract_head_()

    def retract_head_(self) -> None:
        return

    def pop_step_diagnostics_summary_(self) -> Dict[str, float]:
        return {}


def _project_tangent(q: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    return g - (g * q).sum(dim=1, keepdim=True) * q


def _safe_rowwise_cos(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    denom = a.norm(dim=1) * b.norm(dim=1)
    out = torch.zeros(a.size(0), device=a.device, dtype=a.dtype)
    valid = denom > eps
    if valid.any():
        out[valid] = (a[valid] * b[valid]).sum(dim=1) / denom[valid]
    return out


class _StepDiagnosticsMixin:
    def _init_step_diagnostics_(self) -> None:
        self._diag_pre_q: torch.Tensor | None = None
        self._diag_pre_grad: torch.Tensor | None = None
        self._diag_pre_lr: float | None = None
        self._diag_bucket = {
            "n_steps": 0.0,
            "sum_realized_tangent_step_l2": 0.0,
            "sum_realized_angular_step_deg": 0.0,
            "sum_tangent_grad_norm": 0.0,
            "sum_update_grad_alignment": 0.0,
            "sum_amplification_ratio": 0.0,
            "sum_head_lr": 0.0,
        }

    @torch.no_grad()
    def _lr_for_param(self, optimizer, target_param: nn.Parameter) -> float:
        if optimizer is None:
            return 0.0
        for group in getattr(optimizer, "param_groups", []):
            for p in group.get("params", []):
                if p is target_param:
                    return float(group.get("lr", 0.0))
        return 0.0

    @torch.no_grad()
    def _store_step_diagnostics_pre_(self, q_old: torch.Tensor, grad: torch.Tensor | None, lr: float) -> None:
        self._diag_pre_q = q_old.detach().clone()
        self._diag_pre_grad = None if grad is None else grad.detach().clone()
        self._diag_pre_lr = float(lr)

    @torch.no_grad()
    def _record_step_diagnostics_post_(self, q_new: torch.Tensor) -> None:
        if self._diag_pre_q is None or self._diag_pre_grad is None or self._diag_pre_lr is None:
            self._diag_pre_q = None
            self._diag_pre_grad = None
            self._diag_pre_lr = None
            return
        q_old = l2_normalize(self._diag_pre_q.detach())
        q_new = l2_normalize(q_new.detach())
        grad = self._diag_pre_grad.detach()
        lr = max(float(self._diag_pre_lr), 0.0)
        g_tan = _project_tangent(q_old, grad)
        delta = q_new - q_old
        delta_tan = _project_tangent(q_old, delta)

        step_norm = delta_tan.norm(dim=1)
        grad_norm = g_tan.norm(dim=1)
        cos = torch.clamp((q_old * q_new).sum(dim=1), -1.0, 1.0)
        ang_deg = torch.rad2deg(torch.arccos(cos))
        align = _safe_rowwise_cos(delta_tan, -g_tan)
        amp = torch.zeros_like(step_norm)
        valid = grad_norm > 1e-12
        if valid.any() and lr > 0.0:
            amp[valid] = step_norm[valid] / (lr * grad_norm[valid]).clamp_min(1e-12)

        bucket = self._diag_bucket
        bucket["n_steps"] += 1.0
        bucket["sum_realized_tangent_step_l2"] += float(step_norm.mean().item())
        bucket["sum_realized_angular_step_deg"] += float(ang_deg.mean().item())
        bucket["sum_tangent_grad_norm"] += float(grad_norm.mean().item())
        bucket["sum_update_grad_alignment"] += float(align.mean().item())
        bucket["sum_amplification_ratio"] += float(amp.mean().item())
        bucket["sum_head_lr"] += float(lr)

        self._diag_pre_q = None
        self._diag_pre_grad = None
        self._diag_pre_lr = None

    def pop_step_diagnostics_summary_(self) -> Dict[str, float]:
        n = float(self._diag_bucket.get("n_steps", 0.0))
        if n <= 0.0:
            self._init_step_diagnostics_()
            return {}
        out = {
            "step_count": int(n),
            "mean_realized_tangent_step_l2": self._diag_bucket["sum_realized_tangent_step_l2"] / n,
            "mean_realized_angular_step_deg": self._diag_bucket["sum_realized_angular_step_deg"] / n,
            "mean_tangent_grad_norm": self._diag_bucket["sum_tangent_grad_norm"] / n,
            "mean_update_grad_alignment": self._diag_bucket["sum_update_grad_alignment"] / n,
            "mean_amplification_ratio": self._diag_bucket["sum_amplification_ratio"] / n,
            "mean_head_lr": self._diag_bucket["sum_head_lr"] / n,
        }
        self._init_step_diagnostics_()
        return out


class LinearHeadNet(BaseCLModel):
    classifier_family = "linear"

    def __init__(self, backbone: nn.Module, backbone_out_dim: int, feature_dim: int, n_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Linear(backbone_out_dim, feature_dim, bias=True)
        self.head = nn.Linear(feature_dim, n_classes, bias=False)

    def encode_backbone(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def encode_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.encode_backbone(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode_embedding(x)
        return self.head(z)

    def classifier_geometry(self) -> HeadGeometry:
        w = self.head.weight.detach()
        return HeadGeometry(directions=l2_normalize(w), normalized=False, classifier_family=self.classifier_family)


class CosineHeadNet(_StepDiagnosticsMixin, BaseCLModel):
    classifier_family = "cosine"

    def __init__(self, backbone: nn.Module, backbone_out_dim: int, feature_dim: int, n_classes: int, tau: float) -> None:
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Linear(backbone_out_dim, feature_dim, bias=True)
        self.head = nn.Linear(feature_dim, n_classes, bias=False)
        self.tau = float(tau)
        self._init_step_diagnostics_()

    def encode_backbone(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def encode_embedding(self, x: torch.Tensor) -> torch.Tensor:
        return l2_normalize(self.proj(self.encode_backbone(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode_embedding(x)
        w = l2_normalize(self.head.weight)
        return (z @ w.t()) / self.tau

    @torch.no_grad()
    def before_optimizer_step_(self, optimizer=None) -> None:
        lr = self._lr_for_param(optimizer, self.head.weight)
        self._store_step_diagnostics_pre_(l2_normalize(self.head.weight.detach()), self.head.weight.grad, lr)

    @torch.no_grad()
    def after_optimizer_step_(self, optimizer=None) -> None:
        self._record_step_diagnostics_post_(l2_normalize(self.head.weight.detach()))

    def classifier_geometry(self) -> HeadGeometry:
        w = l2_normalize(self.head.weight.detach())
        return HeadGeometry(directions=w, normalized=True, classifier_family=self.classifier_family)


class SpherePrototypeNet(_StepDiagnosticsMixin, BaseCLModel):
    classifier_family = "prototype"

    def __init__(
        self,
        backbone: nn.Module,
        backbone_out_dim: int,
        feature_dim: int,
        n_classes: int,
        tau: float,
        normalize_features: bool = True,
        normalize_head: bool = True,
        head_update_mode: str = "retract",
        optimizer_coupled_geodesic: bool = False,
        age_plasticity: bool = False,
        age_decay: str = "exp",
        age_lambda_min: float = 0.25,
        age_lambda_max: float = 1.0,
        age_tau: float = 3.0,
        age_linear_window: float = 5.0,
        neg_damping_ratio: float = 0.2,
        score_balance: bool = False,
        score_balance_lambda: float = 0.05,
        anchor_reg_lambda: float = 0.006,
        anchor_age_tau: float = 3.0,
        replay_boost: bool = False,
        replay_boost_min: float = 1.0,
        replay_boost_max: float = 1.8,
        replay_boost_tau: float = 3.0,
        dominance_margin: float = 1.5,
        soft_dominance: bool = False,
        soft_dominance_lambda: float = 0.05,
        soft_dominance_ema_beta: float = 0.9,
        conflict_surgery: bool = False,
        conflict_lambda_min: float = 0.25,
        conflict_eta: float = 0.8,
        good_boost_eta: float = 0.25,
        good_boost_floor: float = 1.08,
        good_boost_norm_ratio: float = 0.7,
        good_boost_dir_threshold: float = 0.0,
        state_ema_beta: float = 0.9,
        use_vulnerability: bool = False,
        vulnerability_alpha: float = 0.5,
        vulnerability_beta: float = 0.25,
        field_balance: bool = False,
        field_balance_eta: float = 0.05,
        field_balance_beta: float = 0.9,
        field_balance_max_bias: float = 1.5,
        field_balance_norm_eps: float = 1e-6,
        field_deficit_weight: float = 0.75,
        vulnerability_old_only: bool = False,
        trust_region: bool = False,
        trust_region_min_deg: float = 12.0,
        trust_region_max_deg: float = 35.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.proj = nn.Linear(backbone_out_dim, feature_dim, bias=True)
        self.prototype_raw = nn.Parameter(torch.randn(n_classes, feature_dim) * 0.02)
        self.tau = float(tau)
        self.normalize_features = bool(normalize_features)
        self.normalize_head = bool(normalize_head)
        self.head_update_mode = str(head_update_mode).lower()
        self.optimizer_coupled_geodesic = bool(optimizer_coupled_geodesic) or self.head_update_mode == "geodesic_rsgd"
        self._pre_step_proto: torch.Tensor | None = None
        self._pre_step_grad: torch.Tensor | None = None
        self._init_step_diagnostics_()

        self.age_plasticity = bool(age_plasticity)
        self.age_decay = str(age_decay).lower()
        self.age_lambda_min = float(age_lambda_min)
        self.age_lambda_max = float(age_lambda_max)
        self.age_tau = float(age_tau)
        self.age_linear_window = float(age_linear_window)
        self.neg_damping_ratio = float(neg_damping_ratio)
        self.score_balance = bool(score_balance)
        self.score_balance_lambda = float(score_balance_lambda)
        self.anchor_reg_lambda = float(anchor_reg_lambda)
        self.anchor_age_tau = float(anchor_age_tau)
        self.replay_boost = bool(replay_boost)
        self.replay_boost_min = float(replay_boost_min)
        self.replay_boost_max = float(replay_boost_max)
        self.replay_boost_tau = float(replay_boost_tau)
        self.dominance_margin = float(dominance_margin)
        self.soft_dominance = bool(soft_dominance)
        self.soft_dominance_lambda = float(soft_dominance_lambda)
        self.soft_dominance_ema_beta = float(soft_dominance_ema_beta)
        self.conflict_surgery = bool(conflict_surgery)
        self.conflict_lambda_min = float(conflict_lambda_min)
        self.conflict_eta = float(conflict_eta)
        self.good_boost_eta = float(good_boost_eta)
        self.good_boost_floor = float(good_boost_floor)
        self.good_boost_norm_ratio = float(good_boost_norm_ratio)
        self.good_boost_dir_threshold = float(good_boost_dir_threshold)
        self.state_ema_beta = float(state_ema_beta)
        self.use_vulnerability = bool(use_vulnerability)
        self.vulnerability_alpha = float(vulnerability_alpha)
        self.vulnerability_beta = float(vulnerability_beta)
        self.field_balance = bool(field_balance)
        self.field_balance_eta = float(field_balance_eta)
        self.field_balance_beta = float(field_balance_beta)
        self.field_balance_max_bias = float(field_balance_max_bias)
        self.field_balance_norm_eps = float(field_balance_norm_eps)
        self.field_deficit_weight = float(field_deficit_weight)
        self.vulnerability_old_only = bool(vulnerability_old_only)
        self.trust_region = bool(trust_region)
        self.trust_region_min_deg = float(trust_region_min_deg)
        self.trust_region_max_deg = float(trust_region_max_deg)

        self.register_buffer("class_age", torch.zeros(n_classes, dtype=torch.float32))
        self.register_buffer("class_seen", torch.zeros(n_classes, dtype=torch.bool))
        self.register_buffer("anchor_ref", l2_normalize(self.prototype_raw.detach().clone()))
        self.register_buffer("good_signal_ema", torch.zeros(n_classes, dtype=torch.float32))
        self.register_buffer("good_grad_ema", torch.zeros(n_classes, feature_dim, dtype=torch.float32))
        self.register_buffer("good_grad_norm_ema", torch.zeros(n_classes, dtype=torch.float32))
        self.register_buffer("conflict_ema", torch.zeros(n_classes, dtype=torch.float32))
        self.register_buffer("field_margin_old_ema", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("field_margin_new_ema", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("field_gap_abs_ema", torch.ones(1, dtype=torch.float32))
        self.register_buffer("group_bias", torch.zeros(1, dtype=torch.float32))
        self.register_buffer("class_margin_ema", torch.zeros(n_classes, dtype=torch.float32))
        self.register_buffer("class_margin_ref", torch.zeros(n_classes, dtype=torch.float32))
        self.register_buffer("retained_deficit_ema", torch.zeros(n_classes, dtype=torch.float32))

        if self.score_balance:
            self.log_scale_old = nn.Parameter(torch.zeros(1))
            self.log_scale_new = nn.Parameter(torch.zeros(1))
            self.bias_old = nn.Parameter(torch.zeros(1))
            self.bias_new = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("log_scale_old", None)
            self.register_parameter("log_scale_new", None)
            self.register_parameter("bias_old", None)
            self.register_parameter("bias_new", None)

        self._cached_embed: torch.Tensor | None = None
        self._cached_raw_logits: torch.Tensor | None = None
        self._cached_calibrated_logits: torch.Tensor | None = None
        self._cached_targets: torch.Tensor | None = None
        self._conflict_delta: torch.Tensor | None = None
        self._conflict_stats: Dict[str, float] = {}

    def encode_backbone(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def encode_embedding(self, x: torch.Tensor) -> torch.Tensor:
        z = self.proj(self.encode_backbone(x))
        return l2_normalize(z) if self.normalize_features else z

    def prototypes(self) -> torch.Tensor:
        return l2_normalize(self.prototype_raw) if self.normalize_head else self.prototype_raw

    def _old_class_mask(self) -> torch.Tensor:
        return self.class_seen & (self.class_age > 0)

    def _new_class_mask(self) -> torch.Tensor:
        return self.class_seen & (self.class_age <= 0)

    def age_lambdas(self, *, device=None, dtype=None) -> torch.Tensor:
        device = self.prototype_raw.device if device is None else device
        dtype = self.prototype_raw.dtype if dtype is None else dtype
        ages = self.class_age.to(device=device, dtype=dtype)
        if not self.age_plasticity:
            lam = torch.ones_like(ages, device=device, dtype=dtype)
        elif self.age_decay == "linear":
            window = max(self.age_linear_window, 1e-6)
            frac = (1.0 - ages / window).clamp_min(0.0)
            lam = self.age_lambda_min + (self.age_lambda_max - self.age_lambda_min) * frac
        else:
            tau = max(self.age_tau, 1e-6)
            lam = self.age_lambda_min + (self.age_lambda_max - self.age_lambda_min) * torch.exp(-ages / tau)
        unseen = (~self.class_seen).to(device=device)
        if unseen.any():
            lam = lam.clone()
            lam[unseen] = self.age_lambda_max
        return lam

    def effective_age(self, *, device=None, dtype=None) -> torch.Tensor:
        device = self.prototype_raw.device if device is None else device
        dtype = self.prototype_raw.dtype if dtype is None else dtype
        ages = self.class_age.to(device=device, dtype=dtype)
        if self.age_decay == "linear":
            window = max(self.age_linear_window, 1e-6)
            eff = (ages / window).clamp(0.0, 1.0)
        else:
            tau = max(self.age_tau, 1e-6)
            eff = 1.0 - torch.exp(-ages / tau)
        seen = self.class_seen.to(device=device)
        if (~seen).any():
            eff = eff.clone()
            eff[~seen] = 0.0
        return eff

    def vulnerability_scores(self, *, device=None, dtype=None) -> torch.Tensor:
        device = self.prototype_raw.device if device is None else device
        dtype = self.prototype_raw.dtype if dtype is None else dtype
        oldness = self.effective_age(device=device, dtype=dtype)
        if not self.use_vulnerability:
            scores = oldness
        else:
            conflict = self.conflict_ema.to(device=device, dtype=dtype).clamp(0.0, 1.0)
            deficit_raw = self.retained_deficit_ema.to(device=device, dtype=dtype).clamp_min(0.0)
            deficit = (1.0 - torch.exp(-deficit_raw)).clamp(0.0, 1.0)
            alpha = min(max(float(self.vulnerability_alpha), 0.0), 1.0)
            beta = min(max(float(self.vulnerability_beta), 0.0), 1.0)
            if alpha + beta > 1.0:
                s = alpha + beta
                alpha = alpha / s
                beta = beta / s
            gamma = 1.0 - alpha - beta
            scores = (alpha * oldness + beta * conflict + gamma * deficit).clamp(0.0, 1.0)
        if self.vulnerability_old_only:
            scores = scores * self._old_class_mask().to(device=device, dtype=dtype)
        return scores

    def neg_damping(self, *, device=None, dtype=None) -> torch.Tensor:
        device = self.prototype_raw.device if device is None else device
        dtype = self.prototype_raw.dtype if dtype is None else dtype
        ages = self.class_age.to(device=device, dtype=dtype)
        rho_min = float(self.neg_damping_ratio)
        if not self.age_plasticity:
            rho = torch.full_like(ages, rho_min, device=device, dtype=dtype)
        elif self.age_decay == "linear":
            window = max(self.age_linear_window, 1e-6)
            frac = (1.0 - ages / window).clamp_min(0.0)
            rho = rho_min + (1.0 - rho_min) * frac
        else:
            tau = max(self.age_tau, 1e-6)
            rho = rho_min + (1.0 - rho_min) * torch.exp(-ages / tau)
        unseen = (~self.class_seen).to(device=device)
        if unseen.any():
            rho = rho.clone()
            rho[unseen] = 1.0
        return rho

    def replay_boost_factors(self, *, device=None, dtype=None) -> torch.Tensor:
        device = self.prototype_raw.device if device is None else device
        dtype = self.prototype_raw.dtype if dtype is None else dtype
        ages = self.class_age.to(device=device, dtype=dtype)
        if not self.replay_boost:
            boost = torch.ones_like(ages, device=device, dtype=dtype)
        else:
            bmin = float(self.replay_boost_min)
            bmax = float(self.replay_boost_max)
            if self.age_decay == "linear":
                window = max(self.age_linear_window, 1e-6)
                frac = (ages / window).clamp(0.0, 1.0)
                boost = bmin + (bmax - bmin) * frac
            else:
                tau = max(self.replay_boost_tau, 1e-6)
                boost = bmin + (bmax - bmin) * (1.0 - torch.exp(-ages / tau))
        unseen = (~self.class_seen).to(device=device)
        if unseen.any():
            boost = boost.clone()
            boost[unseen] = 1.0
        return boost

    def dominance_adjusted_neg_damping(self, *, device=None, dtype=None) -> torch.Tensor:
        device = self.prototype_raw.device if device is None else device
        dtype = self.prototype_raw.dtype if dtype is None else dtype
        rho = self.neg_damping(device=device, dtype=dtype)
        if self.replay_boost and self.dominance_margin > 0:
            boost = self.replay_boost_factors(device=device, dtype=dtype)
            rho = torch.minimum(rho, boost / max(self.dominance_margin, 1e-6))
        return rho

    @torch.no_grad()
    def advance_class_ages_(self, new_class_ids) -> None:
        if new_class_ids is None:
            return
        if isinstance(new_class_ids, torch.Tensor):
            new_ids = [int(v) for v in new_class_ids.view(-1).tolist()]
        else:
            new_ids = [int(v) for v in list(new_class_ids)]
        if not new_ids:
            return
        old_seen = self.class_seen.clone()
        self.class_age[old_seen] += 1.0
        self.class_seen[new_ids] = True
        self.class_age[new_ids] = 0.0

    @torch.no_grad()
    def snapshot_anchor_reference_(self) -> None:
        cur = l2_normalize(self.prototypes().detach())
        self.anchor_ref.copy_(cur)
        seen = self.class_seen.to(device=self.class_margin_ref.device)
        if int(seen.sum()) > 0:
            self.class_margin_ref[seen] = self.class_margin_ema[seen]

    def anchor_weights(self, *, device=None, dtype=None) -> torch.Tensor:
        device = self.prototype_raw.device if device is None else device
        dtype = self.prototype_raw.dtype if dtype is None else dtype
        if self.use_vulnerability:
            w = self.vulnerability_scores(device=device, dtype=dtype)
        else:
            ages = self.class_age.to(device=device, dtype=dtype)
            tau = max(self.anchor_age_tau, 1e-6)
            w = (1.0 - torch.exp(-ages / tau))
        w = w * self._old_class_mask().to(device=device, dtype=dtype)
        return w

    def anchor_regularizer(self) -> torch.Tensor:
        if self.anchor_reg_lambda <= 0.0:
            return self.prototype_raw.new_tensor(0.0)
        mask = self._old_class_mask().to(self.prototype_raw.device)
        if not mask.any():
            return self.prototype_raw.new_tensor(0.0)
        q = l2_normalize(self.prototypes())
        ref = l2_normalize(self.anchor_ref.to(q.device, q.dtype))
        weights = self.anchor_weights(device=q.device, dtype=q.dtype)
        terms = (1.0 - (q * ref).sum(dim=1)) * weights
        return self.anchor_reg_lambda * terms[mask].mean()

    def score_balance_regularizer(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if (not self.score_balance) or self.score_balance_lambda <= 0.0 or logits.numel() == 0:
            return logits.new_tensor(0.0)
        ages = self.class_age.to(device=y.device)
        target_ages = ages[y]
        old_t = target_ages > 0
        new_t = target_ages <= 0
        if int(old_t.sum()) == 0 or int(new_t.sum()) == 0:
            return logits.new_tensor(0.0)
        y_col = y.view(-1, 1)
        target_logits = logits.gather(1, y_col).squeeze(1)
        competitor = logits.clone()
        competitor.scatter_(1, y_col, float('-inf'))
        margins = target_logits - competitor.max(dim=1).values
        mu_old = margins[old_t].mean()
        mu_new = margins[new_t].mean()
        return self.score_balance_lambda * (mu_old - mu_new).pow(2)

    def apply_negative_damping_to_logits(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits
        ages = self.class_age.to(device=y.device)
        target_ages = ages[y]
        new_rows = target_ages <= 0
        if int(new_rows.sum()) == 0:
            return logits
        old_cols = self._old_class_mask().to(device=logits.device)
        if int(old_cols.sum()) == 0:
            return logits
        out = logits.clone()
        row_idx = torch.nonzero(new_rows, as_tuple=False).view(-1)
        col_idx = torch.nonzero(old_cols, as_tuple=False).view(-1)
        if row_idx.numel() == 0 or col_idx.numel() == 0:
            return out
        block = out.index_select(0, row_idx).index_select(1, col_idx)
        scales = self.dominance_adjusted_neg_damping(device=logits.device, dtype=logits.dtype).index_select(0, col_idx)
        block = block * scales.view(1, -1)
        out[row_idx.unsqueeze(1), col_idx.unsqueeze(0)] = block
        return out

    def replay_sample_weights(self, y: torch.Tensor) -> torch.Tensor:
        if y.numel() == 0:
            return y.new_ones((0,), dtype=self.prototype_raw.dtype)
        device = y.device
        dtype = self.prototype_raw.dtype
        weights = torch.ones_like(y, device=device, dtype=dtype)
        if not self.replay_boost:
            return weights
        ages = self.class_age.to(device=device)
        old_rows = ages[y] > 0
        if int(old_rows.sum()) == 0:
            return weights
        boosts = self.replay_boost_factors(device=device, dtype=dtype)
        weights[old_rows] = boosts[y[old_rows]]
        return weights

    @torch.no_grad()
    def _update_good_signal_ema(self, logits: torch.Tensor, y: torch.Tensor) -> None:
        if (not self.soft_dominance) or logits.numel() == 0:
            return
        device = logits.device
        probs = torch.softmax(logits.detach(), dim=1)
        ages = self.class_age.to(device=device)
        old_rows = ages[y] > 0
        if int(old_rows.sum()) == 0:
            return
        beta = float(self.soft_dominance_ema_beta)
        idx = torch.nonzero(old_rows, as_tuple=False).view(-1)
        if idx.numel() == 0:
            return
        y_old = y.index_select(0, idx)
        p_old = probs.index_select(0, idx)
        target_coeff = 1.0 - p_old.gather(1, y_old.view(-1, 1)).squeeze(1)
        for c in y_old.unique().tolist():
            c = int(c)
            mask = y_old == c
            if int(mask.sum()) == 0:
                continue
            cur = float(target_coeff[mask].mean().item())
            prev = float(self.good_signal_ema[c].item())
            if prev <= 0.0:
                newv = cur
            else:
                newv = beta * prev + (1.0 - beta) * cur
            self.good_signal_ema[c] = newv

    def soft_dominance_regularizer(self, logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if (not self.soft_dominance) or self.soft_dominance_lambda <= 0.0 or logits.numel() == 0:
            return logits.new_tensor(0.0)
        self._update_good_signal_ema(logits, y)
        device = logits.device
        dtype = logits.dtype
        probs = torch.softmax(logits, dim=1)
        ages = self.class_age.to(device=device)
        old_mask = self._old_class_mask().to(device=device)
        new_rows = ages[y] <= 0
        if int(old_mask.sum()) == 0 or int(new_rows.sum()) == 0:
            return logits.new_tensor(0.0)
        old_cols = torch.nonzero(old_mask, as_tuple=False).view(-1)
        bad_vals = probs.index_select(0, torch.nonzero(new_rows, as_tuple=False).view(-1)).index_select(1, old_cols).mean(dim=0)
        ema_good = self.good_signal_ema.to(device=device, dtype=dtype).index_select(0, old_cols)
        seen = ema_good > 0
        if int(seen.sum()) == 0:
            return logits.new_tensor(0.0)
        margin = float(self.dominance_margin)
        penalty = F.softplus(margin * bad_vals[seen] - ema_good[seen]).pow(2).mean()
        return self.soft_dominance_lambda * penalty

    @torch.no_grad()
    def prepare_conflict_state_(self, y: torch.Tensor) -> None:
        self._conflict_delta = None
        self._conflict_stats = {}
        if (not self.conflict_surgery) or y is None or y.numel() == 0:
            return
        if self._cached_embed is None or self._cached_raw_logits is None:
            return
        z = self._cached_embed.detach()
        raw_logits = self._cached_raw_logits.detach()
        if z.ndim != 2 or raw_logits.ndim != 2 or z.size(0) != y.size(0) or raw_logits.size(0) != y.size(0):
            return
        device = raw_logits.device
        dtype = raw_logits.dtype
        y = y.to(device=device, dtype=torch.long)
        probs = torch.softmax(raw_logits, dim=1)
        n, c = probs.shape
        if n <= 0:
            return
        scale = 1.0 / max(float(n) * max(self.tau, 1e-8), 1e-8)

        weighted_z = probs.t() @ z
        weighted_z = weighted_z * scale

        target_prob = probs.gather(1, y.view(-1, 1)).squeeze(1)
        target_prob_z = target_prob.unsqueeze(1) * z * scale
        target_pull = z * scale

        g_targetprob = torch.zeros(c, z.size(1), device=device, dtype=dtype)
        g_targetprob.index_add_(0, y, target_prob_z)
        g_targetpull = torch.zeros_like(g_targetprob)
        g_targetpull.index_add_(0, y, target_pull)

        g_plus = g_targetprob - g_targetpull
        g_minus = weighted_z - g_targetprob

        good_norm_sq = g_plus.pow(2).sum(dim=1)
        alpha = (g_minus * g_plus).sum(dim=1) / good_norm_sq.clamp_min(1e-12)
        conflict_mask = alpha < 0
        g_parallel = alpha.unsqueeze(1) * g_plus
        g_perp = g_minus - g_parallel
        conflict_component = torch.where(conflict_mask.unsqueeze(1), g_parallel, torch.zeros_like(g_parallel))
        kappa = conflict_component.norm(dim=1) / g_minus.norm(dim=1).clamp_min(1e-12)
        kappa = torch.nan_to_num(kappa, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)

        beta_state = float(self.state_ema_beta)
        prev_conflict = self.conflict_ema.to(device=device, dtype=dtype)
        updated_conflict = beta_state * prev_conflict + (1.0 - beta_state) * kappa
        self.conflict_ema.copy_(updated_conflict.to(self.conflict_ema.dtype))

        a_eff = self.vulnerability_scores(device=device, dtype=dtype)
        lam = 1.0 - self.conflict_eta * a_eff * kappa
        lam = lam.clamp(min=float(self.conflict_lambda_min), max=1.0)
        g_minus_mod = torch.where(conflict_mask.unsqueeze(1), g_perp + lam.unsqueeze(1) * g_parallel, g_minus)

        good_norm = g_plus.norm(dim=1)
        beta = torch.ones_like(kappa)
        use_good_boost = (self.good_boost_eta > 0.0) or (self.good_boost_floor > 1.0)
        if use_good_boost:
            ema_vec = self.good_grad_ema.to(device=device, dtype=dtype)
            ema_norm = self.good_grad_norm_ema.to(device=device, dtype=dtype)
            dir_cos = _safe_rowwise_cos(g_plus, ema_vec)
            norm_ok = good_norm > (float(self.good_boost_norm_ratio) * ema_norm)
            dir_ok = (ema_norm <= 1e-12) | (dir_cos > float(self.good_boost_dir_threshold))
            reliable = conflict_mask & norm_ok & dir_ok & (good_norm > 1e-12)
            beta_raw = 1.0 + self.good_boost_eta * a_eff * kappa
            beta_floor = 1.0 + max(self.good_boost_floor - 1.0, 0.0) * a_eff
            beta = beta_raw.clone()
            beta[reliable] = torch.maximum(beta[reliable], beta_floor[reliable])

        g_base = g_plus + g_minus
        g_v5 = beta.unsqueeze(1) * g_plus + g_minus_mod
        delta = g_v5 - g_base
        q = self.prototypes().detach().to(device=device, dtype=dtype)
        self._conflict_delta = _project_tangent(q, delta).detach()
        self._cached_targets = y.detach().clone()
        self._conflict_stats = {
            "mean_vulnerability": float(a_eff.mean().item()),
            "mean_conflict_strength": float(kappa.mean().item()),
            "mean_good_boost": float(beta.mean().item()),
            "conflict_fraction": float(conflict_mask.to(dtype).mean().item()),
        }

        if use_good_boost:
            beta_ema = float(self.state_ema_beta)
            active = good_norm > 1e-12
            if active.any():
                idx = torch.nonzero(active, as_tuple=False).view(-1)
                prev_vec = self.good_grad_ema.index_select(0, idx).to(device=device, dtype=dtype)
                prev_norm = self.good_grad_norm_ema.index_select(0, idx).to(device=device, dtype=dtype)
                cur_vec = g_plus.index_select(0, idx)
                cur_norm = good_norm.index_select(0, idx)
                updated_vec = torch.where((prev_norm <= 1e-12).unsqueeze(1), cur_vec, beta_ema * prev_vec + (1.0 - beta_ema) * cur_vec)
                updated_norm = torch.where(prev_norm <= 1e-12, cur_norm, beta_ema * prev_norm + (1.0 - beta_ema) * cur_norm)
                self.good_grad_ema.index_copy_(0, idx, updated_vec.to(self.good_grad_ema.dtype))
                self.good_grad_norm_ema.index_copy_(0, idx, updated_norm.to(self.good_grad_norm_ema.dtype))

    @torch.no_grad()
    def pop_conflict_stats_(self) -> Dict[str, float]:
        out = dict(self._conflict_stats)
        self._conflict_stats = {}
        return out

    @torch.no_grad()
    def update_score_field_state_(self, logits: torch.Tensor, y: torch.Tensor) -> None:
        if (not self.field_balance) or logits.numel() == 0 or y is None or y.numel() == 0:
            return
        raw_logits = self._cached_raw_logits if self._cached_raw_logits is not None else logits.detach()
        if raw_logits.ndim != 2 or raw_logits.size(0) != y.size(0):
            return
        device = raw_logits.device
        dtype = raw_logits.dtype
        y = y.to(device=device, dtype=torch.long)
        ages = self.class_age.to(device=device)
        target_ages = ages[y]
        old_t = target_ages > 0
        new_t = target_ages <= 0
        if int(old_t.sum()) == 0 or int(new_t.sum()) == 0:
            return
        y_col = y.view(-1, 1)
        target_logits = raw_logits.gather(1, y_col).squeeze(1)
        competitor = raw_logits.clone()
        competitor.scatter_(1, y_col, float('-inf'))
        margins = target_logits - competitor.max(dim=1).values

        beta = float(self.field_balance_beta)
        batch_classes = y.unique()
        idx = batch_classes.to(device=self.class_margin_ema.device, dtype=torch.long)
        cur_cls_margin = []
        for cls in idx.tolist():
            cls = int(cls)
            cls_mask = (y == cls)
            cur_cls_margin.append(margins[cls_mask].mean())
        cur_cls_margin = torch.stack(cur_cls_margin).to(device=device, dtype=dtype)
        prev_margin = self.class_margin_ema.index_select(0, idx).to(device=device, dtype=dtype)
        updated_margin = beta * prev_margin + (1.0 - beta) * cur_cls_margin
        self.class_margin_ema.index_copy_(0, idx, updated_margin.to(self.class_margin_ema.dtype))

        old_seen_mask = self._old_class_mask().to(device=device)
        if int(old_seen_mask.sum()) > 0:
            old_idx = torch.nonzero(old_seen_mask, as_tuple=False).view(-1)
            ref_old = self.class_margin_ref.index_select(0, old_idx).to(device=device, dtype=dtype)
            cur_old = self.class_margin_ema.index_select(0, old_idx).to(device=device, dtype=dtype)
            deficit_inst = torch.relu(ref_old - cur_old)
            prev_def = self.retained_deficit_ema.index_select(0, old_idx).to(device=device, dtype=dtype)
            updated_def = beta * prev_def + (1.0 - beta) * deficit_inst
            self.retained_deficit_ema.index_copy_(0, old_idx, updated_def.to(self.retained_deficit_ema.dtype))

        vul_all = self.vulnerability_scores(device=device, dtype=dtype)
        mu_new = margins[new_t].mean()
        old_classes = y[old_t].unique()
        weighted_margin_sum = raw_logits.new_tensor(0.0)
        weighted_def_sum = raw_logits.new_tensor(0.0)
        weight_sum = raw_logits.new_tensor(0.0)
        for cls in old_classes.tolist():
            cls = int(cls)
            cls_mask = old_t & (y == cls)
            if int(cls_mask.sum()) == 0:
                continue
            cls_margin = margins[cls_mask].mean()
            w = vul_all[cls].clamp_min(0.0)
            weighted_margin_sum = weighted_margin_sum + w * cls_margin
            weighted_def_sum = weighted_def_sum + w * self.retained_deficit_ema[cls].to(device=device, dtype=dtype)
            weight_sum = weight_sum + w
        if float(weight_sum.item()) <= 1e-12:
            mu_old_v = margins[old_t].mean()
            deficit_old_v = self.retained_deficit_ema[y[old_t].unique()].to(device=device, dtype=dtype).mean() if int(y[old_t].unique().numel()) > 0 else raw_logits.new_tensor(0.0)
        else:
            mu_old_v = weighted_margin_sum / weight_sum.clamp_min(1e-12)
            deficit_old_v = weighted_def_sum / weight_sum.clamp_min(1e-12)

        old_prev = self.field_margin_old_ema.to(device=device, dtype=dtype)
        new_prev = self.field_margin_new_ema.to(device=device, dtype=dtype)
        gap_prev = self.field_gap_abs_ema.to(device=device, dtype=dtype)
        old_ema = beta * old_prev + (1.0 - beta) * mu_old_v
        new_ema = beta * new_prev + (1.0 - beta) * mu_new
        delta = (new_ema - old_ema) + float(self.field_deficit_weight) * deficit_old_v
        gap_abs_ema = beta * gap_prev + (1.0 - beta) * delta.abs()
        self.field_margin_old_ema.copy_(old_ema.to(self.field_margin_old_ema.dtype))
        self.field_margin_new_ema.copy_(new_ema.to(self.field_margin_new_ema.dtype))
        self.field_gap_abs_ema.copy_(gap_abs_ema.to(self.field_gap_abs_ema.dtype))

        denom = gap_abs_ema.clamp_min(float(self.field_balance_norm_eps))
        norm_delta = delta / denom
        bias = self.group_bias.to(device=device, dtype=dtype) + float(self.field_balance_eta) * torch.tanh(norm_delta)
        maxb = max(float(self.field_balance_max_bias), 1e-6)
        bias = bias.clamp(min=-maxb, max=maxb)
        self.group_bias.copy_(bias.to(self.group_bias.dtype))

    def _apply_group_calibration(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.numel() == 0:
            return logits
        out = logits.clone()
        device, dtype = logits.device, logits.dtype
        old_mask = self._old_class_mask().to(device=device)
        new_mask = self._new_class_mask().to(device=device)
        if self.field_balance:
            b = self.group_bias.to(device=device, dtype=dtype)
            if int(old_mask.sum()) > 0:
                out[:, old_mask] = out[:, old_mask] + b
            if int(new_mask.sum()) > 0:
                out[:, new_mask] = out[:, new_mask] - b
            return out
        if not self.score_balance:
            return out
        if int(old_mask.sum()) > 0:
            out[:, old_mask] = out[:, old_mask] * self.log_scale_old.exp().to(dtype) + self.bias_old.to(dtype)
        if int(new_mask.sum()) > 0:
            out[:, new_mask] = out[:, new_mask] * self.log_scale_new.exp().to(dtype) + self.bias_new.to(dtype)
        return out

    @torch.no_grad()
    def apply_vulnerable_trust_region_(self) -> None:
        if not self.trust_region:
            return
        old_mask = self._old_class_mask().to(device=self.prototype_raw.device)
        if int(old_mask.sum()) == 0:
            return
        q = l2_normalize(self.prototypes().detach())
        ref = l2_normalize(self.anchor_ref.to(device=q.device, dtype=q.dtype))
        v = self.vulnerability_scores(device=q.device, dtype=q.dtype).clamp(0.0, 1.0)
        r_max = max(float(self.trust_region_max_deg), 1e-3)
        r_min = min(max(float(self.trust_region_min_deg), 1e-3), r_max)
        allowed_deg = r_max - (r_max - r_min) * v
        allowed_rad = torch.deg2rad(allowed_deg)
        cosang = (q * ref).sum(dim=1).clamp(-1.0, 1.0)
        ang = torch.arccos(cosang)
        violating = old_mask & (ang > allowed_rad)
        if int(violating.sum()) == 0:
            return
        idx = torch.nonzero(violating, as_tuple=False).view(-1)
        ref_i = ref.index_select(0, idx)
        q_i = q.index_select(0, idx)
        allowed_i = allowed_rad.index_select(0, idx).unsqueeze(1)
        tan = q_i - (q_i * ref_i).sum(dim=1, keepdim=True) * ref_i
        tan_norm = tan.norm(dim=1, keepdim=True).clamp_min(1e-12)
        dir_vec = tan / tan_norm
        projected = torch.cos(allowed_i) * ref_i + torch.sin(allowed_i) * dir_vec
        q_new = q.clone()
        q_new.index_copy_(0, idx, l2_normalize(projected))
        self.prototype_raw.copy_(q_new)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encode_embedding(x)
        p = self.prototypes()
        raw_logits = (z @ p.t()) / self.tau
        out = self._apply_group_calibration(raw_logits)
        self._cached_embed = z.detach()
        self._cached_raw_logits = raw_logits.detach()
        self._cached_calibrated_logits = out.detach()
        return out

    @torch.no_grad()
    def before_optimizer_step_(self, optimizer=None) -> None:
        if self.prototype_raw.grad is not None and self.conflict_surgery and self._conflict_delta is not None:
            self.prototype_raw.grad.add_(self._conflict_delta.to(device=self.prototype_raw.grad.device, dtype=self.prototype_raw.grad.dtype))
        if self.prototype_raw.grad is not None and self.age_plasticity:
            lambdas = self.age_lambdas(device=self.prototype_raw.grad.device, dtype=self.prototype_raw.grad.dtype).view(-1, 1)
            self.prototype_raw.grad.mul_(lambdas)
        lr = self._lr_for_param(optimizer, self.prototype_raw)
        self._store_step_diagnostics_pre_(l2_normalize(self.prototype_raw.detach()), self.prototype_raw.grad, lr)
        if self.head_update_mode in {"geodesic", "geodesic_rsgd"}:
            self._pre_step_proto = self.prototype_raw.detach().clone()
            self._pre_step_grad = None if self.prototype_raw.grad is None else self.prototype_raw.grad.detach().clone()

    @torch.no_grad()
    def _apply_geodesic_head_update_(self, optimizer=None) -> None:
        if self._pre_step_proto is None:
            self.retract_head_()
            return
        q = l2_normalize(self._pre_step_proto)
        if self.optimizer_coupled_geodesic:
            raw_after = self.prototype_raw.detach().clone()
            realized_delta = raw_after - self._pre_step_proto
            v = _project_tangent(q, realized_delta)
        else:
            if self._pre_step_grad is None:
                self.retract_head_()
                self._pre_step_proto = None
                self._pre_step_grad = None
                return
            lr = self._lr_for_param(optimizer, self.prototype_raw)
            if lr <= 0.0:
                self.prototype_raw.copy_(l2_normalize(self._pre_step_proto))
                self._pre_step_proto = None
                self._pre_step_grad = None
                return
            g = self._pre_step_grad
            g_tan = _project_tangent(q, g)
            v = -lr * g_tan
        v_norm = v.norm(dim=1, keepdim=True)
        safe_norm = v_norm.clamp_min(1e-8)
        q_new = torch.cos(v_norm) * q + torch.sin(v_norm) * (v / safe_norm)
        q_new = torch.where(v_norm > 1e-8, q_new, q)
        self.prototype_raw.copy_(l2_normalize(q_new))
        self._pre_step_proto = None
        self._pre_step_grad = None

    @torch.no_grad()
    def retract_head_(self) -> None:
        if self.normalize_head:
            self.prototype_raw.copy_(l2_normalize(self.prototype_raw))

    @torch.no_grad()
    def after_optimizer_step_(self, optimizer=None) -> None:
        if self.head_update_mode in {"geodesic", "geodesic_rsgd"}:
            self._apply_geodesic_head_update_(optimizer=optimizer)
        else:
            self.retract_head_()
        self.apply_vulnerable_trust_region_()
        self._record_step_diagnostics_post_(self.prototypes().detach())
        self._conflict_delta = None
        self._cached_targets = None

    def classifier_geometry(self) -> HeadGeometry:
        p = self.prototypes().detach()
        return HeadGeometry(directions=l2_normalize(p), normalized=self.normalize_head, classifier_family=self.classifier_family)


def build_model(method: str, backbone_name: str, feature_dim: int, n_classes: int, method_cfg: dict, benchmark_cfg=None) -> BaseCLModel:
    backbone, backbone_out_dim = build_backbone(backbone_name, benchmark_cfg=benchmark_cfg)
    method = canonical_method(str(method_cfg.get("head_family_method", method)).lower())
    if method in {"spr", "spr_local", "spr_local_global", "proto_er", "spr_no_feat_norm", "spr_no_proto_norm", "geodesic_er", "geo", "geo_rsgd", "spr_age", "spr_age_v2", "spr_age_v3", "spr_age_v4", "spr_age_v5", "vfs_spr", "vfs_spr_plus", "vfs_spr_pp"}:
        return SpherePrototypeNet(
            backbone=backbone,
            backbone_out_dim=backbone_out_dim,
            feature_dim=feature_dim,
            n_classes=n_classes,
            tau=float(method_cfg.get("tau", 0.1)),
            normalize_features=bool(method_cfg.get("normalize_features", True)),
            normalize_head=bool(method_cfg.get("normalize_head", True)),
            head_update_mode=str(method_cfg.get("head_update_mode", "retract")),
            optimizer_coupled_geodesic=bool(method_cfg.get("optimizer_coupled_geodesic", False)),
            age_plasticity=bool(method_cfg.get("age_plasticity", False)),
            age_decay=str(method_cfg.get("age_decay", "exp")),
            age_lambda_min=float(method_cfg.get("age_lambda_min", 0.25)),
            age_lambda_max=float(method_cfg.get("age_lambda_max", 1.0)),
            age_tau=float(method_cfg.get("age_tau", 3.0)),
            age_linear_window=float(method_cfg.get("age_linear_window", 5.0)),
            neg_damping_ratio=float(method_cfg.get("neg_damping_ratio", 0.2)),
            score_balance=bool(method_cfg.get("score_balance", False)),
            score_balance_lambda=float(method_cfg.get("score_balance_lambda", 0.05)),
            anchor_reg_lambda=float(method_cfg.get("anchor_reg_lambda", 0.006)),
            anchor_age_tau=float(method_cfg.get("anchor_age_tau", 3.0)),
            replay_boost=bool(method_cfg.get("replay_boost", False)),
            replay_boost_min=float(method_cfg.get("replay_boost_min", 1.0)),
            replay_boost_max=float(method_cfg.get("replay_boost_max", 1.8)),
            replay_boost_tau=float(method_cfg.get("replay_boost_tau", 3.0)),
            dominance_margin=float(method_cfg.get("dominance_margin", 1.5)),
            soft_dominance=bool(method_cfg.get("soft_dominance", False)),
            soft_dominance_lambda=float(method_cfg.get("soft_dominance_lambda", 0.05)),
            soft_dominance_ema_beta=float(method_cfg.get("soft_dominance_ema_beta", 0.9)),
            conflict_surgery=bool(method_cfg.get("conflict_surgery", False)),
            conflict_lambda_min=float(method_cfg.get("conflict_lambda_min", 0.25)),
            conflict_eta=float(method_cfg.get("conflict_eta", 0.8)),
            good_boost_eta=float(method_cfg.get("good_boost_eta", 0.25)),
            good_boost_floor=float(method_cfg.get("good_boost_floor", 1.08)),
            good_boost_norm_ratio=float(method_cfg.get("good_boost_norm_ratio", 0.7)),
            good_boost_dir_threshold=float(method_cfg.get("good_boost_dir_threshold", 0.0)),
            state_ema_beta=float(method_cfg.get("state_ema_beta", 0.9)),
            use_vulnerability=bool(method_cfg.get("use_vulnerability", False)),
            vulnerability_alpha=float(method_cfg.get("vulnerability_alpha", 0.5)),
            vulnerability_beta=float(method_cfg.get("vulnerability_beta", 0.25)),
            field_balance=bool(method_cfg.get("field_balance", False)),
            field_balance_eta=float(method_cfg.get("field_balance_eta", 0.05)),
            field_balance_beta=float(method_cfg.get("field_balance_beta", 0.9)),
            field_balance_max_bias=float(method_cfg.get("field_balance_max_bias", 1.5)),
            field_balance_norm_eps=float(method_cfg.get("field_balance_norm_eps", 1e-6)),
            field_deficit_weight=float(method_cfg.get("field_deficit_weight", 0.75)),
            vulnerability_old_only=bool(method_cfg.get("vulnerability_old_only", False)),
            trust_region=bool(method_cfg.get("trust_region", False)),
            trust_region_min_deg=float(method_cfg.get("trust_region_min_deg", 12.0)),
            trust_region_max_deg=float(method_cfg.get("trust_region_max_deg", 35.0)),
        )
    if method == "cosine_er":
        return CosineHeadNet(
            backbone=backbone,
            backbone_out_dim=backbone_out_dim,
            feature_dim=feature_dim,
            n_classes=n_classes,
            tau=float(method_cfg.get("tau", 0.1)),
        )
    return LinearHeadNet(
        backbone=backbone,
        backbone_out_dim=backbone_out_dim,
        feature_dim=feature_dim,
        n_classes=n_classes,
    )
