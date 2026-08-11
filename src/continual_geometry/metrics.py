from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from scipy import stats
from torch.utils.data import DataLoader, Dataset

from continual_geometry.models import BaseCLModel, HeadGeometry, l2_normalize


@dataclass
class GeometryStats:
    pos_align: float
    neg_align: float
    margin: float
    tracking_error_l2: float
    tracking_error_angle_deg: float
    feature_drift: float
    prototype_drift: float
    n_samples: int


@dataclass
class MarginDecompositionStats:
    total_margin_delta: float
    feature_term: float
    head_term: float
    interaction_term: float
    ref_margin: float
    cur_margin: float
    rival_agreement: float
    n_samples: int


@dataclass
class CurvePoint:
    x: float
    y: float


def _truthy_env(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in {"0", "false", "no", "off"}


def diagnostics_keep_on_device(device: torch.device) -> bool:
    """Return whether diagnostics tensors should stay on the training device.

    Default is GPU-side diagnostics when CUDA is available.  Set
    CG_DIAGNOSTICS_DEVICE=cpu to force the old CPU-side behavior.
    """
    mode = os.getenv("CG_DIAGNOSTICS_DEVICE", "gpu").strip().lower()
    if mode in {"cpu", "host", "off", "0", "false", "no"}:
        return False
    if mode in {"gpu", "cuda", "device", "on", "1", "true", "yes", "auto", ""}:
        return device.type == "cuda"
    return device.type == "cuda"


def _pin_memory_for(device: torch.device) -> bool:
    return device.type == "cuda" and _truthy_env("CG_PIN_MEMORY", "1")


def _make_loader(dataset: Dataset, batch_size: int, shuffle: bool, num_workers: int, device: torch.device) -> DataLoader:
    pin = _pin_memory_for(device)
    kwargs = dict(batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=pin)
    if int(num_workers) > 0:
        kwargs["persistent_workers"] = _truthy_env("CG_PERSISTENT_WORKERS", "0")
    return DataLoader(dataset, **kwargs)


@torch.no_grad()
def _encode_dataset(
    model: BaseCLModel,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    max_samples: int | None = None,
    keep_on_device: bool | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Encode a dataset and optionally keep embeddings/labels on GPU.

    Previous versions always called `.cpu()` after the GPU forward pass.  That
    made geometry and margin diagnostics CPU-heavy.  The default now keeps
    diagnostics tensors on the CUDA device when available, and only transfers
    final scalar summaries back to Python.
    """
    if keep_on_device is None:
        keep_on_device = diagnostics_keep_on_device(device)
    loader = _make_loader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, device=device)
    feats, labels = [], []
    total = 0
    model.eval()
    pin = _pin_memory_for(device)
    for x, y, _t in loader:
        x = x.to(device, non_blocking=pin)
        z = model.encode_embedding(x).detach()
        if keep_on_device:
            y_out = y.to(device, non_blocking=pin).detach().long()
            z_out = z
        else:
            y_out = y.detach().cpu().long()
            z_out = z.cpu()
        feats.append(z_out)
        labels.append(y_out)
        total += int(y.numel())
        if max_samples is not None and total >= max_samples:
            break
    if not feats:
        out_device = device if keep_on_device and device.type == "cuda" else torch.device("cpu")
        return torch.empty(0, 1, device=out_device), torch.empty(0, dtype=torch.long, device=out_device)
    feat = torch.cat(feats, dim=0)
    lab = torch.cat(labels, dim=0).long()
    if max_samples is not None:
        feat = feat[:max_samples]
        lab = lab[:max_samples]
    return feat, lab


@torch.no_grad()
def empirical_class_means(embeddings: torch.Tensor, labels: torch.Tensor) -> Dict[int, torch.Tensor]:
    means: Dict[int, torch.Tensor] = {}
    labels = labels.to(embeddings.device).long()
    for cls_id in labels.unique().detach().cpu().tolist():
        mask = labels == int(cls_id)
        z = embeddings[mask]
        means[int(cls_id)] = l2_normalize(z.mean(dim=0, keepdim=False))
    return means


@torch.no_grad()
def compute_geometry_stats(
    model: BaseCLModel,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    reference_embeddings: torch.Tensor | None,
    reference_prototypes: torch.Tensor | None,
    max_samples: int | None = None,
) -> GeometryStats:
    keep_on_device = diagnostics_keep_on_device(device)
    embeddings, labels = _encode_dataset(
        model, dataset, device, batch_size, num_workers, max_samples=max_samples, keep_on_device=keep_on_device
    )
    if embeddings.numel() == 0:
        return GeometryStats(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    work_device = embeddings.device
    labels = labels.to(work_device).long()
    geometry = model.classifier_geometry()
    head = geometry.directions.detach().to(work_device, non_blocking=True)
    sims = embeddings @ head.t()
    row_idx = torch.arange(labels.numel(), device=work_device)
    pos = sims[row_idx, labels]
    neg = sims.clone()
    neg[row_idx, labels] = -1e9
    hardest_neg = neg.max(dim=1).values
    margin = pos - hardest_neg

    means = empirical_class_means(embeddings, labels)
    tracking_l2: List[float] = []
    tracking_angle: List[float] = []
    for cls_id, mean_dir in means.items():
        proto = l2_normalize(head[int(cls_id)])
        diff = torch.norm(proto - mean_dir, p=2).item()
        tracking_l2.append(float(diff))
        cos = torch.clamp((proto * mean_dir).sum(), -1.0, 1.0)
        angle = torch.rad2deg(torch.arccos(cos)).item()
        tracking_angle.append(float(angle))

    feat_drift = 0.0
    if reference_embeddings is not None and int(reference_embeddings.size(0)) == int(embeddings.size(0)):
        ref = l2_normalize(reference_embeddings.to(work_device, non_blocking=True))
        cur = l2_normalize(embeddings)
        feat_drift = float((1.0 - (ref * cur).sum(dim=1)).mean().item())

    proto_drift = 0.0
    if reference_prototypes is not None and int(reference_prototypes.size(0)) == int(head.size(0)):
        ref_p = l2_normalize(reference_prototypes.to(work_device, non_blocking=True))
        cur_p = l2_normalize(head)
        proto_drift = float((1.0 - (ref_p * cur_p).sum(dim=1)).mean().item())

    return GeometryStats(
        pos_align=float(pos.mean().item()),
        neg_align=float(hardest_neg.mean().item()),
        margin=float(margin.mean().item()),
        tracking_error_l2=float(np.mean(tracking_l2) if tracking_l2 else 0.0),
        tracking_error_angle_deg=float(np.mean(tracking_angle) if tracking_angle else 0.0),
        feature_drift=feat_drift,
        prototype_drift=proto_drift,
        n_samples=int(labels.numel()),
    )


@torch.no_grad()
def compute_margin_decomposition_stats(
    model: BaseCLModel,
    dataset: Dataset,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    reference_embeddings: torch.Tensor | None,
    reference_prototypes: torch.Tensor | None,
    max_samples: int | None = None,
    rival_mode: str = "current",
) -> MarginDecompositionStats:
    keep_on_device = diagnostics_keep_on_device(device)
    cur_embeddings, labels = _encode_dataset(
        model, dataset, device, batch_size, num_workers, max_samples=max_samples, keep_on_device=keep_on_device
    )
    if cur_embeddings.numel() == 0 or reference_embeddings is None or reference_prototypes is None:
        return MarginDecompositionStats(
            total_margin_delta=0.0,
            feature_term=0.0,
            head_term=0.0,
            interaction_term=0.0,
            ref_margin=0.0,
            cur_margin=0.0,
            rival_agreement=0.0,
            n_samples=int(labels.numel()),
        )

    work_device = cur_embeddings.device
    n = min(int(cur_embeddings.size(0)), int(reference_embeddings.size(0)))
    cur_embeddings = l2_normalize(cur_embeddings[:n])
    ref_embeddings = l2_normalize(reference_embeddings[:n].to(work_device, non_blocking=True))
    labels = labels[:n].to(work_device).long()
    cur_head = l2_normalize(model.classifier_geometry().directions.detach().to(work_device, non_blocking=True))
    ref_head = l2_normalize(reference_prototypes[: cur_head.size(0)].to(work_device, non_blocking=True))

    cur_scores = cur_embeddings @ cur_head.t()
    ref_scores = ref_embeddings @ ref_head.t()
    row_idx = torch.arange(n, device=work_device)

    cur_neg = cur_scores.clone()
    cur_neg[row_idx, labels] = -1e9
    cur_rival = cur_neg.argmax(dim=1)

    ref_neg = ref_scores.clone()
    ref_neg[row_idx, labels] = -1e9
    ref_rival = ref_neg.argmax(dim=1)

    if str(rival_mode).lower() == "reference":
        rival = ref_rival
    else:
        rival = cur_rival

    ref_delta = ref_head[labels] - ref_head[rival]
    cur_delta = cur_head[labels] - cur_head[rival]
    dz = cur_embeddings - ref_embeddings
    dp = cur_delta - ref_delta

    feature_term = (dz * ref_delta).sum(dim=1)
    head_term = (ref_embeddings * dp).sum(dim=1)
    interaction_term = (dz * dp).sum(dim=1)
    ref_margin = (ref_embeddings * ref_delta).sum(dim=1)
    cur_margin = (cur_embeddings * cur_delta).sum(dim=1)
    total_delta = cur_margin - ref_margin

    return MarginDecompositionStats(
        total_margin_delta=float(total_delta.mean().item()),
        feature_term=float(feature_term.mean().item()),
        head_term=float(head_term.mean().item()),
        interaction_term=float(interaction_term.mean().item()),
        ref_margin=float(ref_margin.mean().item()),
        cur_margin=float(cur_margin.mean().item()),
        rival_agreement=float((cur_rival == ref_rival).float().mean().item()),
        n_samples=int(n),
    )


def accuracy_auc(points: Sequence[CurvePoint]) -> float:
    if len(points) < 2:
        return 0.0
    pts = sorted(points, key=lambda p: p.x)
    area = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        area += 0.5 * (a.y + b.y) * (b.x - a.x)
    return float(area)


def piecewise_linear_mstar(memory_to_acc: Dict[float, float], target_acc: float) -> float | None:
    if not memory_to_acc:
        return None
    pts = sorted((float(m), float(a)) for m, a in memory_to_acc.items())
    if pts[0][1] >= target_acc:
        return pts[0][0]
    for (m0, a0), (m1, a1) in zip(pts[:-1], pts[1:]):
        if a0 < target_acc <= a1:
            if abs(a1 - a0) < 1e-12:
                return m1
            ratio = (target_acc - a0) / (a1 - a0)
            return m0 + ratio * (m1 - m0)
    if pts[-1][1] >= target_acc:
        return pts[-1][0]
    return None


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        sample = rng.choice(arr, size=arr.size, replace=True)
        means.append(float(np.mean(sample)))
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi
