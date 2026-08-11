from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping


def _to_float(v: Any) -> float:
    try:
        if v is None or v == "":
            return float("nan")
        return float(v)
    except Exception:
        return float("nan")


def _score_tuple(row: Mapping[str, Any]) -> tuple:
    acc = _to_float(row.get("mean_final_acc"))
    forget = _to_float(row.get("forgetting"))
    gap = _to_float(row.get("mean_retention_gap"))
    drift = _to_float(row.get("final_prototype_drift"))
    acc_key = acc if acc == acc else float("-inf")
    forget_key = -forget if forget == forget else float("-inf")
    gap_key = -gap if gap == gap else float("-inf")
    drift_key = -drift if drift == drift else float("-inf")
    return (acc_key, forget_key, gap_key, drift_key)


def _read_json_rows(json_root: Path) -> list[dict[str, Any]]:
    if not json_root.exists() or not json_root.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(json_root.glob('*.json')):
        try:
            payload = json.loads(path.read_text(encoding='utf-8'))
        except Exception:
            continue
        row = payload.get('row') if isinstance(payload, dict) else None
        if isinstance(row, dict):
            out = dict(row)
            out.setdefault('run_name', path.stem)
            rows.append(out)
    return rows


def _latest_json_mtime(json_root: Path) -> float:
    latest = 0.0
    if not json_root.exists() or not json_root.is_dir():
        return latest
    for path in json_root.glob('*.json'):
        try:
            latest = max(latest, path.stat().st_mtime)
        except Exception:
            continue
    return latest


def select_baseline_manifest_from_json(
    json_root: Path,
    *,
    manifest_path: Path | None = None,
    search_keys: Mapping[str, Iterable[str]],
) -> Dict[str, Any]:
    rows = _read_json_rows(json_root)
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if str(row.get('tuning_stage', '')).lower() != 'search':
            continue
        dataset = str(row.get('dataset', '')).strip()
        task_type = str(row.get('task_type', '')).strip() or 'classIL'
        method = str(row.get('method', '')).strip()
        if not dataset or not method:
            continue
        if method not in search_keys:
            continue
        grouped.setdefault((dataset, task_type, method), []).append(row)
    manifest: Dict[str, Any] = {}
    for (dataset, task_type, method), items in grouped.items():
        best = max(items, key=_score_tuple)
        override = {}
        for key in search_keys.get(method, []):
            if key in best and best[key] not in {'', None}:
                try:
                    val = float(best[key])
                    if val.is_integer():
                        val = int(val)
                except Exception:
                    val = best[key]
                override[key] = val
        manifest.setdefault(dataset, {}).setdefault(task_type, {})[method] = {
            'override': override,
            'selected_run_name': best.get('run_name'),
            'selector_metric': {
                'primary': 'mean_final_acc',
                'tie_break_1': 'forgetting (lower better)',
                'tie_break_2': 'mean_retention_gap (lower better)',
                'tie_break_3': 'final_prototype_drift (lower better)',
            },
            'selected_metrics': {
                'mean_final_acc': _to_float(best.get('mean_final_acc')),
                'forgetting': _to_float(best.get('forgetting')),
                'mean_retention_gap': _to_float(best.get('mean_retention_gap')),
                'final_prototype_drift': _to_float(best.get('final_prototype_drift')),
            },
        }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    return manifest


def select_vfs_manifest_from_json(
    json_root: Path,
    *,
    manifest_path: Path | None = None,
    base_override: Mapping[str, Any],
    axis_names: Iterable[str],
) -> Dict[str, Any]:
    rows = _read_json_rows(json_root)
    rows = [
        r for r in rows
        if str(r.get('tuning_stage', '')).lower() == 'search'
        and str(r.get('method', '')).strip() == 'vfs_spr_pp'
    ]
    selected = dict(base_override)
    axis_summary: Dict[str, Any] = {}
    for axis in axis_names:
        axis_rows = [r for r in rows if str(r.get('tuning_axis', '')).strip() == axis]
        if not axis_rows:
            continue
        best = max(axis_rows, key=_score_tuple)
        try:
            val = float(best.get(axis))
            if val.is_integer():
                val = int(val)
        except Exception:
            val = best.get(axis)
        selected[axis] = val
        axis_summary[axis] = {
            'selected_value': val,
            'selected_run_name': best.get('run_name'),
            'selected_metrics': {
                'mean_final_acc': _to_float(best.get('mean_final_acc')),
                'forgetting': _to_float(best.get('forgetting')),
                'mean_retention_gap': _to_float(best.get('mean_retention_gap')),
                'final_prototype_drift': _to_float(best.get('final_prototype_drift')),
            },
        }
    manifest: Dict[str, Any] = {
        'global': {
            'override': selected,
            'axis_selection': axis_summary,
            'selector_metric': {
                'primary': 'mean_final_acc',
                'tie_break_1': 'forgetting (lower better)',
                'tie_break_2': 'mean_retention_gap (lower better)',
                'tie_break_3': 'final_prototype_drift (lower better)',
            },
        }
    }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    return manifest


def select_head_combo_manifest_from_json(
    json_root: Path,
    *,
    manifest_path: Path | None = None,
    search_keys: Mapping[str, Iterable[str]] | None = None,
    method_allowlist: Iterable[str] | None = None,
) -> Dict[str, Any]:
    """Select best head-composition tuning overrides from JSON result rows.

    The selector groups by (dataset, task_type, method) and chooses the row with
    the highest mean_final_acc. Ties are broken by lower forgetting, lower
    mean_retention_gap, and lower final_prototype_drift, matching the baseline
    tuning selector used elsewhere in the package.
    """
    rows = _read_json_rows(json_root)
    allowed = {str(m) for m in method_allowlist or []}
    keys_by_method = {str(k): tuple(v) for k, v in (search_keys or {}).items()}

    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        stage = str(row.get('composition_tuning_stage', row.get('tuning_stage', ''))).lower()
        if stage != 'search':
            continue
        dataset = str(row.get('dataset', '')).strip()
        task_type = str(row.get('task_type', '')).strip() or 'classIL'
        method = str(row.get('method', '')).strip()
        if not dataset or not method:
            continue
        if allowed and method not in allowed:
            continue
        if keys_by_method and method not in keys_by_method:
            continue
        grouped.setdefault((dataset, task_type, method), []).append(row)

    manifest: Dict[str, Any] = {}
    for (dataset, task_type, method), items in grouped.items():
        best = max(items, key=_score_tuple)
        override: Dict[str, Any] = {}
        keys = keys_by_method.get(method, tuple())
        if not keys:
            raw_keys = str(best.get('head_combo_tuning_keys', '')).strip()
            keys = tuple(k.strip() for k in raw_keys.split(',') if k.strip())
        for key in keys:
            if key in best and best[key] not in {'', None}:
                try:
                    val = float(best[key])
                    if val.is_integer():
                        val = int(val)
                except Exception:
                    val = best[key]
                override[key] = val
        manifest.setdefault(dataset, {}).setdefault(task_type, {})[method] = {
            'override': override,
            'selected_run_name': best.get('run_name'),
            'selected_tuning_index': best.get('composition_tuning_index', best.get('tuning_index')),
            'selected_tuning_family': best.get('composition_tuning_family', best.get('tuning_family')),
            'selector_metric': {
                'primary': 'mean_final_acc',
                'tie_break_1': 'forgetting (lower better)',
                'tie_break_2': 'mean_retention_gap (lower better)',
                'tie_break_3': 'final_prototype_drift (lower better)',
            },
            'selected_metrics': {
                'mean_final_acc': _to_float(best.get('mean_final_acc')),
                'forgetting': _to_float(best.get('forgetting')),
                'mean_retention_gap': _to_float(best.get('mean_retention_gap')),
                'final_prototype_drift': _to_float(best.get('final_prototype_drift')),
                'final_margin_interaction_term': _to_float(best.get('final_margin_interaction_term')),
            },
        }
    if manifest_path is not None:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding='utf-8')
    return manifest


__all__ = [
    'select_baseline_manifest_from_json',
    'select_vfs_manifest_from_json',
    'select_head_combo_manifest_from_json',
    '_latest_json_mtime',
]
