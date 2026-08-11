#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

DEFAULT_METRICS = [
    "mean_final_acc",
    "mean_forgetting",
    "bwt",
    "final_prototype_drift",
    "final_margin_feature_term",
    "final_margin_interaction_term",
    "run_mean_realized_angular_step_deg",
]

SUITE_SUFFIXES = {
    "class_il_head_erace_composition": "erace_hcombo",
    "class_il_head_derpp_composition": "derpp_hcombo",
    "class_il_head_der_composition": "der_hcombo",
    "class_il_head_combo_frontier": "frontier_hcombo",
    "class_il_head_erace_composition_tuning": "erace_hcombo_tuning",
    "class_il_head_derpp_composition_tuning": "derpp_hcombo_tuning",
    "class_il_head_combo_tuning": "frontier_hcombo_tuning",
    "class_il_head_erace_composition_tuned_resweep": "erace_hcombo_tuned",
    "class_il_head_derpp_composition_tuned_resweep": "derpp_hcombo_tuned",
    "class_il_head_combo_tuned_frontier": "frontier_hcombo_tuned",
}


def _as_float(v: Any) -> float | None:
    try:
        x = float(v)
    except Exception:
        return None
    return x if math.isfinite(x) else None


def _load_rows(json_root: Path, suite: str) -> list[dict[str, Any]]:
    suffix = SUITE_SUFFIXES.get(suite, "")
    rows = []
    for path in sorted(json_root.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        row = payload.get("row", {}) if isinstance(payload, dict) else {}
        if not isinstance(row, dict):
            continue
        run_name = str(row.get("run_name", path.stem))
        comp = str(row.get("composition_suite", ""))
        if suffix and not (run_name.endswith(suffix) or comp == suffix):
            continue
        rows.append(row)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate JSON outputs from head-composition suites.")
    ap.add_argument("--json-root", type=Path, default=Path("outputs/results/json"))
    ap.add_argument("--suite", choices=sorted(SUITE_SUFFIXES), default="class_il_head_combo_frontier")
    ap.add_argument("--out", type=Path, default=Path("outputs/results/head_combo_summary.csv"))
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    args = ap.parse_args()

    metrics = [m.strip() for m in args.metrics.split(",") if m.strip()]
    rows = _load_rows(args.json_root, args.suite)
    groups: dict[tuple[str, str, Any, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (
            str(r.get("dataset")),
            str(r.get("method")),
            r.get("mem_size", r.get("memory")),
            str(r.get("strategy_family", r.get("method"))),
            str(r.get("head_family_method", r.get("method"))),
        )
        groups[key].append(r)

    out_rows = []
    for (dataset, method, memory, strategy_family, head_family), vals in sorted(groups.items()):
        out = {
            "dataset": dataset,
            "method": method,
            "memory": memory,
            "strategy_family": strategy_family,
            "head_family_method": head_family,
            "n": len(vals),
        }
        for m in metrics:
            xs = [_as_float(v.get(m)) for v in vals]
            xs = [x for x in xs if x is not None]
            out[f"{m}_mean"] = mean(xs) if xs else ""
            out[f"{m}_std"] = stdev(xs) if len(xs) >= 2 else (0.0 if xs else "")
        out_rows.append(out)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(out_rows[0].keys()) if out_rows else ["dataset", "method", "memory", "strategy_family", "head_family_method", "n"]
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"loaded_rows={len(rows)} groups={len(out_rows)} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
