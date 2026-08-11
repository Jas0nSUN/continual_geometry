#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

from continual_geometry.auto_tuning import select_head_combo_manifest_from_json
from continual_geometry.presets import (
    HEAD_COMBO_ALL_METHODS,
    HEAD_COMBO_TUNING_MANIFEST_JSON,
    HEAD_COMBO_TUNING_SEARCH_KEYS,
)


def main() -> int:
    ap = argparse.ArgumentParser(description="Select best head-composition tuning configs from JSON results.")
    ap.add_argument("--json-root", type=Path, default=Path("outputs/results/json"))
    ap.add_argument("--out", type=Path, default=HEAD_COMBO_TUNING_MANIFEST_JSON)
    ap.add_argument("--methods", default=",".join(HEAD_COMBO_ALL_METHODS), help="Comma-separated methods to include")
    args = ap.parse_args()

    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    manifest = select_head_combo_manifest_from_json(
        args.json_root,
        manifest_path=args.out,
        search_keys={k: v for k, v in HEAD_COMBO_TUNING_SEARCH_KEYS.items() if k in methods},
        method_allowlist=methods,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True))
    print(f"saved_manifest={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
