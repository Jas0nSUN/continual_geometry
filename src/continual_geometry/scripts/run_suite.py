#!/usr/bin/env python3
from __future__ import annotations

import os

# Set CPU-thread caps before importing torch/continual_geometry.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_THREADS", "1")
os.environ.setdefault("TORCH_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import argparse
import os
import sys
from pathlib import Path


def _set_env(name: str, value):
    if value is None:
        return
    if isinstance(value, bool):
        os.environ[name] = "1" if value else "0"
    else:
        os.environ[name] = str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a continual_geometry suite with optional runtime overrides.")
    parser.add_argument("--suite", default=os.getenv("SUITE_NAME", "task_il_main"), help="Suite name, e.g. task_il_main")
    parser.add_argument("--backbone", default=os.getenv("CG_BACKBONE", ""), help="Override backbone for all selected runs, e.g. simple_cnn")
    parser.add_argument("--backbone-map", default=os.getenv("CG_BACKBONE_MAP", ""), help="Dataset-specific backbone overrides, e.g. SplitCIFAR100:simple_cnn,SplitTinyImageNet:resnet18")
    parser.add_argument("--methods", default=os.getenv("CG_ONLY_METHODS", ""), help="Comma-separated method filter")
    parser.add_argument("--datasets", default=os.getenv("CG_ONLY_DATASETS", ""), help="Comma-separated dataset filter")
    parser.add_argument("--workers-per-gpu", type=int, default=int(os.getenv("WORKERS_PER_GPU", "1")), help="Worker count per visible GPU")
    parser.add_argument("--fail-fast", action="store_true", default=os.getenv("FAIL_FAST", "0") in {"1", "true", "True"}, help="Stop on first worker failure")
    parser.add_argument("--no-shuffle", action="store_true", help="Disable spec shuffling")
    parser.add_argument("--preview-only", action="store_true", help="Set debug smoke mode to preview without dataset prep")
    args = parser.parse_args()

    _set_env("SUITE_NAME", args.suite)
    _set_env("CG_BACKBONE", args.backbone.strip())
    _set_env("CG_BACKBONE_MAP", args.backbone_map.strip())
    _set_env("CG_ONLY_METHODS", args.methods.strip())
    _set_env("CG_ONLY_DATASETS", args.datasets.strip())
    _set_env("WORKERS_PER_GPU", args.workers_per_gpu)
    _set_env("FAIL_FAST", args.fail_fast)
    if args.no_shuffle:
        _set_env("SHUFFLE_SPECS", 0)
    if args.preview_only:
        _set_env("CG_SMOKE_EXECUTE", "preview")

    package_root = Path(__file__).resolve().parents[1]
    project_root = package_root.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from continual_geometry import suite

    return int(suite.main())


if __name__ == "__main__":
    raise SystemExit(main())
