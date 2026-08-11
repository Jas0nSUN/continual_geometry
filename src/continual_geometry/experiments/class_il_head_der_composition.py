from __future__ import annotations

"""Optional control suite: {cosine, SPR, GEO, GEO-RSGD, VFS-SPR++} + pure DER (beta=0)."""

from typing import Dict, List

from continual_geometry.presets import RunSpec, build_classil_head_der_composition_runs
from continual_geometry.runners.class_il import run_one as _classil_run_one

RUNS: List[RunSpec] = build_classil_head_der_composition_runs()
CSV_NAME = "class_il_head_der_composition.csv"


def run_one(spec: RunSpec, csv_name: str = CSV_NAME) -> Dict:
    return _classil_run_one(spec, csv_name=csv_name)
