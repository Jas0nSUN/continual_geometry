from __future__ import annotations

"""Section 3.2 suite: {cosine, SPR, GEO, GEO-RSGD, VFS-SPR++} + DER++."""

from typing import Dict, List

from continual_geometry.presets import RunSpec, build_classil_head_derpp_composition_runs
from continual_geometry.runners.class_il import run_one as _classil_run_one

RUNS: List[RunSpec] = build_classil_head_derpp_composition_runs()
CSV_NAME = "class_il_head_derpp_composition.csv"


def run_one(spec: RunSpec, csv_name: str = CSV_NAME) -> Dict:
    return _classil_run_one(spec, csv_name=csv_name)
