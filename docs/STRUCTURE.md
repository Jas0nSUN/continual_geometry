# Program Structure

The code is structured around three layers.

## 1. Protocol Layer

`src/continual_geometry/presets.py` defines:

- dataset protocols;
- method families and aliases;
- frozen paper defaults;
- suite builders that expand into `RunSpec` objects.

This file is the contract between the paper and the executable package. A paper
suite should be reproducible from its suite name without hidden command-line
hyperparameters.

## 2. Execution Layer

`src/continual_geometry/core.py` owns shared runtime behavior:

- seeding and deterministic settings;
- dataset construction through Avalanche;
- model construction;
- JSON/CSV result writing;
- logging, failure logs, and runtime manifests.

`src/continual_geometry/suite.py` is the multiprocess orchestrator. It loads a
suite by name, filters it if requested, skips completed JSON records, prepares
datasets, and dispatches workers across visible GPUs.

## 3. Method Layer

`src/continual_geometry/models.py` and
`src/continual_geometry/strategies.py` implement the classifier-head realization
families:

- ambient cosine head;
- spherical projection/retraction;
- geodesic head update;
- optimizer-realized geodesic update;
- VFS-SPR++ diagnostic local/global controller.

The method layer keeps the replay stream, backbone, projection, temperature,
and cosine decision rule fixed when a controlled head-realization suite asks it
to do so.

## Command-Line Layer

The top-level `scripts/` directory contains wrappers that work from an editable
source checkout. The installed console scripts expose the same entry points:

```bash
cg-run-suite
cg-list-suite-specs
cg-aggregate-head-combo
cg-select-head-combo
```

## Runtime Products

Large files are intentionally excluded from the repository:

- downloaded datasets: `data/`;
- run outputs: `outputs/`;
- logs and failure reports: `outputs/logs/`, `outputs/fail_logs/`;
- large CSV/parquet mirrors.

JSON run records are the authoritative experiment artifacts.
