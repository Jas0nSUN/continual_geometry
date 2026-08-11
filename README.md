# Continual Geometry

Research code for controlled replay experiments in continual learning. The
package supports the paper narrative:

> fixed replay signal, fixed cosine decision rule, different realized
> classifier-head motion.

The code is organized as a small Python library plus reproducible suite
launchers. It is intended as supplementary material: the defaults preserve the
paper protocol, while environment variables and command-line filters make small
audits and partial reruns possible.

## What Is Included

- Cosine-head continual-learning models: Cosine-ER, SPR, GEO, GEO-RSGD, and
  VFS-SPR++ diagnostic variants.
- Avalanche-locked Task-IL and Class-IL runners.
- Frozen paper suites for Task-IL mechanism identification and Class-IL
  ER-ACE/DER++ head-composition boundary tests.
- Separate tuning-provenance and score-field/calibration blocks.
- JSON-first result records with CSV mirrors for convenience.
- Reproducibility manifests used by the accompanying paper.

## Repository Layout

```text
.
├── src/continual_geometry/      # importable package
│   ├── core.py                  # shared execution, logging, JSON records
│   ├── presets.py               # paper protocol and suite builders
│   ├── models.py                # cosine-head model families
│   ├── strategies.py            # Avalanche strategy adapters
│   ├── runners/                 # Task-IL and Class-IL run_one entry points
│   ├── experiments/             # named paper suites
│   └── scripts/                 # console-script implementations
├── scripts/                     # editable-source command wrappers
├── configs/                     # frozen tuning/protocol manifests
├── docs/                        # reproducibility and suite documentation
├── tests/                       # import and builder smoke tests
├── environment.yml              # pinned conda environment
├── requirements.txt             # pinned pip environment
└── paper_protocol_manifest.json # paper protocol summary
```

## Installation

The full research environment is pinned in `environment.yml` and
`requirements.txt`. The editable package install intentionally avoids installing
PyTorch dependencies by itself, so it does not overwrite a working CUDA stack.

```bash
conda env create -f environment.yml
conda activate CL_env
pip install -e .
```

For quick metadata checks without the full GPU stack, a regular Python
environment can install the package in editable mode and run the lightweight
metadata commands. Full suite execution requires PyTorch, torchvision,
Avalanche, NumPy, and Geoopt.

## Quick Start

List a suite without launching training:

```bash
python scripts/list_suite_specs.py --suite class_il_head_erace_composition_tuned_resweep --limit 5
```

Run the dry debug preview:

```bash
python scripts/run_suite.py --suite debug --preview-only
```

This command still imports the runtime stack. Use it after creating the pinned
environment. Without the full stack, use `list_suite_specs.py` or the tests that
only touch suite builders.

Run a filtered training suite:

```bash
export CG_DEVICE_IDS=0
export WORKERS_PER_GPU=1
python scripts/run_suite.py \
  --suite task_il_main \
  --datasets SplitCIFAR100 \
  --methods spr,geo_rsgd
```

Outputs are written under `outputs/` by default:

```text
outputs/results/json/       # authoritative run records
outputs/results/csv/        # convenience aggregate mirrors
outputs/logs/               # per-run logs
outputs/fail_logs/          # worker tracebacks
```

Set `CG_PROJECT_ROOT=/path/to/workdir` to redirect `data/`, `outputs/`, and
other runtime products outside the repository.

## Asset and License Notes

The package does not redistribute raw benchmark datasets. SplitCIFAR100 and
SplitTinyImageNet are prepared or located through Avalanche/torchvision
constructors, so dataset licenses and terms remain those of the original data
providers. The code records the pinned software stack in `environment.yml`,
`requirements.txt`, and `paper_protocol_manifest.json`; choose the final code
license before public release.

## Evidence Blocks

The package separates evidence rows from tuning provenance:

- Main Task-IL mechanism suites: `task_il_main`,
  `optimizer_fairness_matrix`, `head_step_matched_sweep`,
  `representation_coupling_ladder`, `realized_dynamics_logging`.
- Main Class-IL boundary suites:
  `class_il_head_erace_composition_tuned_resweep`,
  `class_il_head_derpp_composition_tuned_resweep`,
  `class_il_head_combo_tuned_frontier`.
- Tuning provenance suites: `baseline_tuning`, `vfs_tuning`,
  `class_il_head_erace_composition_tuning`,
  `class_il_head_derpp_composition_tuning`, `class_il_head_combo_tuning`.
- Score-field/calibration suites: `class_il_head_erace_ece_gap`,
  `class_il_posthoc_calibration`.

ECE and old/new-gap diagnostics are logged by separate representative-memory
score-field blocks. They are not produced by every cell in the full hcombo
sweep.

See `docs/SUITES.md` for the full suite map and `docs/REPRODUCIBILITY.md` for
the paper rerun recipe.

## Development Checks

```bash
python -m compileall src
pytest
```

Before public release, replace the placeholder `LICENSE` and `CITATION.cff`
repository URL with the final author-approved information.
