# Reproducibility Guide

This document describes how to rerun the code package as paper supporting
material. The package is built around named suites; each suite expands into a
fixed list of `RunSpec` records in `continual_geometry.presets`.

## Environment

Create the pinned environment:

```bash
conda env create -f environment.yml
conda activate CL_env
pip install -e .
```

The editable install only exposes the package and console scripts. The pinned
CUDA/PyTorch/Avalanche stack comes from `environment.yml` or `requirements.txt`.

## Data and Output Roots

By default the repository root is the runtime root:

```text
data/       # downloaded datasets
outputs/    # JSON results, logs, plots, failure logs
configs/    # frozen tuning/protocol manifests
```

To keep the repository tree clean during large reruns, redirect runtime products:

```bash
export CG_PROJECT_ROOT=/absolute/path/to/continual_geometry_runs
```

The frozen manifests can also be redirected independently:

```bash
export CG_CONFIG_ROOT=/absolute/path/to/codes/continual_geometry/configs
```

## Main Paper Suites

The paper uses frozen resweeps for evidence. Tuning rows are not averaged into
paired endpoint contrasts.

```bash
export CG_DEVICE_IDS=0
export WORKERS_PER_GPU=1

for suite in \
  task_il_main \
  optimizer_fairness_matrix \
  head_step_matched_sweep \
  representation_coupling_ladder \
  realized_dynamics_logging \
  baseline_resweep_frozen \
  vfs_resweep_frozen \
  task_il_broader_baselines \
  class_il_head_erace_composition_tuned_resweep \
  class_il_head_derpp_composition_tuned_resweep \
  class_il_head_combo_tuned_frontier \
  class_il_vfs_component_ablation \
  class_il_posthoc_calibration
do
  python scripts/run_suite.py --suite "$suite"
done
```

For a partial rerun:

```bash
python scripts/run_suite.py \
  --suite class_il_head_erace_composition_tuned_resweep \
  --datasets SplitCIFAR100 \
  --methods erace_cosine,erace_spr
```

## Tuning Provenance

The tuning suites are representative-memory searches over bounded axes. They
select operating regimes for mechanism probes; they are not presented as
per-budget performance optima.

```bash
for suite in \
  baseline_tuning \
  vfs_tuning \
  class_il_head_erace_composition_tuning \
  class_il_head_derpp_composition_tuning \
  class_il_head_combo_tuning
do
  python scripts/run_suite.py --suite "$suite"
done
```

After tuning, the selectors can regenerate frozen manifests:

```bash
python scripts/select_head_combo_tuning.py \
  --json-root outputs/results/json \
  --out configs/head_combo_tuning/head_combo_best_configs.json
```

The baseline and VFS frozen manifests are already included under
`configs/paper_tuning/`.

## Score-Field Diagnostics

ECE and old/new-gap diagnostics are measured in separate representative-memory
score-field/calibration blocks:

```bash
python scripts/run_suite.py --suite class_il_head_erace_ece_gap
python scripts/run_suite.py --suite class_il_posthoc_calibration
```

These diagnostics characterize the global score-field boundary. They should not
be interpreted as metrics from every cell in the full hcombo sweep.

## Result Records

Each completed run writes one JSON file under `outputs/results/json/`. The JSON
payload contains:

- the stringified `RunSpec`;
- a flat result row with dataset, method, memory, seed, and endpoint metrics;
- constructor arguments accepted by the Avalanche strategy;
- constructor arguments dropped for compatibility with the installed Avalanche
  version.

JSON files are the authoritative records. CSV mirrors are convenience outputs
for quick inspection only.
