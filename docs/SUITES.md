# Suite Map

Suites are named evidence blocks. They are intentionally explicit: command-line
flags can filter methods and datasets, but the paper protocol itself lives in
the `RunSpec` builders in `src/continual_geometry/presets.py`.

## Lightweight Checks

| Suite | Purpose |
| --- | --- |
| `debug` | Small smoke suite for routing, JSON writing, and optional dry previews. |

## Task-IL Mechanism Identification

| Suite | Purpose |
| --- | --- |
| `task_il_main` | Controlled cosine-head family under fixed replay. |
| `optimizer_fairness_matrix` | Optimizer and step-regime comparison. |
| `head_step_matched_sweep` | Head-step sensitivity and matched-step controls. |
| `representation_coupling_ladder` | Frozen/partial-coupling representation controls. |
| `realized_dynamics_logging` | Tangent step, angular step, and gradient-alignment diagnostics. |
| `task_il_broader_baselines` | Broader replay baseline context. |

## Class-IL Boundary Tests

| Suite | Purpose |
| --- | --- |
| `class_il_head_erace_composition_tuned_resweep` | ER-ACE global competition control crossed with local head realization. |
| `class_il_head_derpp_composition_tuned_resweep` | DER++ replay-supervision control crossed with local head realization. |
| `class_il_head_combo_tuned_frontier` | Combined head-composition frontier using frozen selected defaults. |
| `class_il_vfs_component_ablation` | Local/global diagnostic-controller ablations. |
| `class_il_mechanism_compare` | Class-IL mechanism comparison context. |

## Tuning Provenance

| Suite | Purpose |
| --- | --- |
| `baseline_tuning` | Representative-memory baseline operating-regime search. |
| `vfs_tuning` | Representative-memory VFS controller-axis search. |
| `class_il_head_erace_composition_tuning` | ER-ACE head-composition tuning block. |
| `class_il_head_derpp_composition_tuning` | DER++ head-composition tuning block. |
| `class_il_head_combo_tuning` | Shared head-composition tuning frontier. |

Tuning suites choose bounded regimes for later frozen resweeps. They are kept
separate from the paired evidence rows.

## Score-Field and Calibration Blocks

| Suite | Purpose |
| --- | --- |
| `class_il_head_erace_ece_gap` | Representative-memory ECE and old/new-gap logging for ER-ACE hcombo cells. |
| `class_il_posthoc_calibration` | Post-hoc calibration and score-field diagnostics. |

ECE and old/new gap are measured in separate representative-memory score-field
blocks, not in the full hcombo sweep.

## Legacy or Context Suites

| Suite | Purpose |
| --- | --- |
| `class_il_head_erace_composition` | Earlier unfrozen ER-ACE composition context. |
| `class_il_head_derpp_composition` | Earlier unfrozen DER++ composition context. |
| `class_il_head_der_composition` | Optional DER control with beta set to zero. |
| `class_il_head_combo_frontier` | Earlier unfrozen combined frontier context. |
| `class_il_vfs_ablations` | Earlier VFS ablation naming retained for compatibility. |

These suites remain available so older result records can be inspected, but the
paper-facing evidence should use the frozen resweep suites listed above.
