# Config Manifests

This directory contains small JSON manifests used by the paper protocol.

- `head_combo_tuning/head_combo_best_configs.json`: selected head-composition
  defaults from representative-memory tuning.
- `paper_tuning/paper_baseline_frozen_manifest.json`: frozen baseline defaults.
- `paper_tuning/paper_vfs_frozen_manifest.json`: frozen VFS-SPR++ diagnostic
  controller defaults.

The code reads this directory by default. Set `CG_CONFIG_ROOT` to use a
different manifest directory.
