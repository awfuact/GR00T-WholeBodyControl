# SONIC Direct Fine-Tune Data Splits

This directory defines fixed bones-seed splits for medium-scale SONIC direct fine-tuning.

## Split Definition

- Source robot motions: `data/motion_lib_bones_seed/robot_filtered`
- Source SMPL motions: `data/smpl_filtered`
- Split universe: robot motion keys that also have a matching SMPL `.pkl`
- Seed: `sonic_direct_finetune_bones_seed_v1_20260708`
- Algorithm: sort by `sha256("<seed>:<motion_key>")`; use the first 10% for `train_debug_10pct` and the next 10% for `test_10pct`

Current counts:

- Robot motions: `129785`
- SMPL motions: `131454`
- Split universe: `129778`
- Train-debug split: `12978`
- Test split: `12978`

## Files

- `make_sonic_direct_finetune_splits.py`: regenerates the key lists and local symlink data directories.
- `sonic_direct_finetune_bones_seed_train_debug_10pct_keys.txt`: fixed train-debug motion keys.
- `sonic_direct_finetune_bones_seed_test_10pct_keys.txt`: fixed test motion keys.
- `sonic_direct_finetune_bones_seed_split_summary.json`: machine-readable split summary.

## Local Data Paths

The generated symlink directories are under ignored `data/` paths:

- Train-debug robot motions: `data/sonic_direct_finetune_splits/train_debug_10pct/robot_filtered`
- Train-debug SMPL motions: `data/sonic_direct_finetune_splits/train_debug_10pct/smpl_filtered`
- Test robot motions: `data/sonic_direct_finetune_splits/test_10pct/robot_filtered`
- Test SMPL motions: `data/sonic_direct_finetune_splits/test_10pct/smpl_filtered`

Use these overrides for medium-scale train-debug:

```bash
"++manager_env.commands.motion.motion_lib_cfg.motion_file=data/sonic_direct_finetune_splits/train_debug_10pct/robot_filtered" \
"++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=data/sonic_direct_finetune_splits/train_debug_10pct/smpl_filtered"
```

Use these overrides for held-out split evaluation:

```bash
"++manager_env.commands.motion.motion_lib_cfg.motion_file=data/sonic_direct_finetune_splits/test_10pct/robot_filtered" \
"++manager_env.commands.motion.motion_lib_cfg.smpl_motion_file=data/sonic_direct_finetune_splits/test_10pct/smpl_filtered"
```
