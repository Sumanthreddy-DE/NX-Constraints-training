# STATE — NX-Constraints-training

Type: project
Status: active
Last touched: 2026-12-02

<!-- Machine-maintained by /save-session Step 6b. Do not hand-edit rows or dates. -->
<!-- Set `Type: hub` if this folder only routes to sub-projects; hubs get their
     Last touched line bumped and nothing else. -->

## What

Classifier that predicts the NX Motion joint type for a component pair from its mating constraints (TensorFlow, 154 labelled pairs). Research-assistant work at KTmfk, FAU Erlangen.

## Doing

- Nothing in progress.

## Resume here

- 2026-12-02: Fix `classifier-columns-zeroed` (BACKLOG S2) in `train_joint_predictor.py:70-74`, retrain, regenerate model/plots/predictions.csv, then correct the README "two part classifiers" claim. Needs a venv with pandas/tensorflow (not on VPS system Python). Push `03e1652`/`9813bc9` first.
  Handoff: harness/sessions/NX-Constraints-training/2026-12-02-simscape-mapping-readme-session.tmp

## Pipeline

- Ideas not started yet.

## Landmines

- Nothing known yet.

## Done

- 2026-12-02 — scaffolded via new-project-init.sh
- 2026-12-02 — README section mapping NX Motion joints to Simscape Multibody blocks (`03e1652`)
- 2026-12-02 — BACKLOG.md created with `classifier-columns-zeroed` (`9813bc9`)
