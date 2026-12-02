# NX-Constraints-training Backlog

Living list of open issues, deferred work, and known caveats. Updated each session.

**Severity rubric**
- **S1** — blocker / data loss / broken demo. Fix before next ship.
- **S2** — UX gap, missing polish, deferred decision.
- **S3** — tech debt, deprecations, low-impact polish, dead code.

**Conventions**
- New issue → append to correct severity section.
- Mention by short slug in commit body (e.g. "Closes: my-issue-slug").
- On close → move to **Done this session** with commit SHA.
- End of session → user sweeps **Done** → **Archived** (one-line compress).
- Last swept: **2026-12-02** (initialised).

---

## Open — S1 (blocker / broken demo)

_(none yet)_

---

## Open — S2 (UX gap, polish, deferred decisions)

- **classifier-columns-zeroed** — `train_joint_predictor.py:70-74`: `pd.to_numeric(df[col], errors='coerce')` never raises, so the `LabelEncoder` fallback in the `except` never runs. The text part classifiers in `Classifier_1`/`Classifier_2` (`piston`, `screw`, `crank`, ...) become NaN, then 0 via `fillna(0)`, so the model trains with no part-classifier signal. The README ("plus two part classifiers") overstates what the model uses. Fix: label-encode object columns directly (and save the encoders into `preprocessing_objects.pkl` so `predict_joint.py` applies the same mapping), then retrain and regenerate the model, plots and `predictions.csv`. Found 2026-12-02.

---

## Open — S3 (tech debt, deprecations, low-impact polish)

_(none yet)_

---

## Doing

_(items currently being worked — move from Open when started, back to Open if paused.)_

---

## Done this session (2026-12-02)

_(none yet — items move here on close, sweep to Archived at end of session.)_

---

## Archived (older sweeps, compressed)

_(empty — populates over time as one-line entries per sweep.)_
