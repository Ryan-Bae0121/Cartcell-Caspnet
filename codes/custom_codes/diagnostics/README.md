# Diagnostics

Post-hoc probes for the GPU 5-fold run. None of them train the main models --
they load `reports_*_gpu600/checkpoints/` and do forward passes, small head
fits, or arithmetic on the saved traces. Paths derive from `__file__`, so run
them from anywhere:

```bash
python -I probe_trunk_linear.py          # 5.12 (1)  frozen-trunk linear probe
python -I probe_trunk_samehead.py        # 5.12 (2)(3) same-capacity MLP head, 5 seeds
HEAD_NORM=ln python -I probe_trunk_samehead.py   # 5.12 (2) LayerNorm control
python -I grad_scale.py                  # 5.12 (0)  per-head gradient norms, 5 seeds
python -I budget_match.py                # 5.13      budget matching from traces
python -I audit_directions.py            # sign audit of every claim in the doc
```

Two rules these scripts exist to enforce, both learned from getting it wrong:

1. **Say which estimator a number uses.** `aggregate_gpu600.py` reports 5-fold
   prediction ensembles; everything here reports per-fold means. They differ by
   0.05-0.09 on the same checkpoints, so mixing them produces impossible
   statements.
2. **Fix the seed and report the spread.** Anything that trains (the head) or
   runs in `model.train()` (the gradient probe) moves from draw to draw. The
   gradient ratio was once reported as 667x from a single unseeded draw; it is
   1.60 [0.30, 129] over five. See section 5.15 of docs/project_status.md for
   the mode/seed/draw table covering every measurement.

`model.eval()` everywhere else, so feature extraction and the saved predictions
are deterministic. The training pipeline itself is NOT -- see section 5.14.

## Reproducing the non-determinism finding (5.14)

```bash
cd ..
for i in 1 2; do
  PHASE2_CONFIG=config/phase2_gpu600.json EPOCHS=3 \
  OUT_DIR=reports_phase2_det$i ONLY_FOLDS=0 python train_phase2.py | grep epoch
done
rm -rf reports_phase2_det1 reports_phase2_det2
```

Same config, same seed, same split. The two runs print different per-epoch val
AUROC and Pearson r, and both differ from `reports_phase2_gpu600`'s trace.
Batch order IS seeded (`iter_batches(..., seed=cfg["seed"] + fold*100 + epoch)`),
so what remains is GPU kernel non-determinism amplified across ~640 optimizer
steps per epoch.

## `replicate_delta.py` — the 5.14 replicate measurement

Compares a fold-0 replicate against the original run. Reads only files already
on disk (`reports_*_rep1/` and `reports_*_gpu600/`): no GPU, no training.

```
python diagnostics/replicate_delta.py
```

To produce the replicate first (about 4 h on a 4090 for both arms):

```
PHASE3_CONFIG=config/phase3_gpu600.json   OUT_DIR=reports_phase3_rep1    \
  ONLY_FOLDS=0 TRACE=1 EPOCHS=600 python train_phase3.py
PHASE3_CONFIG=config/norouting_gpu600.json OUT_DIR=reports_norouting_rep1 \
  ONLY_FOLDS=0 TRACE=1 EPOCHS=600 python train_phase3.py
```

Nothing else changes -- same config, same seed, same `phase2_fold0.pt` to
warm-start from. The runs differ anyway; that is the finding (5.14).

`reports_*_rep*/` is gitignored. A trace committed mid-run looks like a
finished result, and the checkpoints do not belong in git. They are on disk at
`codes/custom_codes/reports_{phase3,norouting}_rep1/` (3.8 MB each).

**Read the output in this order, and do not substitute one block for another.**
Only block (1) -- test metrics at each run's own AUPRC-selected checkpoint --
feeds the pre-registered decision rule. Block (3) exists to stop a specific
overclaim: the epoch-wise cross-run spread in val AUROC/AUPRC is the same size
as the adjacent-epoch jitter inside a single run, so it measures epoch noise,
not run-to-run variation.
