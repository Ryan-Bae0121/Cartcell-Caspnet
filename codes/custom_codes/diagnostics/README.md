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

## `argmax_plateau.py` — how much information is in the selected epoch?

Reads the traces already on disk; no GPU. Four blocks:

```
python diagnostics/argmax_plateau.py
```

(A) the near-tie set of each run's val-AUPRC argmax. (B) whether 5.13's
"Phase2's argmax lies inside the budget-matched window" would survive a rerun.
(C) whether one run's near-tie set predicts the other run's argmax -- it does
not, which is what makes (B) only a conditional answer. (D) the check that
under the PRIMARY rule the window inclusion is an algebraic identity, not a
measurement: the window is `auprc_argmax(phase2) + argmax(other)` and the
second term cannot be negative.

(D) is the one to read first. It is the reason 5.13's conclusion survives the
replicate while 5.13's 2.09x budget ratio does not -- the conclusion rests on
arithmetic, the ratio on one draw of two argmax positions that move by
hundreds of epochs between runs.

## Sign convention

The document writes every signed routing difference as `no-routing − Phase3`,
the aggregate file's own direction. The flipped `phase3 − norouting` form
("routing's contribution") is banned: while both were in use,
`audit_directions.py` had to accept either sign for norouting pairs, and that
is precisely why it could not catch a mislabelled difference in 5.14. One
convention means the audit enforces one sign rule.

## How `audit_directions.py` classifies a number

By the DECLARATION of the passage it sits in -- line, then block, then the
paragraph above, then the section default -- never by its value. There is no
value allowlist and no exemptions. A number that cannot be classified is
reported so the DOCUMENT gets annotated; three rounds of value-based
exemptions each hid a real finding. See its module docstring.

## `full_replicate_delta.py`

Compares the full 15-run replicate (`reports_*_repfull`) against the original
15 runs. Read block **(0)** before any other number in its output: it
re-derives from the configs, the trace lengths and the fold reports whether
each replicate arm actually ran the original protocol. For the 2026-12-06 run
it did not -- the driver omitted `PHASE2_CONFIG`, so Phase2 ran 50 epochs with
the composite selection rule instead of 600 with AUPRC, and both capsule arms
warm-started from that off-protocol Phase2.

Every later block is gated on (0):

- **(1)** per-fold test metrics for all six runs. Descriptive; always valid.
- **(2)/(3)** per-fold and ensemble delta (replicate − original). VOID for
  Phase2, CONFOUNDED for the capsule arms.
- **(4)** the contrast `no-routing − Phase3` computed inside each set. Better
  than (2)/(3), because the warm-start cancels *within* a set -- but not clean,
  because it does not cancel *between* the sets, which were warm-started from
  different Phase2 runs.
- **(5)** fold 0 only, where a third draw (`reports_*_rep1`) shares the
  ORIGINAL warm-start. A→B is then training noise alone and A→C adds the
  warm-start change, which separates the two causes at n=1 per cell.

The gating is the point. Running this script first would have caught the
protocol slip in seconds instead of after 10 hours of GPU time; the project
status document now lists block (0) as a required post-run check.

## The replicate-set estimator class

`audit_directions.py` has a third declared class beside aggregate and
per-fold: `REP_WORDS` marks a number that comes from a replicate run set. Such
a number has the aggregate estimator, so calling it per-fold would be a lie,
but it is not a cell of the original aggregate file and a truth lookup reports
it as unsourced. It is declared in the document, counted separately in the
report, and sourced to `full_replicate_delta.py`. The word list is kept narrow
on purpose -- the bare word 복제 is not in it, because that word alone once
exempted a genuine aggregate citation.

## reporting_rule_verdict.py

The frozen reporting rule of section 5.14, executed. The rule was written
twenty minutes after the second replicate started and before any of its
numbers existed; this script holds its three bands as constants so that
applying them stays arithmetic rather than becoming a judgement made after
seeing the deltas.

Run it as `REP_SET=rep2 python diagnostics/reporting_rule_verdict.py`.

Three exit codes, and the two refusals matter more than the verdict:

* **exit 3 — not judging yet.** Some arm has fewer than five fold reports.
  Guard 1 of the rule reports every claim from one complete run set, so a
  partial verdict is not a cheaper verdict, it is subsetting.
* **exit 2 — refusing to judge.** An arm's epoch count or `selected_on`
  differs from the original's. This is the gate the first full replicate
  would have failed, and a verdict computed from that run would have been a
  verdict about a different experiment.
* **exit 0 — judged.** Every row of the claim table is printed whether it
  moved or not.

The `delta` on every row is a 5-fold prediction ensemble on both sides. The
per-fold sign-agreement block at the end is printed because the record should
not be the verdict alone; it is never a trigger, and the two estimators never
appear in one table.

The selection-rule reversal row spans `auprc` and `composite`, so it cannot
be read off the primary checkpoints' test TSVs. Until
`reports_<set>_aggregate.json` exists it prints WITHHELD with the command
that would produce it. A sign flip is asserted to satisfy the rule's claim
that flipping implies band 1, rather than trusted to.

## The out_dir override in aggregate_gpu600.py

`--out-dir phase2=... phase3=... norouting=...` points the aggregate at a
replicate run set. The mapping is explicit because the directories are not
suffixes of one another (`reports_phase3_norouting_gpu600` against
`reports_norouting_rep2`), and partial overrides are rejected: leaving one
model on the config default would put a replicate and the original on the two
sides of a single difference cell. The override is recorded in
`provenance.out_dir_override`, and `provenance.run` says REPLICATE, so the
output file cannot later be quoted as the original run's.

## Three truth tables, not one (2026-12-07)

`audit_directions.py` used to hold one ground truth, the original run's
aggregate, and anything else had to be *declared and skipped*. A skip that
lasts is an exemption nobody audits, so the replicate numbers now get looked
up too:

| table | file | what is in it |
|---|---|---|
| original | `reports_gpu600_aggregate.json` | `differences`, estimate and both CI bounds |
| 2nd replicate | `reports_rep2_aggregate.json` | the same cells for the replicate run set |
| verdict | `reports_rep2_verdict.json` | each claim's orig / replicate / delta / effect, and the absolute shift behind it |

The third exists because a verdict delta is a difference of two difference
cells and an absolute shift is a difference of two absolute cells: neither is
a cell of any aggregate, and only the verdict script knows how it was formed.
It writes them out rather than leaving the document to assert them.

One class is still unchecked, and is counted on its own line: the **first**
full replicate, whose numbers `full_replicate_delta.py` prints without
storing. Splitting it from the second replicate is what revealed that a single
`복제 집계` keyword had been checking repfull's values against rep2's table.

A **comparison line** — one that quotes the original and the replicate side by
side, as every verdict-table row does — is narrowed to a single claim's four
values when the row names its claim. When it names none, it falls back to the
union of the three tables, which is a weaker check; that count is reported
separately so the weakening stays visible.
