# cartcell-mhc2-predictor

MHC-II peptide binding affinity/classification predictor, rebuilt locally on top of
the [`s7776d/CapsNet-MHC`](https://github.com/s7776d/CapsNet-MHC) base framework
after the original project's server (`eantec-server`) became unreachable and its
custom code was lost.

This repo contains **only the code and data we rebuilt** (`codes/custom_codes/` +
generated `custom_dataset/`) -- not the upstream base framework (its `Anthem_codes`,
`IEDB_codes`, sample `dataset/`), which you get by cloning the base repo above.
`codes/custom_codes/` is designed to sit inside a clone of that base repo at
`CapsNet-MHC-main/codes/custom_codes/` (its relative import/data paths assume that
layout), so to actually run it: clone the base repo, drop this repo's
`codes/custom_codes/` and `custom_dataset/` into it at the same paths (overwriting
nothing else), then follow the Quickstart below.

## Status (work in progress)

| Stage | State |
|---|---|
| Data pipeline (`data_pipeline.py`) | done |
| Phase 2 -- CNN + Core Register (`models/phase2.py`) | done, trained (5-fold) |
| Phase 3 -- Multi-branch CapsNet + Dynamic Routing (`models/phase3.py`) | done, trained (5-fold, warm-started from Phase 2) |
| Ensemble (`ensemble.py`) | done |
| Per-allele evaluation (>=30 samples) | done (built into `evaluate.py`, runs automatically) |
| LOMO -- leave-one-allele-out (`lomo.py`) | **in progress** (49 alleles x Phase2+Phase3, ~50h CPU) |
| Real MHC-II pseudo-sequences (currently placeholder) | not started |

### 5-fold CV results (OOF)

Real-pseudo-sequence regime: n = 25,628 OOF rows, 68 alleles.

| Model | AUROC | AUPRC | Pearson r | MSE | source |
|---|---|---|---|---|---|
| Phase2 | 0.856 | 0.379 | 0.437 | 0.058 | `reports_phase2_final/` |
| Phase3 | 0.785 | 0.285 | 0.572 | 0.048 | `reports_phase3_final/` |
| Ensemble (alpha=0.5) | 0.849 | 0.379 | 0.556 | 0.050 | `reports_ensemble_real/` |

Phase3 trades classification AUROC for better regression (Pearson r, MSE) than
Phase2 -- the pattern the original project's briefing describes. The alpha sweep
in `reports_ensemble_real/alpha_sweep_oof.csv` shows **AUROC peaks at alpha=1.00**
(i.e. pure Phase2 -- the ensemble buys nothing on AUROC), while Pearson r peaks
near alpha=0.15 and MSE is lowest near alpha=0.10, both Phase3-dominant. The
reported alpha=0.5 is therefore a compromise that is optimal for no single
metric.

> Earlier revisions of this table, and the claim that AUROC peaks near
> alpha=0.65, came from `reports_ensemble/` -- a **placeholder-era** run
> (26,038 OOF / 6,510 test rows, 85 alleles, placeholder MHC pseudo-sequences).
> Those numbers are invalid and were not merely superseded: they were computed
> over a different row set, so no difference between them and the table above is
> interpretable as a performance change. See
> `codes/custom_codes/deprecated_placeholder_era/README.md`.

## Known limitation: placeholder pseudo-sequences

The 34-residue MHC-II allele "pseudo-sequence" encoding (`mhc_pseudo.py`) is
currently a **deterministic placeholder** (SHA256 hash of the allele name mapped to
amino acid letters) rather than a real IMGT/HLA-derived sequence. This was already
an unresolved TODO in the original project before the server was lost (see
`docs/cartcell_rebuild_briefing.md` section 1.4), not something introduced here.

Consequence: the model can't learn real cross-allele binding-groove similarity --
two biologically near-identical alleles (e.g. `DRB1*15:01` / `DRB1*15:02`) get
completely unrelated placeholder vectors, since cryptographic hashing is designed
to make similar inputs produce dissimilar outputs. This caps regression
performance and specifically undermines LOMO (which tests generalization to
alleles unseen in training -- exactly the case placeholder vectors can't support).
All models here use the *same* placeholder scheme, so relative comparisons
(Phase2 vs Phase3 vs Ensemble) stay valid; only the absolute performance ceiling
is affected. Fixing this needs real IMGT/HLA protein sequences plus a
NetMHCIIpan-style binding-groove contact-residue position list -- tracked as a
follow-up, not done in this snapshot.

## Structure

```
codes/custom_codes/
  seq_encoding.py       BLOSUM62 peptide encoding (23-dim) + reduced allele encoding (10-dim)
  mhc_pseudo.py          allele name normalization + pseudo-sequence lookup (placeholder, see above)
  data_pipeline.py        raw CSV -> IC50 transform -> affinity/label -> train/test split
  data_provider.py       TSV -> encoded batches
  models/
    common.py             CoreRegister, PseudoSeqEncoder, DynamicRouting (squash + routing-by-agreement)
    phase2.py             Phase2Model: CNN + Core Register
    phase3.py             Phase3Model: 3-branch CapsNet (56 primary capsules) + Dynamic Routing
  losses.py               Phase2Loss / Phase3Loss (multi-task: BCE + MSE + entropy penalty)
  train_phase2.py         5-fold CV training, resumable per fold
  train_phase3.py         5-fold CV training, resumable per fold, warm-starts from Phase2
  ensemble.py             alpha-sweep + default alpha=0.5 mix of Phase2/Phase3 predictions
  lomo.py                 leave-one-allele-out evaluation, resumable per (allele, model)
  evaluate.py             AUROC/AUPRC/Pearson r/MSE, pooled + per-allele
  resume_utils.py         shared per-fold resume/checkpoint helpers
  config/                 data.json, phase2.json, phase3.json, lomo.json
  run_*.sh                thin wrappers around the *.py entry points
custom_dataset/Anthem_dataset/
  raw/merged_data_without.csv   source data (34,411 peptide-allele pairs)
  train_data.txt, test_data.txt  generated by data_pipeline.py
  mhc_ii_pseudo.csv               allele -> pseudo-sequence table (placeholder)
docs/
  cartcell_rebuild_briefing.md    original project spec, reconstructed from chat history
  cartcell_server_state.md        lost server's data/results/bugfix notes, reconstructed from chat history
```

## Quickstart

```bash
cd codes/custom_codes

# 1) regenerate the dataset
bash run_pipeline.sh

# 2) smoke tests
python models/phase2.py --selftest
python models/phase3.py --selftest
EPOCHS=2 N_FOLDS=2 bash run_train_phase2.sh
EPOCHS=2 N_FOLDS=2 bash run_train_phase3.sh

# 3) full training (CPU; hours)
bash run_full_training.sh      # Phase2 5-fold x30ep -> Phase3 5-fold x40ep, resumable
python ensemble.py
python lomo.py                 # ~50h; ALLELE_LIMIT=5 for a quick subset instead
```

All three training entry points (`train_phase2.py`, `train_phase3.py`, `lomo.py`)
write their result for each fold/allele to disk immediately and skip anything
already on disk on the next run -- a run interrupted by e.g. the machine sleeping
resumes instead of starting over.

See `codes/custom_codes/README.md` for full details on each script, and
`docs/` for the original project spec and server-state reconstruction this
rebuild is based on.
