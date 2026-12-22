# Placeholder-era reports — DO NOT REPORT ANY NUMBER FROM THIS DIRECTORY

Every result under `deprecated_placeholder_era/` was produced **before the real
MHC-II pseudo-sequences were wired in**. These directories are kept only as a
provenance record. Nothing here is valid, and no metric from any file here may
appear in a paper, slide, table, or README.

## The two regimes

| | pseudo-sequences | train rows | test rows | alleles |
|---|---|---|---|---|
| **placeholder (this directory)** | 85/85 SHA-256 placeholder text | **26,038** | **6,510** | **85** |
| **real (everything outside)** | 68/68 real IMGT/HLA 34-mers | 25,628 | 6,407 | 68 |

The placeholder pseudo-sequences were deterministic SHA-256 derivatives of the
allele name (`mhc_pseudo.placeholder_pseudo`). They are **not biologically
meaningful**: the MHC branch of the network carried no real signal, so no
cross-allele, per-allele, or allele-generalisation claim from these runs means
anything.

Allele count differs because `data_pipeline.py` with `require_real_pseudoseq:
true` drops the 17 alleles that have no real 34-mer (beta-only DP/DQ such as
`DPB1*04:01` and `DQB1*03:01`, plus the bare genes `DRB3`, `DRB4`, `DRB5`).

## Why the numbers are not comparable, not merely worse

The row counts differ (6,510 vs 6,407 test rows) and the allele sets differ
(85 vs 68). There is no shared denominator, so **a difference between a number
in here and its real-regime replacement is not a performance change** and must
never be described as one. The correct statement is that the number in here is
invalid and the real-regime number replaces it.

## Timeline (evidence)

- `943e0cd` 2026-09-13 — initial snapshot, `mhc_ii_pseudo.csv` is 85/85 `placeholder`
- **2026-10-25 15:34** — `mhc_ii_pseudo.csv` rewritten to 68/68 `real`
- **2026-10-25 15:35** — `train_data.txt` / `test_data.txt` regenerated (25,628 / 6,407)
- `8526eee` 2026-11-02 — the real table and regenerated datasets committed

Every artifact in this directory predates 2026-10-25 15:34, and each one
self-identifies through its recorded `n_train` / `n_test` / `n_oof`.

## Contents and their real-regime replacements

| moved directory | fingerprint | replaced by |
|---|---|---|
| `reports_ensemble` | `n_oof=26038`, `n_test=6510` | `reports_ensemble_real/` |
| `reports_phase2_affinity_from_scratch` | `26038 / 6510` | `reports_phase2_final/` |
| `reports_phase3_capsnet` | `26038 / 6510` | `reports_phase3_final/` |
| `reports_phase2_shiftexp` | `26038 / 6510` | `reports_phase2_final/` |
| `reports_register_shift` | built from `reports_phase2_shiftexp/checkpoints` | `reports_register_shift_final/` |
| `reports_lomo` | mtimes 2026-09-13 / 2026-10-04 | **nothing yet — must be redone** |

## `reports_lomo` is separately broken

Beyond being placeholder-era, the LOMO run **never finished**:
`lomo_per_allele.csv` contains exactly one row (`DRB1*03:01`, `n_test=2086`)
and `lomo_summary_reagg.json` records `n_alleles: 1`. Any leave-one-MHC-out
claim resting on this directory rests on a single allele from the invalid
regime. LOMO has to be rebuilt from scratch on the real regime; there is no
replacement directory yet.

## The trap that was removed

`ensemble.py` previously defaulted to `PHASE2_DIR=reports_phase2_affinity_from_scratch`
and `PHASE3_DIR=reports_phase3_capsnet`, writing to `reports_ensemble`. Running
it with no environment variables silently regenerated the placeholder ensemble
from its two placeholder parents. The defaults now point at
`reports_phase2_final` / `reports_phase3_final` with `OUT_DIR=reports_ensemble_real`.

## `lomo_pool.stale_2026-10-18.txt`

The LOMO pool cache as it stood on **2026-10-18 21:02** — seven days before the
real pseudo-sequence table landed (2026-10-25 15:34). It holds **32,548 rows
across 85 alleles**, including the 17 alleles that have no real 34-mer, versus
the current **32,035 rows / 68 alleles**.

`lomo._build_pool()` guarded only on `os.path.exists(POOL_PATH)`, so it kept
reusing this file. Every LOMO run on the real regime then died inside
`DataProvider` with:

    KeyError: 17 alleles have no pseudo-sequence: ['DPB1*01:01', ...]

and because the guard only checked for the file's existence, it never
self-healed. `_build_pool()` now validates the cached pool's row count and
allele set against `train_data.txt` + `test_data.txt` and regenerates on
mismatch. Kept here as the provenance record for why no LOMO result exists for
the real regime.
