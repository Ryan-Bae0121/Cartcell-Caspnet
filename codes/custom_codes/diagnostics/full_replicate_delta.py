"""Full-protocol replicate (15 runs) vs the original 15 runs.

READ (0) FIRST. The Phase2 arm of this replicate did NOT run the original
protocol: the driver omitted PHASE2_CONFIG=config/phase2_gpu600.json, so
train_phase2.py fell back to config/phase2.json -- 50 epochs instead of 600,
and early_stop_metric ["auroc","pearson_r"] instead of the pre-registered
"auprc". Block (0) re-derives that from the configs and the fold reports rather
than taking it on trust, and every later block is gated on what it finds.

What that costs, by block:

  (1) per-fold test metrics, all six runs. Descriptive; always valid.
  (2) per-fold delta (replicate - original), 5 paired draws per model.
      Phase2: VOID (different budget and different selection rule).
      Phase3 / no-routing: CONFOUNDED -- config-identical to their originals,
      but warm-started from the off-protocol Phase2, so the delta mixes run
      noise with a changed warm-start source. Not a reproducibility estimate.
  (3) ensemble delta, same gating as (2).
  (4) the routing contrast no-routing - Phase3, computed WITHIN each 15-run
      set. Better than (2)/(3) but still NOT a clean second draw: inside
      one set both arms share the same warm-start, so the contrast is well
      defined there, but the two sets were warm-started from DIFFERENT
      Phase2 runs, so the change between them mixes training noise with
      warm-start dependence. It shows the reported contrast is not stable;
      it cannot say which of the two causes moved it.
  (5) fold 0 only, where extra draws exist. reports_*_rep1 shares the
      ORIGINAL warm-start, so A -> B is a pure training-noise redraw of the
      contrast; A -> C adds the off-protocol warm-start change on top, and
      A -> D (reports_*_rep2, if present) a legitimate warm-start redraw.
      n=1 per cell: this attributes, it does not estimate a spread.

Sign convention, document-wide: no-routing - Phase3. No other direction.
Estimators are labelled per block and never mixed in one table.

Reads only files already on disk. No GPU, no training.

  python diagnostics/full_replicate_delta.py              # vs *_repfull
  REP_SET=rep2 python diagnostics/full_replicate_delta.py # vs *_rep2

The VOID / CONFOUNDED / VALID label on each delta is derived from block (0),
not written in by hand, so pointing this at a different run set cannot leave
a stale verdict behind.
"""

import io
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from data_provider import DataProvider   # noqa: E402
from evaluate import pooled_metrics      # noqa: E402

out = io.open(1, "w", encoding="utf-8", closefd=False)
METS = ["auroc", "auprc", "pearson_r", "mse"]
NF = 5

# Which replicate run set to compare against the originals. The first full
# replicate (repfull) stays the default so its published output stays
# reproducible; REP_SET=rep2 points the same blocks at the re-run.
REP = os.environ.get("REP_SET", "repfull")

# (model, original dir, replicate dir, config the run SHOULD have used)
ARMS = [
    ("phase2",    "reports_phase2_gpu600",           "reports_phase2_%s" % REP,
     "config/phase2_gpu600.json"),
    ("phase3",    "reports_phase3_gpu600",           "reports_phase3_%s" % REP,
     "config/phase3_gpu600.json"),
    ("norouting", "reports_phase3_norouting_gpu600",
     "reports_norouting_%s" % REP, "config/norouting_gpu600.json"),
]


def reports(d):
    return [json.load(open(os.path.join(d, "fold_report_%d.json" % k)))
            for k in range(NF)]


def fold_preds(d, k):
    t = pd.read_csv(os.path.join(d, "test_fold%d.tsv" % k), sep="\t")
    return t["cls_prob"].values, t["reg_yhat"].values


def metrics_from(dp, prob, yhat):
    return pooled_metrics(pd.DataFrame(
        {"HLA": dp.alleles, "label": dp.labels, "affinity": dp.affinities,
         "cls_prob": prob, "reg_yhat": yhat}))


# ---------------------------------------------------------------- (0)
out.write("= (0) PROTOCOL INTEGRITY -- did each replicate arm run the "
          "original protocol? =\n\n")
out.write("replicate run set: %s\n\n" % REP)
want = json.load(open("config/phase2_gpu600.json"))
out.write("%-10s %-28s %-22s %s\n"
          % ("model", "epochs orig / rep (trace)", "selected_on orig / rep",
             "verdict"))
status = {}
for tag, od, rd, cfgp in ARMS:
    pre = "phase2" if tag == "phase2" else "phase3"
    ne = []
    for d in (od, rd):
        p = os.path.join(d, "trace", "%s_fold0.jsonl" % pre)
        ne.append(sum(1 for l in io.open(p, encoding="utf-8") if l.strip()))
    so = [sorted({r["selected_on"] for r in reports(d)}) for d in (od, rd)]
    ok = ne[0] == ne[1] and so[0] == so[1]
    status[tag] = ok
    out.write("%-10s %-28s %-22s %s\n"
              % (tag, "%d / %d" % (ne[0], ne[1]),
                 "%s / %s" % (",".join(so[0]), ",".join(so[1])),
                 "faithful" if ok else "*** OFF PROTOCOL ***"))
out.write("\nselected epochs per fold:\n")
for tag, od, rd, _ in ARMS:
    out.write("  %-10s orig %-22s rep %s\n"
              % (tag, [r["best_epoch"] for r in reports(od)],
                 [r["best_epoch"] for r in reports(rd)]))
out.write("\nwarm-start source of the replicate capsule arms: "
          "reports_phase2_%s/checkpoints/phase2_fold{k}.pt\n"
          "  -> the PRIMARY checkpoint of that run's own Phase2 arm, which "
          "block (0) judges %s.\n"
          % (REP, "faithful" if status["phase2"] else "OFF PROTOCOL"))
if status["phase2"]:
    out.write("  A faithful Phase2 arm makes the capsule deltas below a\n"
              "  legitimate full re-run -- which INCLUDES a redrawn\n"
              "  warm-start. It is not training noise at a fixed\n"
              "  warm-start. See the pre-registered note in 5.14.\n")



def _gate(tag, short):
    """How much of a replicate delta this arm's delta actually is. Derived
    from block (0), never hardcoded: an arm that broke protocol is VOID, and
    a faithful capsule arm is still only as good as the Phase2 it
    warm-started from."""
    if not status[tag]:
        return "VOID" if short else "VOID -- off protocol, not a replicate"
    if not status["phase2"]:
        return ("CONFOUNDED" if short else
                "CONFOUNDED -- off-protocol warm-start source")
    if short:
        return "VALID"
    return ("VALID -- full re-run draw; for the capsule arms this INCLUDES "
            "a redrawn warm-start, so it is not noise alone")


cfg = json.load(open("config/phase2_gpu600.json"))
dp = DataProvider(cfg["test_txt"], cfg["pseudo_csv"])

# ---------------------------------------------------------------- (1)
out.write("\n\n= (1) TEST metrics per fold, each run's own primary checkpoint "
          "[estimator: per-fold] =\n\n")
PF = {}   # (tag, which) -> {fold: metrics}
ENS = {}  # (tag, which) -> metrics
out.write("%-10s %-5s %-5s %8s %8s %8s %8s\n"
          % ("model", "run", "fold", "AUROC", "AUPRC", "r", "MSE"))
for tag, od, rd, _ in ARMS:
    for which, d in (("orig", od), ("rep", rd)):
        per = {}
        probs, yhats = [], []
        for k in range(NF):
            p, y = fold_preds(d, k)
            probs.append(p)
            yhats.append(y)
            m = metrics_from(dp, p, y)
            per[k] = m
            out.write("%-10s %-5s %-5d %8.4f %8.4f %8.4f %8.4f\n"
                      % (tag, which, k, m["auroc"], m["auprc"],
                         m["pearson_r"], m["mse"]))
        PF[(tag, which)] = per
        ENS[(tag, which)] = metrics_from(dp, np.mean(probs, axis=0),
                                         np.mean(yhats, axis=0))
    out.write("\n")

out.write("ensemble check vs each run's own test_metrics.json pooled "
          "(path verification, 4dp):\n")
for tag, od, rd, _ in ARMS:
    for which, d in (("orig", od), ("rep", rd)):
        j = json.load(open(os.path.join(d, "test_metrics.json")))["pooled"]
        e = ENS[(tag, which)]
        worst = max(METS, key=lambda k: abs(j[k] - e[k]))
        d = abs(j[worst] - e[worst])
        out.write("  %-10s %-5s max |diff| %.2e on %s%s\n"
                  % (tag, which, d, worst,
                     "   *** REAL MISMATCH ***" if d > 1e-3 else ""))
out.write("  (float32 round-trip through the TSV; under 1e-3 is the file\n"
          "   format, not a disagreement. A 4dp equality test flags these\n"
          "   at a rounding boundary, so the diff is printed instead.)\n")

# ---------------------------------------------------------------- (2)
out.write("\n\n= (2) per-fold delta (replicate - original), 5 paired draws "
          "[estimator: per-fold] =\n\n")
for tag, od, rd, _ in ARMS:
    gate = _gate(tag, False)
    out.write("%s  [%s]\n" % (tag, gate))
    out.write("  %-10s %s %9s %9s\n"
              % ("metric", " ".join("  fold%d" % k for k in range(NF)),
                 "mean|d|", "max|d|"))
    for m in METS:
        ds = [PF[(tag, "rep")][k][m] - PF[(tag, "orig")][k][m]
              for k in range(NF)]
        a = [abs(x) for x in ds]
        out.write("  %-10s %s %9.4f %9.4f\n"
                  % (m, " ".join("%+7.4f" % x for x in ds),
                     sum(a) / len(a), max(a)))
    out.write("\n")

# ---------------------------------------------------------------- (3)
out.write("\n= (3) ensemble delta (replicate - original) "
          "[estimator: 5-fold prediction ensemble] =\n\n")
out.write("%-10s %s\n" % ("model", " ".join("%10s" % m for m in METS)))
for tag, od, rd, _ in ARMS:
    out.write("%-10s %s   [%s]\n"
              % (tag, " ".join("%+10.4f" % (ENS[(tag, "rep")][m]
                                            - ENS[(tag, "orig")][m])
                               for m in METS),
                 _gate(tag, True)))

# ---------------------------------------------------------------- (4)
out.write("\n\n= (4) the routing contrast, computed WITHIN each 15-run set "
          "=\n\n")
out.write("Convention: no-routing - Phase3. Inside one set both arms share\n"
          "the same warm-start, budget and selection rule, so the contrast\n"
          "is well defined in each set. But the two sets were warm-started\n"
          "from DIFFERENT Phase2 runs, so d-of-d mixes training noise with\n"
          "warm-start dependence. (5) separates the two at fold 0.\n")

out.write("\n[estimator: per-fold]  no-routing - Phase3\n")
out.write("  %-10s %-5s %s %9s\n"
          % ("metric", "set", " ".join("  fold%d" % k for k in range(NF)),
             "mean"))
pf_c = {}
for m in METS:
    for which in ("orig", "rep"):
        c = [PF[("norouting", which)][k][m] - PF[("phase3", which)][k][m]
             for k in range(NF)]
        pf_c[(m, which)] = c
        out.write("  %-10s %-5s %s %+9.4f\n"
                  % (m, which, " ".join("%+7.4f" % x for x in c),
                     sum(c) / len(c)))
    out.write("  %-10s %-5s %s %+9.4f   <- draw-to-draw change in the "
              "contrast\n"
              % ("", "d-of-d",
                 " ".join("%+7.4f" % (pf_c[(m, "rep")][k]
                                      - pf_c[(m, "orig")][k])
                          for k in range(NF)),
                 sum(pf_c[(m, "rep")]) / NF - sum(pf_c[(m, "orig")]) / NF))
    same = sum(1 for k in range(NF)
               if (pf_c[(m, "orig")][k] > 0) == (pf_c[(m, "rep")][k] > 0))
    out.write("  %-10s sign agreement across the two draws: %d/5 folds\n\n"
              % ("", same))

out.write("[estimator: 5-fold prediction ensemble]  no-routing - Phase3\n")
out.write("  %-10s %10s %10s %10s\n" % ("metric", "orig", "rep", "d-of-d"))
for m in METS:
    a = ENS[("norouting", "orig")][m] - ENS[("phase3", "orig")][m]
    b = ENS[("norouting", "rep")][m] - ENS[("phase3", "rep")][m]
    out.write("  %-10s %+10.4f %+10.4f %+10.4f%s\n"
              % (m, a, b, b - a,
                 "   SIGN FLIPPED" if (a > 0) != (b > 0) else ""))

out.write("\nIdentity note: (4)'s d-of-d is an arithmetic rearrangement\n"
          "of the same six runs used in (2)/(3), not an independent\n"
          "measurement. It is reportable where (2)/(3) are not because the\n"
          "warm-start term cancels INSIDE each set -- not because it adds\n"
          "information, and not because it cancels BETWEEN the sets, which\n"
          "it does not.\n")

# ---------------------------------------------------------------- (5)
out.write("\n\n= (5) fold 0: separating training noise from the "
          "warm-start change [estimator: per-fold] =\n\n")
SETS = [("A orig gpu600", "reports_phase3_gpu600",
         "reports_phase3_norouting_gpu600", "orig P2 (600, auprc)",
         "baseline"),
        ("B rep1", "reports_phase3_rep1", "reports_norouting_rep1",
         "orig P2 (600, auprc)", "training noise only (warm-start FIXED)"),
        ("C repfull", "reports_phase3_repfull", "reports_norouting_repfull",
         "rep P2 (50, composite)", "+ OFF-PROTOCOL warm-start change")]
# The re-run's fold 0, when it exists: its warm-start was redrawn legitimately
# (600 epochs, auprc), so A->D is a full re-run change, not noise alone.
if os.path.isdir("reports_phase3_rep2"):
    SETS.append(("D rep2", "reports_phase3_rep2", "reports_norouting_rep2",
                 "rep2 P2 (600, auprc)",
                 "+ LEGITIMATE warm-start redraw"))
out.write("%d draws of the fold-0 contrast no-routing - Phase3 exist.\n"
          "A and B share the ORIGINAL Phase2 warm-start, so A->B is\n"
          "training noise alone -- the ONLY cell in this document that\n"
          "isolates it. Every other row changes the warm-start too, so it\n"
          "measures a full re-run, not noise. n=1 per cell: this\n"
          "attributes, it does not estimate a spread.\n\n" % len(SETS))
out.write("  %-14s %-23s %9s %9s %9s %9s\n"
          % ("set", "warm-start source", "dAUROC", "dAUPRC", "dr",
             "dMSE"))
con = {}
for tag, p3, nr, ws, _ in SETS:
    aa = metrics_from(dp, *fold_preds(p3, 0))
    bb = metrics_from(dp, *fold_preds(nr, 0))
    con[tag] = {m: bb[m] - aa[m] for m in METS}
    out.write("  %-14s %-23s %s\n"
              % (tag, ws, " ".join("%+9.4f" % con[tag][m] for m in METS)))
base = SETS[0][0]
for tag, _, _, _, what in SETS[1:]:
    out.write("\n  A->%-2s %-36s %s\n"
              % (tag[0], what,
                 " ".join("%+9.4f" % (con[tag][m] - con[base][m])
                          for m in METS)))
out.write("\n  sign of the contrast, per metric, %s:\n"
          % " / ".join(t[0][0] for t in SETS))
for m in METS:
    out.write("    %-10s %s\n"
              % (m, " / ".join("+" if con[t[0]][m] > 0 else "-"
                               for t in SETS)))


# ------------------------------------------------------- persisted truth table
# Until 2026-12-07 this script only PRINTED. That left the 1st replicate's
# numbers as a class the document declared but the audit could not check --
# 12 cells with no truth table behind them. A class that is never checked is
# where the next coincidence enters, and one already did: a `복제 집계` keyword
# was looking the 1st replicate's values up in the SECOND replicate's table.
#
# So the cells go to disk. This is NOT an aggregate in the sense of
# aggregate_gpu600.py: no bootstrap, no CI, and for rep1 only fold 0 exists.
# It is exactly what this script computes, named so the audit can find it.
_out = os.path.join(ROOT, "reports_%s_delta.json" % REP)
_rec = {
    "provenance": {
        "rep_set": REP,
        "script": "diagnostics/full_replicate_delta.py",
        "gate": {tag: _gate(tag, False) for tag in status},
        "note": ("NOT a bootstrap aggregate: point values only, recomputed "
                 "from the stored test predictions. Do not quote these as "
                 "the reported values of section 5.9."),
        "n_folds": NF,
    },
    "ensemble": {
        "%s/%s" % (tag, which): dict(ENS[(tag, which)])
        for (tag, which) in ENS
    },
    "ensemble_contrast_norouting_minus_phase3": {
        which: {m: (ENS[("norouting", which)][m]
                    - ENS[("phase3", which)][m]) for m in METS}
        for which in ("orig", "rep")
    },
    "per_fold_contrast_norouting_minus_phase3": {
        "%s/%s" % (m, which): list(pf_c[(m, which)])
        for (m, which) in pf_c
    },
    "per_fold_sign_agreement": {
        m: sum(1 for k in range(NF)
               if (pf_c[(m, "orig")][k] > 0) == (pf_c[(m, "rep")][k] > 0))
        for m in METS
    },
    "fold0_four_draw_contrast": {tag: dict(con[tag]) for tag in con},
}
_rec["ensemble_contrast_delta_rep_minus_orig"] = {
    m: (_rec["ensemble_contrast_norouting_minus_phase3"]["rep"][m]
        - _rec["ensemble_contrast_norouting_minus_phase3"]["orig"][m])
    for m in METS
}
json.dump(_rec, open(_out, "w"), indent=1, sort_keys=True)
out.write("\nwrote %s\n" % _out)

