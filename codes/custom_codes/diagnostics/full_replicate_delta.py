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
  (5) fold 0 only, where a THIRD draw exists (reports_*_rep1) that shares
      the ORIGINAL warm-start. A -> B is then a pure training-noise redraw
      of the contrast, and A -> C adds the warm-start change on top, which
      separates the two causes (n=1 per cell).

Sign convention, document-wide: no-routing - Phase3. No other direction.
Estimators are labelled per block and never mixed in one table.

Reads only files already on disk. No GPU, no training.

  python diagnostics/full_replicate_delta.py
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

# (model, original dir, replicate dir, config the run SHOULD have used)
ARMS = [
    ("phase2",    "reports_phase2_gpu600",           "reports_phase2_repfull",
     "config/phase2_gpu600.json"),
    ("phase3",    "reports_phase3_gpu600",           "reports_phase3_repfull",
     "config/phase3_gpu600.json"),
    ("norouting", "reports_phase3_norouting_gpu600", "reports_norouting_repfull",
     "config/norouting_gpu600.json"),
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
out.write("\nwarm-start source recorded in the replicate logs: "
          "reports_phase2_repfull/checkpoints/phase2_fold{k}.pt\n"
          "  -> the PRIMARY checkpoint of the off-protocol Phase2 arm.\n")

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
    gate = ("VOID -- off protocol, not a replicate" if not status[tag]
            else "CONFOUNDED -- off-protocol warm-start source")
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
                 "VOID" if not status[tag] else "CONFOUNDED"))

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
out.write("Three draws of the fold-0 contrast no-routing - Phase3 exist. A\n"
          "and B share the ORIGINAL Phase2 warm-start, so A->B is training\n"
          "noise alone. C used the off-protocol replicate Phase2, so A->C\n"
          "adds the warm-start change on top. n=1 per cell: this attributes,\n"
          "it does not estimate a spread.\n\n")
SETS = [("A orig gpu600", "reports_phase3_gpu600",
         "reports_phase3_norouting_gpu600", "orig P2 (600, auprc)"),
        ("B rep1", "reports_phase3_rep1", "reports_norouting_rep1",
         "orig P2 (600, auprc)"),
        ("C repfull", "reports_phase3_repfull", "reports_norouting_repfull",
         "rep P2 (50, composite)")]
out.write("  %-14s %-23s %9s %9s %9s %9s\n"
          % ("set", "warm-start source", "dAUROC", "dAUPRC", "dr",
             "dMSE"))
con = {}
for tag, p3, nr, ws in SETS:
    aa = metrics_from(dp, *fold_preds(p3, 0))
    bb = metrics_from(dp, *fold_preds(nr, 0))
    con[tag] = {m: bb[m] - aa[m] for m in METS}
    out.write("  %-14s %-23s %s\n"
              % (tag, ws, " ".join("%+9.4f" % con[tag][m] for m in METS)))
for lo, hi, what in (("A orig gpu600", "B rep1",
                      "A->B  training noise only"),
                     ("A orig gpu600", "C repfull",
                      "A->C  + warm-start change")):
    out.write("\n  %-26s %s\n"
              % (what, " ".join("%+9.4f" % (con[hi][m] - con[lo][m])
                                for m in METS)))
out.write("\n  sign of the contrast, per metric, A / B / C:\n")
for m in METS:
    out.write("    %-10s %s\n"
              % (m, " / ".join("+" if con[t[0]][m] > 0 else "-"
                               for t in SETS)))

