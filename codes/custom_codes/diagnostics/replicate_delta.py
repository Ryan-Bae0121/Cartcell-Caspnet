"""Replicate vs original, fold 0: the measurement 5.14's pre-registered rule judges.

Four questions, in the order the rule needs them answered:

  (1) test metrics at each run's own AUPRC-selected checkpoint, and |delta|.
      This is the ONLY quantity the decision rule uses. Everything else below
      is context that must not be substituted for it.
  (2) where the val curves separate.
  (3) whether the epoch-wise cross-run spread is actually run variance. It is
      NOT, for AUROC and AUPRC: it is the same size as adjacent-epoch jitter
      inside a single run, so quoting "max |d| 0.18 val AUROC" as run-to-run
      variation would be wrong. This check exists because that is exactly the
      overclaim this script was about to make.
  (4) whether the selection argmax sits on a plateau or a spike. It is a spike,
      which is why the selected epoch moves hundreds of epochs between runs
      while the selected SCORE barely moves -- and why 5.13's budget ratio is
      itself a single draw.

Reads only files already on disk. No GPU, no training.

  python diagnostics/replicate_delta.py
"""

import io
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from data_provider import DataProvider   # noqa: E402
from evaluate import pooled_metrics      # noqa: E402

out = io.open(1, "w", encoding="utf-8", closefd=False)

# (label, run dir, trace prefix). Each pair is (original, replicate).
ARMS = [
    ("phase3",
     ("reports_phase3_gpu600", "phase3"),
     ("reports_phase3_rep1", "phase3")),
    ("norouting",
     ("reports_phase3_norouting_gpu600", "phase3"),
     ("reports_norouting_rep1", "phase3")),
]
METS = ["auroc", "auprc", "pearson_r", "mse"]


def trace(d, pre, fold=0):
    rows = []
    path = os.path.join(d, "trace", "%s_fold%d.jsonl" % (pre, fold))
    for line in io.open(path, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            rows.append((r["epoch"], r["metrics"]))
    rows.sort()
    return [m for _, m in rows]


def test_metrics(dp, d, fold=0):
    """Recomputed from the saved predictions, not read off a log line. The
    training script writes test_fold{k}.tsv for the PRIMARY checkpoint."""
    t = pd.read_csv(os.path.join(d, "test_fold%d.tsv" % fold), sep="\t")
    df = pd.DataFrame({"HLA": dp.alleles, "label": dp.labels,
                       "affinity": dp.affinities,
                       "cls_prob": t["cls_prob"].values,
                       "reg_yhat": t["reg_yhat"].values})
    m = pooled_metrics(df)
    rep = json.load(open(os.path.join(d, "fold_report_%d.json" % fold)))
    return m, rep["best_epoch"]


cfg = json.load(open("config/phase2_gpu600.json"))
dp = DataProvider(cfg["test_txt"], cfg["pseudo_csv"])

out.write("= (1) TEST at each run's own AUPRC-selected checkpoint "
          "(the rule's quantity) =\n\n")
out.write("%-12s %-5s %8s %8s %8s %8s %7s\n"
          % ("arm", "run", "AUROC", "AUPRC", "r", "MSE", "epoch"))
deltas = {}
for tag, orig, rep in ARMS:
    vals = {}
    for nm, (d, _) in (("orig", orig), ("rep1", rep)):
        m, ep = test_metrics(dp, d)
        vals[nm] = m
        out.write("%-12s %-5s %8.4f %8.4f %8.4f %8.4f %7d\n"
                  % (tag, nm, m["auroc"], m["auprc"], m["pearson_r"],
                     m["mse"], ep))
    deltas[tag] = {k: vals["rep1"][k] - vals["orig"][k] for k in METS}

out.write("\n|delta| = |replicate - original|:\n")
for tag in deltas:
    out.write("  %-12s %s\n" % (tag, "  ".join(
        "%s %.4f" % (k, abs(deltas[tag][k])) for k in METS)))
out.write("\n  Rule (5.14, pre-registered): any arm |delta r| >= 0.015 -> "
          "withdraw the routing claim;\n"
          "  both < 0.005 -> no claim, expand; in between -> no verdict, "
          "expand.\n")

out.write("\n\n= (2) where the val curves separate =\n\n")
for tag, orig, rep in ARMS:
    A, B = trace(*orig), trace(*rep)
    n = min(len(A), len(B))
    out.write("%s (%d vs %d epochs)\n" % (tag, len(A), len(B)))
    for k in ("auroc", "auprc", "pearson_r"):
        first = next((i for i in range(n) if A[i][k] != B[i][k]), None)
        out.write("  val %-10s epoch 0: %.6f vs %.6f | first differing "
                  "epoch: %s\n" % (k, A[0][k], B[0][k], first))

out.write("\n\n= (3) is the epoch-wise cross-run spread run variance? "
          "(last 100 epochs) =\n\n")
out.write("A ratio near 1 means NO: the cross-run difference is the same size\n"
          "as the jitter between adjacent epochs inside one run.\n\n")
for tag, orig, rep in ARMS:
    A, B = trace(*orig), trace(*rep)
    n = min(len(A), len(B))
    lo = n - 100
    out.write("%s\n" % tag)
    for k in ("auroc", "auprc", "pearson_r"):
        cross = [abs(A[i][k] - B[i][k]) for i in range(lo, n)]
        within = [abs(A[i][k] - A[i + 1][k]) for i in range(lo, n - 1)]
        c, w = sum(cross) / len(cross), sum(within) / len(within)
        out.write("  val %-10s cross-run %.4f | within-run adjacent %.4f "
                  "-> ratio %.2f%s\n"
                  % (k, c, w, c / w,
                     "   <-- not run variance" if c / w < 1.25 else ""))

out.write("\n\n= (4) is the AUPRC selection argmax a plateau or a spike? =\n\n")
out.write("%-22s %6s %9s %9s %12s %10s\n"
          % ("run", "argmax", "value", "2nd best", "other run's", "within .005"))
for tag, orig, rep in ARMS:
    A, B = trace(*orig), trace(*rep)
    eo = max(range(len(A)), key=lambda i: A[i]["auprc"])
    er = max(range(len(B)), key=lambda i: B[i]["auprc"])
    for nm, S, own, other in (("orig", A, eo, er), ("rep1", B, er, eo)):
        v = [m["auprc"] for m in S]
        srt = sorted(v, reverse=True)
        out.write("%-22s %6d %9.4f %9.4f %12.4f %10d\n"
                  % ("%s %s" % (tag, nm), own, v[own], srt[1], v[other],
                     sum(1 for x in v if x >= max(v) - 0.005)))
