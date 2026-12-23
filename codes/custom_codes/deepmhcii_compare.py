"""Put our test predictions and DeepMHCII's side by side, under one definition.

The two sides do not report the same number by default, and neither default is
wrong -- they answer different questions:

  * DeepMHCII's output_res reports a MACRO average over alleles, counting only
    alleles with >30 rows and >=3 positives, with positive meaning
    affinity >= 1 - log(500)/log(50000) = 0.4256 (500 nM).
  * Our reports pool every row and call positive at 8.71 nM.

Reporting one against the other would be a comparison of conventions. So this
script recomputes BOTH sides under BOTH definitions on the same 6,407 test rows,
and prints them together. Where the verdict flips between definitions, that is a
finding about the metric, not about either model, and it belongs in the write-up.

Alignment is checked, not assumed: their scores come back as a bare .npy in file
order, and file order is only meaningful because deepmhcii_make_input.py wrote
test_binary.cartcell.txt straight from test_data.txt without sorting. This
compares the truth columns row by row and refuses to report if they differ.

    python -I deepmhcii_compare.py --clone <clone> --ours reports_phase3_gpu600
"""

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))

# Theirs, from deepmhcii/evaluation.py.
CUTOFF_500NM = 1.0 - math.log(500, 50000)
# Ours, from the project's own positive-class definition.
CUTOFF_OURS = 1.0 - math.log(8.71, 50000)

# output_res's group filter, verbatim.
MIN_ROWS, MIN_POS = 30, 3


def macro(alleles, y, s, cutoff):
    """DeepMHCII's get_group_metrics: per allele, then averaged, with its filter."""
    alleles, y, s = np.asarray(alleles), np.asarray(y), np.asarray(s)
    auc, pcc, srcc, kept = [], [], [], []
    for a in sorted(set(alleles)):
        m = alleles == a
        t, p = y[m], s[m]
        if len(t) > MIN_ROWS and (t >= cutoff).sum() >= MIN_POS:
            kept.append(a)
            auc.append(roc_auc_score(t >= cutoff, p))
            pcc.append(np.corrcoef(t, p)[0, 1])
            srcc.append(spearmanr(t, p)[0])
    return {"alleles": len(kept), "AUC": np.mean(auc),
            "PCC": np.mean(pcc), "SRCC": np.mean(srcc)}


def pooled(y, s, cutoff):
    """Every row in one bucket -- the shape our own reports use."""
    y, s = np.asarray(y), np.asarray(s)
    lab = y >= cutoff
    return {"n": len(y), "pos": int(lab.sum()),
            "AUC": roc_auc_score(lab, s),
            "AUPRC": average_precision_score(lab, s),
            "PCC": np.corrcoef(y, s)[0, 1],
            "SRCC": spearmanr(y, s)[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clone", required=True, help="the DeepMHCII clone")
    ap.add_argument("--ours", nargs="+", required=True,
                    help="our report dirs, each holding test_predictions.tsv")
    ap.add_argument("--their-npy", default="results/DeepMHCII-cartcell.npy",
                    help="their score file, relative to --clone. --mode eval "
                         "rewrites this path, so point at a saved copy to "
                         "compare a different ensemble size")
    ap.add_argument("--their-label", default="DeepMHCII (20-model)",
                    help="row label; say what ensemble it is, since the file "
                         "name does not")
    ap.add_argument("--ours-score", default="reg_yhat", choices=("reg_yhat", "cls_prob"),
                    help="reg_yhat is the like-for-like column: theirs is a "
                         "regression output on the same affinity scale")
    args = ap.parse_args()

    theirs = np.load(os.path.join(args.clone, args.their_npy))
    their_rows = pd.read_csv(os.path.join(args.clone, "data", "test_binary.cartcell.txt"),
                             sep=r"\s+", header=None,
                             names=["peptide", "affinity", "allele"])
    if len(theirs) != len(their_rows):
        raise SystemExit(f"{len(theirs)} scores for {len(their_rows)} rows")

    ref = None
    results = {}
    for d in args.ours:
        path = os.path.join(HERE, d, "test_predictions.tsv")
        ours = pd.read_csv(path, sep="\t")
        if len(ours) != len(their_rows):
            raise SystemExit(f"{d}: {len(ours)} rows vs their {len(their_rows)}")
        # The row-order claim, tested rather than trusted.
        if not np.allclose(ours["affinity"].to_numpy(),
                           their_rows["affinity"].to_numpy(), atol=1e-5):
            raise SystemExit(
                f"{d}: truth columns differ -- the two files are not in the same "
                "row order, so every number below would be meaningless.")
        if not (ours["HLA"].to_numpy() == their_rows["allele"].to_numpy()).all():
            raise SystemExit(f"{d}: allele columns differ row by row")
        ref = (their_rows["allele"].to_numpy(), their_rows["affinity"].to_numpy())
        results[d] = ours[args.ours_score].to_numpy()

    alleles, y = ref
    results[args.their_label] = theirs

    print(f"test set: {len(y)} rows, {len(set(alleles))} alleles")
    print(f"our score column: {args.ours_score}\n")

    for title, cutoff in (("500 nM (their cutoff)", CUTOFF_500NM),
                          ("8.71 nM (our cutoff)", CUTOFF_OURS)):
        lab = y >= cutoff
        print(f"=== positive = affinity >= {cutoff:.4f} -- {title} "
              f"({lab.sum()} of {len(y)} rows) ===")
        print(f"{'':34s} {'macro AUC':>10s} {'macro PCC':>10s} {'macro SRCC':>11s}"
              f" {'alle':>5s} | {'pool AUC':>9s} {'pool AUPRC':>11s} {'pool PCC':>9s}")
        for name, s in results.items():
            m, p = macro(alleles, y, s, cutoff), pooled(y, s, cutoff)
            print(f"{name:34s} {m['AUC']:10.4f} {m['PCC']:10.4f} {m['SRCC']:11.4f}"
                  f" {m['alleles']:5d} | {p['AUC']:9.4f} {p['AUPRC']:11.4f}"
                  f" {p['PCC']:9.4f}")
        print()

    print("PCC and SRCC do not depend on the cutoff; they repeat above only so "
          "each block reads on its own.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
