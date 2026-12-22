"""Recompute the classification metrics at a chosen binder threshold.

Why this exists
---------------
Our ``label`` column is not the field's 500 nM binder definition. It comes from
``config/data.json``'s ``affinity_threshold: 0.8`` (data_pipeline.py:80), and
affinity 0.8 is IC50 **8.71 nM** (50000^(1-0.8)). Measured positive rates on
train: 35.93% at 500 nM, 14.88% at 50 nM, **5.07% at 0.8**. So the 5.07% and
``pos_weight`` 18.5 are right, but they belong to 8.71 nM, not 500 nM.

That breaks the DeepMHCII comparison the meeting asked for. DeepMHCII's
``evaluation.py`` sets ``CUTOFF = 1 - log(500)/log(50000)`` and ``get_auc``
computes ``roc_auc_score(targets >= CUTOFF, scores)``, so its AUC binarises
truth at 500 nM while ours binarises at 8.71 nM. Side by side those compare
metrics whose positive rates differ sevenfold, and AUPRC in particular is not
comparable at all, since its baseline moves from 0.05 to 0.36.

Regression is unaffected: both sides predict the same continuous affinity on
the same transform, and that was verified bit-identical when the DeepMHCII
inputs were written. Only classification needs redoing, and it needs no
retraining -- the checkpoints already exist, so this rescoring is a forward
pass.

What it reports
---------------
For every (model, selection rule, threshold, score column): AUROC and AUPRC on
the **5-fold ensemble** test predictions, which is the estimator the headline
table uses, plus the pre-registered pairwise differences with a paired
bootstrap CI and a two-sided p. Bootstrap indices are drawn once and reused for
every cell, so a difference CI reflects the model difference and not resampling
noise -- the same convention as aggregate_gpu600.py, whose machinery this
imports rather than reimplements.

``--score`` matters as much as ``--threshold``
---------------------------------------------
``cls_prob`` is our classification head, trained against the 8.71 nM label.
Scoring it against a 500 nM truth asks "how well does a 8.71 nM classifier rank
500 nM binders", which is a real question but not a like-for-like comparison.
``reg_yhat`` is the regression output, and ranking by it is exactly what
DeepMHCII does (sigmoid with MSE loss, used as the score for get_auc). For the
comparison table, ``--score reg_yhat --nm 500`` is the apples-to-apples cell;
everything else is context. Both are reported by default so the gap between
them is visible rather than assumed.

Usage
-----
    python -I threshold_sweep.py                      # 8.71 nM and 500 nM, both scores
    python -I threshold_sweep.py --nm 500             # 500 nM only
    python -I threshold_sweep.py --models phase2 phase3 norouting \
        --out-dir phase2=reports_phase2_rep2 phase3=reports_phase3_rep2 \
        norouting=reports_norouting_rep2 --out reports_threshold_rep2.json

Needs the checkpoints, so it only runs on the machine that holds
``reports_*_gpu600/checkpoints/``.
"""

import argparse
import json
import math
import os
import sys

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

# `python -I` implies -P, which keeps the script's own directory off sys.path,
# so the sibling imports below would fail. The repo documents running these
# tools with -I, so put the directory back explicitly rather than relying on
# how the script was invoked.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import aggregate_gpu600 as agg  # noqa: E402
from data_provider import DataProvider  # noqa: E402

CLS_METRICS = ["auroc", "auprc"]
DEFAULT_NM = [8.71, 500.0]


def nm_to_affinity(nm, log_base=50000):
    """Same transform data_pipeline.to_affinity uses, inverted."""
    return 1.0 - math.log(nm) / math.log(log_base)


def affinity_to_nm(a, log_base=50000):
    return float(log_base ** (1.0 - a))


def cls_metrics(y, score):
    """AUROC / AUPRC, or None where the threshold leaves one class empty."""
    if not (0 < y.sum() < len(y)):
        return {m: None for m in CLS_METRICS}
    return {"auroc": float(roc_auc_score(y, score)),
            "auprc": float(average_precision_score(y, score))}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nm", nargs="*", type=float, default=DEFAULT_NM,
                    help="binder thresholds in IC50 nM (default: 8.71 500)")
    ap.add_argument("--score", nargs="*", default=["cls_prob", "reg_yhat"],
                    choices=["cls_prob", "reg_yhat"])
    ap.add_argument("--rules", nargs="*", default=list(agg.RULES))
    ap.add_argument("--models", nargs="*", default=list(agg.MODELS))
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261121)
    ap.add_argument("--out", default="reports_threshold_sweep.json")
    ap.add_argument("--out-dir", nargs="*", default=[], metavar="MODEL=DIR")
    args = ap.parse_args()

    # Same guard as aggregate_gpu600: never mix a replicate with the original
    # inside one difference cell.
    for item in args.out_dir:
        mk, _, d = item.partition("=")
        if mk not in agg.MODELS or not d:
            ap.error("--out-dir wants MODEL=DIR with MODEL in %s, got %r"
                     % (list(agg.MODELS), item))
        agg.OUT_DIR_OVERRIDE[mk] = d
    if agg.OUT_DIR_OVERRIDE:
        missing = [mk for mk in args.models if mk not in agg.OUT_DIR_OVERRIDE]
        if missing:
            ap.error("--out-dir given but %s left on the config default: that "
                     "would compare a replicate against the original inside "
                     "one difference cell. Pass every model or none." % missing)
        print(f"out_dir override: {agg.OUT_DIR_OVERRIDE}")

    base_cfg = json.load(open(agg._resolve(agg.MODELS["phase2"][0])))
    n_folds, bs = base_cfg["n_folds"], base_cfg["batch_size"]
    dp = DataProvider(agg._resolve(base_cfg["test_txt"]),
                      agg._resolve(base_cfg["pseudo_csv"]))

    cuts = [(nm, nm_to_affinity(nm)) for nm in args.nm]
    print(f"test rows {len(dp)} | n_folds {n_folds} | device {agg.DEVICE}")
    print(f"bootstrap {args.n_boot} reps, paired on identical rows, seed {args.seed}")
    for nm, a in cuts:
        y = (dp.affinities >= a).astype(int)
        print(f"  threshold {nm:>8.2f} nM -> affinity {a:.4f} | "
              f"positives {int(y.sum()):>5} / {len(y)} ({y.mean()*100:5.2f}%)")
    # The stored label's own threshold lives in config/data.json, not in the
    # training configs, so read it from there rather than assuming 0.8.
    stored_thr = float(json.load(open(agg._resolve("config/data.json")))
                       ["affinity_threshold"])
    stored = dp.labels.astype(int)
    print(f"  stored `label`   {affinity_to_nm(stored_thr):>8.2f} nM -> "
          f"affinity {stored_thr:.4f} | "
          f"positives {int(stored.sum()):>5} / {len(stored)} "
          f"({stored.mean()*100:5.2f}%) <- what the models were trained on")

    # ------------------------------------------------------------ predictions
    ens, miss_all = {}, []
    for mk in args.models:
        for rule in args.rules:
            per_fold, missing, _epochs = agg.collect(mk, rule, dp, n_folds, bs)
            miss_all += missing
            if not per_fold:
                print(f"  SKIP {mk}/{rule}: no checkpoints found")
                continue
            ens[(mk, rule)] = agg.frame(dp, *agg.ensemble(per_fold))
            print(f"  {mk:10s} {rule:9s} folds {sorted(per_fold)} -> ensembled")
    if miss_all:
        print(f"  ({len(miss_all)} checkpoint files absent)")
    if not ens:
        raise SystemExit("no checkpoints at all -- run this on the GPU machine")

    # ------------------------------------------------------------- absolutes
    absolute = {}
    for (mk, rule), df in ens.items():
        for nm, a in cuts:
            y = (df["affinity"].to_numpy() >= a).astype(int)
            for sc in args.score:
                absolute[f"{mk}|{rule}|{nm}|{sc}"] = {
                    "model": mk, "rule": rule, "nm": nm, "affinity_cut": a,
                    "score": sc, "n_pos": int(y.sum()),
                    **cls_metrics(y, df[sc].to_numpy()),
                }

    # ------------------------------------------------------------- bootstrap
    rng = np.random.default_rng(args.seed)
    n = len(dp)
    idx = [rng.integers(0, n, n) for _ in range(args.n_boot)]

    pairs = [(a, b) for a, b in agg.PAIRS]
    diffs = {}
    for a_key, b_key in pairs:
        for rule in args.rules:
            if (a_key, rule) not in ens or (b_key, rule) not in ens:
                continue
            da, db = ens[(a_key, rule)], ens[(b_key, rule)]
            assert np.allclose(da["affinity"], db["affinity"]), \
                "the two frames are not row-aligned; a paired bootstrap would be wrong"
            for nm, a in cuts:
                ya = (da["affinity"].to_numpy() >= a).astype(int)
                for sc in args.score:
                    sa, sb = da[sc].to_numpy(), db[sc].to_numpy()
                    acc = {m: [] for m in CLS_METRICS}
                    for rows in idx:
                        yb = ya[rows]
                        if not (0 < yb.sum() < len(yb)):
                            continue
                        ma = cls_metrics(yb, sa[rows])
                        mb = cls_metrics(yb, sb[rows])
                        for m in CLS_METRICS:
                            if ma[m] is not None and mb[m] is not None:
                                acc[m].append(ma[m] - mb[m])
                    point = {m: (cls_metrics(ya, sa)[m] - cls_metrics(ya, sb)[m]
                                 if cls_metrics(ya, sa)[m] is not None
                                 and cls_metrics(ya, sb)[m] is not None else None)
                             for m in CLS_METRICS}
                    cell = {}
                    for m in CLS_METRICS:
                        lo, hi, k = agg.ci(acc[m])
                        cell[m] = {"diff": point[m], "ci_lo": lo, "ci_hi": hi,
                                   "n_boot_used": k,
                                   "p": agg.two_sided_p(acc[m], args.n_boot)}
                    diffs[f"{a_key}-{b_key}|{rule}|{nm}|{sc}"] = {
                        "a": a_key, "b": b_key, "rule": rule, "nm": nm,
                        "affinity_cut": a, "score": sc, **cell}

    # ---------------------------------------------------------------- output
    for sc in args.score:
        for nm, a in cuts:
            print(f"\n=== score={sc} | threshold={nm} nM (affinity {a:.4f}) ===")
            print(f"{'model':<11}{'rule':<11}{'AUROC':>9}{'AUPRC':>9}")
            for mk in args.models:
                for rule in args.rules:
                    r = absolute.get(f"{mk}|{rule}|{nm}|{sc}")
                    if r:
                        print(f"{mk:<11}{rule:<11}"
                              f"{agg.fmt(r['auroc']):>9}{agg.fmt(r['auprc']):>9}")
            print(f"{'-- differences (a - b), paired bootstrap --':<40}")
            for key, d in diffs.items():
                if d["nm"] == nm and d["score"] == sc:
                    for m in CLS_METRICS:
                        c = d[m]
                        print(f"  {d['a']}-{d['b']:<10} {d['rule']:<10} {m:<6} "
                              f"{agg.fmt(c['diff'], 4):>8} "
                              f"[{agg.fmt(c['ci_lo'])}, {agg.fmt(c['ci_hi'])}] "
                              f"p={agg.fmt(c['p'], 3)}")

    payload = {
        "provenance": {
            "n_test": int(n), "n_folds": n_folds, "device": str(agg.DEVICE),
            "n_boot": args.n_boot, "seed": args.seed,
            "out_dir_override": dict(agg.OUT_DIR_OVERRIDE),
            "estimator": "5-fold ensemble (fold predictions averaged, "
                         "then metric) -- same as aggregate_gpu600",
            "stored_label_affinity_threshold": stored_thr,
            "stored_label_threshold_nm": affinity_to_nm(stored_thr),
            "thresholds": [{"nm": nm, "affinity": a,
                            "n_pos": int((dp.affinities >= a).sum())}
                           for nm, a in cuts],
            "stored_label_n_pos": int(stored.sum()),
        },
        "absolute": absolute,
        "differences": diffs,
    }
    with open(agg._resolve(args.out), "w") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
