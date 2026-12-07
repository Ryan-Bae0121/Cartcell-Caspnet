"""Apply the FROZEN reporting rule of section 5.14 to a replicate run set.

The rule was written at 2026-12-06 20:30, twenty minutes after the run that
it judges started, and before any of its numbers existed. This script is the
rule, executed -- the bands are constants here so that applying them cannot
become a judgement call made after seeing the deltas.

  delta = replicate ensemble cell - original ensemble cell, same (a, b, rule,
  metric). Estimator on both sides: 5-fold prediction ensemble. Never mixed
  with per-fold numbers, which this script prints only as a recorded aside.

    |delta| >= effect size        -> the claim CANNOT be stated as a result
    |delta| <= effect size / 2    -> keep it at the reported precision
    in between                    -> keep it, with a noise tag

A sign flip implies |delta| >= effect size, so it needs no separate clause;
the script asserts that implication rather than trusting it.

Guards, from the same frozen text:
  1. every row of the claim table is printed, always. No subsetting.
  2. per-fold sign agreement is recorded, never a trigger.
  3. "keep" means THIS replicate did not shake the claim. n=1; it is not
     evidence of robustness.

Block (0) is a gate, not a report: if any replicate arm did not run the
original protocol, the script refuses to judge and exits non-zero. The first
full replicate failed exactly there, and a verdict computed from it would
have been a verdict about a different experiment.

  REP_SET=rep2 python diagnostics/reporting_rule_verdict.py

Needs no GPU for the auprc rows (it reads the per-fold test TSVs). The
composite row needs a per-rule aggregate of the replicate set:

  python aggregate_gpu600.py --out-dir phase2=reports_phase2_rep2 \
      phase3=reports_phase3_rep2 norouting=reports_norouting_rep2 \
      --out reports_rep2_aggregate.json --md reports_rep2_aggregate.md

Until that file exists the row is reported as WITHHELD, with the reason.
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
REP = os.environ.get("REP_SET", "rep2")
ORIG_AGG = "reports_gpu600_aggregate.json"
REP_AGG = "reports_%s_aggregate.json" % REP
NF = 5

# model key -> (original dir, replicate dir, trace file prefix)
ARMS = {
    "phase2":    ("reports_phase2_gpu600",           "reports_phase2_%s" % REP,
                  "phase2"),
    "phase3":    ("reports_phase3_gpu600",           "reports_phase3_%s" % REP,
                  "phase3"),
    "norouting": ("reports_phase3_norouting_gpu600", "reports_norouting_%s"
                  % REP, "phase3"),
}

# The claim table of 5.14, verbatim in content and order. (label, a, b, rule,
# metric); the selection-rule reversal is the one row whose effect size is a
# span between two rules, so it carries a second rule.
CLAIMS = [
    ("분류 열세 (AUROC)",        "phase3",    "phase2", "auprc", "auroc",
     None),
    ("분류 열세 (AUPRC)",        "phase3",    "phase2", "auprc", "auprc",
     None),
    ("회귀 우위 (r)",            "phase3",    "phase2", "auprc", "pearson_r",
     None),
    ("routing 회귀 기여 (r)",    "norouting", "phase3", "auprc", "pearson_r",
     None),
    ("routing 분류 기여 (AUROC)", "norouting", "phase3", "auprc", "auroc",
     None),
    ("선택 규칙 역전 (r)",       "phase3",    "phase2", "auprc", "pearson_r",
     "composite"),
]


def reports(d):
    """Only the fold reports that exist. A run still in progress has fewer,
    and the gate must say so instead of raising."""
    o = []
    for k in range(NF):
        p = os.path.join(d, "fold_report_%d.json" % k)
        if os.path.exists(p):
            o.append(json.load(open(p)))
    return o


def trace_epochs(d, prefix):
    p = os.path.join(d, "trace", "%s_fold0.jsonl" % prefix)
    if not os.path.exists(p):
        return -1
    return sum(1 for l in io.open(p, encoding="utf-8") if l.strip())


# ---------------------------------------------------------------- (0) gate
out.write("= (0) GATE -- did every replicate arm run the original protocol? "
          "=\n\n")
out.write("replicate run set: %s\n\n" % REP)
out.write("%-10s %-26s %-24s %s\n"
          % ("model", "epochs orig / rep", "selected_on orig / rep",
             "verdict"))
ok_all = True
incomplete = False
for mk, (od, rd, prefix) in ARMS.items():
    ne = [trace_epochs(d, prefix) for d in (od, rd)]
    so = [sorted({r["selected_on"] for r in reports(d)}) for d in (od, rd)]
    nr = [len(reports(d)) for d in (od, rd)]
    done = nr[0] == nr[1] == NF
    incomplete = incomplete or not done
    ok = ne[0] == ne[1] and so[0] == so[1] and done
    ok_all = ok_all and ok
    out.write("%-10s %-26s %-24s %s\n"
              % (mk, "%d / %d" % tuple(ne),
                 "%s / %s" % (",".join(so[0]), ",".join(so[1])),
                 "faithful" if ok else
                 "*** INCOMPLETE: %d/%d folds ***" % (nr[1], NF) if not done
                 else "*** OFF PROTOCOL ***"))
out.write("\nsource: each arm's trace/%s_fold0.jsonl line count and the\n"
          "selected_on field of its five fold_report_*.json.\n"
          % "{phase2,phase3}")
if incomplete:
    out.write("\nNOT JUDGING YET: the run has not finished writing all five\n"
              "folds of every arm. Guard 1 of the frozen rule reports every\n"
              "claim from the same complete run set, so a partial verdict is\n"
              "not a cheaper version of the verdict -- it is subsetting.\n")
    sys.exit(3)
if not ok_all:
    out.write("\nREFUSING TO JUDGE. The frozen rule compares a replicate of\n"
              "the original protocol against the original. An arm that ran a\n"
              "different budget or a different selection rule is not that,\n"
              "and a verdict from it would be a verdict about another\n"
              "experiment. Fix the driver and re-run.\n")
    sys.exit(2)
out.write("\nall three arms faithful -- the rule applies.\n")

# -------------------------------------------------------- replicate cells
cfg = json.load(open("config/phase2_gpu600.json"))
dp = DataProvider(cfg["test_txt"], cfg["pseudo_csv"])


def ens_metrics(d):
    probs, yhats = [], []
    for k in range(NF):
        t = pd.read_csv(os.path.join(d, "test_fold%d.tsv" % k), sep="\t")
        probs.append(t["cls_prob"].values)
        yhats.append(t["reg_yhat"].values)
    return pooled_metrics(pd.DataFrame(
        {"HLA": dp.alleles, "label": dp.labels, "affinity": dp.affinities,
         "cls_prob": np.mean(probs, axis=0),
         "reg_yhat": np.mean(yhats, axis=0)}))


def per_fold_metrics(d):
    o = {}
    for k in range(NF):
        t = pd.read_csv(os.path.join(d, "test_fold%d.tsv" % k), sep="\t")
        o[k] = pooled_metrics(pd.DataFrame(
            {"HLA": dp.alleles, "label": dp.labels,
             "affinity": dp.affinities,
             "cls_prob": t["cls_prob"].values,
             "reg_yhat": t["reg_yhat"].values}))
    return o


ENS = {mk: ens_metrics(rd) for mk, (_, rd, _) in ARMS.items()}
PF = {mk: per_fold_metrics(rd) for mk, (_, rd, _) in ARMS.items()}

_oj = json.load(open(ORIG_AGG))
orig_diff = {(d["a"], d["b"], d["rule"]): d for d in _oj["differences"]}
orig_abs = {(r["model"], r["rule"]): r for r in _oj["absolute"]}
rep_abs = {}
rep_diff = None
if os.path.exists(REP_AGG):
    jr = json.load(open(REP_AGG))
    rep_diff = {(d["a"], d["b"], d["rule"]): d for d in jr["differences"]}
    rep_abs = {(r["model"], r["rule"]): r for r in jr["absolute"]}
    out.write("\nper-rule replicate aggregate found: %s\n"
              "  provenance.run = %s\n" % (REP_AGG, jr["provenance"]["run"]))
else:
    out.write("\nno %s on disk: the composite row is WITHHELD (see the\n"
              "command in this script's docstring).\n" % REP_AGG)


def rep_cell(a, b, rule, metric):
    """(value, source). The per-rule aggregate is preferred whenever it
    exists, for EVERY rule: a row that spans two rules would otherwise
    subtract a TSV-reconstructed cell from an aggregate cell, which is the
    same quantity by two code paths and not something to put inside one
    difference. The TSV route stays as the fallback for the auprc rows so a
    verdict is available before the GPU aggregate has been run."""
    if rep_diff is not None:
        return rep_diff[(a, b, rule)][metric], "%s differences" % REP_AGG
    if rule == "auprc":
        return (ENS[a][metric] - ENS[b][metric],
                "reports_{%s,%s}_%s/test_fold*.tsv ensemble" % (a, b, REP))
    return None, None


def jitter_band(mk, metric, n=12, scale=1e-7):
    """How far a metric moves when the predictions are perturbed by an amount
    smaller than the TSV's own decimal precision. For a saturating model this
    is NOT negligible: ties at the top of the ranking reorder, and AUPRC is
    read off the first few ranked rows. Measured, so the cross-check below
    compares against this model's actual sensitivity instead of a constant
    that happens to fit the well-behaved metrics."""
    d = ARMS[mk][1]
    probs, yhats = [], []
    for k in range(NF):
        t = pd.read_csv(os.path.join(d, "test_fold%d.tsv" % k), sep="	")
        probs.append(t["cls_prob"].values)
        yhats.append(t["reg_yhat"].values)
    pm, ym = np.mean(probs, axis=0), np.mean(yhats, axis=0)
    rng = np.random.default_rng(0)
    v = []
    for _ in range(n):
        v.append(pooled_metrics(pd.DataFrame(
            {"HLA": dp.alleles, "label": dp.labels,
             "affinity": dp.affinities,
             "cls_prob": pm + rng.normal(0, scale, pm.shape),
             "reg_yhat": ym}))[metric])
    return max(v) - min(v)


if rep_diff is not None:
    out.write("\ncross-check, aggregate cell vs the same cell rebuilt from "
              "the test TSVs.\n"
              "Two code paths for one quantity. The aggregate keeps the "
              "model's float32\n"
              "outputs and is the authoritative source for every number in "
              "5.10 and in\n"
              "the verdict below; the TSV is a 7-digit decimal round-trip "
              "and is only a\n"
              "path check.\n\n"
              "The tolerance column is the metric's measured movement under a "
              "1e-7\n"
              "perturbation, i.e. how much it depends on the ORDER OF TIES. "
              "It is used\n"
              "here only to size the round-trip, and it is NOT an error bar "
              "on the\n"
              "reported metric: the aggregate's metrics handle ties exactly, "
              "and the\n"
              "uncertainty estimate for the reported values is the paired "
              "bootstrap CI\n"
              "in 5.10, not this. A large band means the model's "
              "probabilities SATURATE,\n"
              "which is a fact about that model and is reported as one.\n")
    for a, b in (("phase3", "phase2"), ("norouting", "phase3")):
        d = rep_diff[(a, b, "auprc")]
        for m in ("auroc", "auprc", "pearson_r", "mse"):
            g = abs(d[m] - (ENS[a][m] - ENS[b][m]))
            tol = max(jitter_band(a, m), jitter_band(b, m), 1e-5)
            out.write("  %-20s %-10s |diff| %.2e   tie/float band %.2e%s\n"
                      % ("%s - %s" % (a, b), m, g, tol,
                         "   *** EXCEEDS THE BAND ***" if g > tol else ""))


# ----------------------------------------------------------- (1) verdicts
out.write("\n\n= (1) VERDICT per claim [estimator: 5-fold prediction "
          "ensemble, both sides] =\n\n")
out.write("%-26s %9s %9s %9s %9s  %s\n"
          % ("claim", "orig", "rep", "delta", "effect", "verdict"))
rows = []
for label, a, b, rule, metric, rule2 in CLAIMS:
    o1 = orig_diff[(a, b, rule)][metric]
    r1, src1 = rep_cell(a, b, rule, metric)
    if rule2 is None:
        orig_v, effect = o1, abs(o1)
        rep_v, src = r1, src1
    else:
        o2 = orig_diff[(a, b, rule2)][metric]
        r2, src2 = rep_cell(a, b, rule2, metric)
        orig_v, effect = o1 - o2, abs(o1 - o2)
        rep_v = None if (r1 is None or r2 is None) else r1 - r2
        src = "%s minus %s" % (src1, src2 or "WITHHELD")
    if rep_v is None:
        out.write("%-26s %+9.4f %9s %9s %9.4f  WITHHELD -- per-rule "
                  "aggregate of %s not run\n"
                  % (label, orig_v, "n/a", "n/a", effect, REP))
        rows.append((label, orig_v, None, None, effect, "WITHHELD", src))
        continue
    d = rep_v - orig_v
    if abs(d) >= effect:
        v = "CANNOT STATE AS RESULT"
    elif abs(d) <= effect / 2.0:
        v = "KEEP at reported precision"
    else:
        v = "KEEP with a noise tag"
    flip = (orig_v > 0) != (rep_v > 0)
    if flip:
        assert abs(d) >= effect, (
            "a sign flip that is not band 1 would break the frozen rule's "
            "stated implication: %s delta %.4f effect %.4f" % (label, d, effect))
        v += "  [SIGN FLIPPED]"
    out.write("%-26s %+9.4f %+9.4f %+9.4f %9.4f  %s\n"
              % (label, orig_v, rep_v, d, effect, v))
    rows.append((label, orig_v, rep_v, d, effect, v, src))

# ------------------------------- (1b) POST-HOC extension of the row set
#
# The frozen claim table named ONE cell for each routing claim, the auprc
# (primary) one. Section 7's routing sentence cites all THREE selection rules,
# and the two it leaves out are the two that were significant. So the frozen
# table under-covers the claim it was meant to judge -- a defect in the
# pre-registration, found after seeing results, and recorded as one rather
# than quietly repaired.
#
# Extending a row set after seeing results is exactly the freedom a
# pre-registration removes, so this block is marked POST-HOC and is not
# allowed to carry the weight of the frozen rows. Two things keep it honest:
# the bands are the frozen ones, unchanged, and EVERY cell of the extension is
# reported -- both metrics by all three rules -- so there is no room to pick.
posthoc = []
if rep_diff is not None:
    out.write("\n\n= (1b) POST-HOC -- the same frozen bands over the two "
              "selection rules the\nfrozen table left out. NOT part of the "
              "pre-registration. Every cell shown.\n\n")
    out.write("%-10s %-10s %9s %9s %9s %9s %6s  %-22s %s\n"
              % ("rule", "metric", "orig", "rep", "delta", "effect",
                 "ratio", "verdict", "p orig -> p rep"))
    for rule in ("auprc", "composite", "rmax"):
        for m in ("pearson_r", "auroc"):
            k = ("norouting", "phase3", rule)
            ov, rv = orig_diff[k][m], rep_diff[k][m]
            d, e = rv - ov, abs(ov)
            v = ("CANNOT STATE AS RESULT" if abs(d) >= e else
                 "KEEP at reported prec." if abs(d) <= e / 2.0 else
                 "KEEP with a noise tag")
            fl = (ov > 0) != (rv > 0)
            out.write("%-10s %-10s %+9.4f %+9.4f %+9.4f %9.4f %6.2f  %-22s "
                      "%.3f -> %.3f%s\n"
                      % (rule, m, ov, rv, d, e, abs(d) / e, v,
                         orig_diff[k][m + "_p"], rep_diff[k][m + "_p"],
                         "   [SIGN FLIPPED]" if fl else ""))
            posthoc.append({"pair": "norouting - phase3", "rule": rule,
                            "metric": m, "orig": ov, "replicate": rv,
                            "delta": d, "effect": e, "ratio": abs(d) / e,
                            "verdict": v, "sign_flipped": fl,
                            "p_orig": orig_diff[k][m + "_p"],
                            "p_replicate": rep_diff[k][m + "_p"],
                            "replicate_ci": rep_diff[k][m + "_ci"]})
    out.write("\nRead it this way: the REGRESSION contribution keeps its "
              "sign under both\nrules the frozen table omitted, and r-max "
              "keeps it comfortably (ratio 0.27,\np .001 -> .001). The "
              "CLASSIFICATION contribution flips sign under two of\nthree "
              "rules, and the third loses significance (.001 -> .542). The "
              "two\nrouting claims therefore do NOT share a verdict, which "
              "is what judging only\nthe primary cell had hidden.\n")

# The verdict rows, written out so the direction audit can look up every
# delta quoted in the document instead of exempting it. A delta is a
# difference of two difference cells, so it lives in neither aggregate file
# and only this script knows how it was formed.
json.dump(
    {"provenance": {
        "run_set": REP,
        "orig_aggregate": ORIG_AGG,
        "replicate_aggregate": REP_AGG if os.path.exists(REP_AGG) else None,
        "rule_frozen": "2026-12-06 20:30, section 5.14 [FROZEN]",
        "estimator": "5-fold prediction ensemble on both sides",
        "bands": {"cannot_state": "|delta| >= effect",
                  "keep": "|delta| <= effect / 2",
                  "keep_with_noise_tag": "otherwise"}},
     "rows": [{"claim": lb, "orig": ov, "replicate": rv, "delta": dl,
               "effect": ef, "verdict": vd, "source": sc}
              for lb, ov, rv, dl, ef, vd, sc in rows],
     # Why a claim moved is read off the two ABSOLUTE cells, and their
     # difference is a third number that lives in neither aggregate file.
     # Written here so the document can cite it with a source instead of
     # leaving the reader to subtract two cells and trust the arithmetic.
     "absolute_shifts": [
         {"model": mk, "rule": "auprc", "metric": m,
          "orig": orig_abs[(mk, "auprc")][m],
          "replicate": rep_abs[(mk, "auprc")][m],
          "delta": rep_abs[(mk, "auprc")][m] - orig_abs[(mk, "auprc")][m]}
         for mk in ARMS for m in ("auroc", "auprc", "pearson_r", "mse")
         if (mk, "auprc") in orig_abs and (mk, "auprc") in rep_abs],
     "posthoc_rule_extension": posthoc},
    io.open("reports_%s_verdict.json" % REP, "w", encoding="utf-8"),
    indent=2, ensure_ascii=False)
out.write("\nverdict rows written to reports_%s_verdict.json "
          "(the audit reads them)\n" % REP)

out.write("\nband boundaries, frozen 2026-12-06 20:30 and not moved:\n"
          "  |delta| >= effect            -> cannot state as a result\n"
          "  |delta| <= effect / 2        -> keep at reported precision\n"
          "  otherwise                    -> keep with a noise tag\n")
out.write("\nsource of every number above:\n")
out.write("  orig   %s differences, (a, b, rule) cell\n" % ORIG_AGG)
for label, _, _, _, _, _, src in rows:
    out.write("  rep    %-26s %s\n" % (label, src))

# -------------------------------------------- (2) recorded, not a trigger
out.write("\n\n= (2) RECORDED ONLY -- per-fold sign agreement [estimator: "
          "per-fold] =\n\n")
out.write("Guard 2 of the frozen rule: this is never a trigger. A different\n"
          "estimator from the one the verdict uses, printed so the verdict\n"
          "is not the only thing on the record.\n\n")
out.write("%-26s %s\n" % ("claim", "folds where rep and orig agree in sign"))
PFO = {mk: per_fold_metrics(od) for mk, (od, _, _) in ARMS.items()}
for label, a, b, rule, metric, rule2 in CLAIMS:
    if rule2 is not None:
        out.write("%-26s %s\n" % (label, "n/a (spans two selection rules)"))
        continue
    same = sum(1 for k in range(NF)
               if ((PFO[a][k][metric] - PFO[b][k][metric] > 0)
                   == (PF[a][k][metric] - PF[b][k][metric] > 0)))
    out.write("%-26s %d/%d\n" % (label, same, NF))

out.write("\nGuard 3: every KEEP above means only that THIS replicate did\n"
          "not shake that claim. n=1. It is not evidence of robustness.\n")
