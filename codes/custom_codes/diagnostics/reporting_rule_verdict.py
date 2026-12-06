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

orig_diff = {(d["a"], d["b"], d["rule"]): d
             for d in json.load(open(ORIG_AGG))["differences"]}
rep_diff = None
if os.path.exists(REP_AGG):
    jr = json.load(open(REP_AGG))
    rep_diff = {(d["a"], d["b"], d["rule"]): d for d in jr["differences"]}
    out.write("\nper-rule replicate aggregate found: %s\n"
              "  provenance.run = %s\n" % (REP_AGG, jr["provenance"]["run"]))
else:
    out.write("\nno %s on disk: the composite row is WITHHELD (see the\n"
              "command in this script's docstring).\n" % REP_AGG)


def rep_cell(a, b, rule, metric):
    """(value, source). auprc comes from the primary checkpoints' own test
    TSVs; any other rule needs the per-rule aggregate."""
    if rule == "auprc":
        return (ENS[a][metric] - ENS[b][metric],
                "reports_{%s,%s}_%s/test_fold*.tsv ensemble" % (a, b, REP))
    if rep_diff is None:
        return None, None
    return rep_diff[(a, b, rule)][metric], "%s differences" % REP_AGG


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
