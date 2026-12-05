"""Exhaustive direction audit of every difference statement in 5.10 / 5.11 / 7.

A sign error is invisible to a reader and fatal to a conclusion: "norouting -
phase3 < 0" was read as unfavorable to routing when it means the opposite. This
builds the ground truth for all 36 (pair x rule x metric) cells, then pulls every
signed number out of the three sections and checks it against that truth.

MSE is the trap: lower is better, so a NEGATIVE difference favors `a` there and
a POSITIVE difference favors `a` for the other three metrics.

Reading the output -- three classes of benign line, as of 2026-12-05:

  "NO MATCH IN TRUTH" on a CI bound. The truth table is keyed on the estimate
  only, so every bracket the prose quotes ([-0.0523, -0.0191] and friends) lands
  here. Check it against the GROUND TRUTH block printed above by hand.

  "NO MATCH IN TRUTH" on a 5.12 number (+0.0013 +0.0201 -0.0253 -0.0279 0.0286
  0.0659 0.0492 0.0153 0.0759 0.0506 0.0904 0.0787). Those are PER-FOLD probe
  values; the aggregate file holds only 5-fold ensembles, so they cannot match
  by construction. Never put them in the same comparison as an ensemble number.

  "SIGN MISMATCH" in the routing subsection of 5.10. The table there is
  `norouting - phase3` (straight from the aggregate file) while the prose is
  deliberately `phase3 - norouting`, i.e. "routing's contribution". The
  convention block in that subsection states this. A sign mismatch ANYWHERE
  ELSE is a real finding.

  One known false positive: -0.0279 (5.12 LayerNorm control, per-fold) rounds
  to the same 3dp as norouting-phase3/rmax/auprc +0.0276 and gets flagged.
"""

import io
import json
import os
import re

# repo root: this file is <repo>/codes/custom_codes/diagnostics/
SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
AGG = os.path.join(SRC, "codes", "custom_codes", "reports_gpu600_aggregate.json")
DOC = os.path.join(SRC, "docs", "project_status.md")

out = io.open(1, "w", encoding="utf-8", closefd=False)
d = json.load(open(AGG))

METS = ["auroc", "auprc", "pearson_r", "mse"]
LOWER_BETTER = {"mse"}


def favors(a, b, met, est):
    """Which model the sign points to. None when the CI covers zero."""
    if met in LOWER_BETTER:
        return a if est < 0 else b
    return a if est > 0 else b


truth = {}
out.write("= GROUND TRUTH: differences, all pairs x rules x metrics =\n\n")
out.write("%-22s %-10s %-10s %10s %22s %7s  %-10s %s\n"
          % ("pair", "rule", "metric", "estimate", "95% CI", "p", "favors", "sig"))
for r in d["differences"]:
    for met in METS:
        est, (lo, hi), p = r[met], r[met + "_ci"], r[met + "_p"]
        sig = not (lo <= 0 <= hi)
        fav = favors(r["a"], r["b"], met, est)
        truth[(r["a"], r["b"], r["rule"], met)] = (est, lo, hi, p, sig, fav)
        out.write("%-22s %-10s %-10s %+10.4f  [%+8.4f, %+8.4f] %7.3f  %-10s %s\n"
                  % (f"{r['a']}-{r['b']}", r["rule"], met, est, lo, hi, p,
                     fav, "SIG" if sig else "ns"))

# Every |value| in the truth table, keyed to 4dp, so a number in the prose can be
# traced back to the cell it must have come from.
by_val = {}
for k, v in truth.items():
    by_val.setdefault(round(abs(v[0]), 4), []).append((k, v))

lines = open(DOC, encoding="utf-8").read().split("\n")
spans = []
for i, l in enumerate(lines):
    if re.match(r"^### 5\.1[01]|^## 7\.", l):
        spans.append(i)
end = next(i for i, l in enumerate(lines)
           if l.startswith("## 8.") or l.startswith("## 9."))
start = spans[0]

out.write("\n\n= EVERY SIGNED NUMBER IN 5.10 / 5.11 / 7 =\n\n")
pat = re.compile(r"[−+-]\s?0\.0\d{2,4}")
hits = 0
for i in range(start, end):
    raw = lines[i]
    txt = raw.replace("−", "-").replace("\u2212", "-")
    for m in pat.finditer(txt):
        s = m.group(0).replace(" ", "")
        val = abs(float(s))
        key = round(val, 4)
        cand = by_val.get(key) or by_val.get(round(val, 3))
        if cand is None:
            # try 3dp rounding against every cell
            cand = [(k, v) for k, v in truth.items()
                    if round(abs(v[0]), 3) == round(val, 3)]
        hits += 1
        ctx = re.sub(r"\s+", " ", raw.strip())[:104]
        if not cand:
            out.write("L%-5d %-9s NO MATCH IN TRUTH   | %s\n" % (i + 1, s, ctx))
            continue
        tag = ";".join("%s-%s/%s/%s %s" % (k[0][:6], k[1][:6], k[2][:6], k[3],
                                           "SIG" if v[4] else "ns")
                       for k, v in cand[:3])
        signs = {("-" if v[0] < 0 else "+") for _, v in cand}
        doc_sign = "-" if s.startswith("-") else "+"
        flag = "" if doc_sign in signs else "  <<< SIGN MISMATCH"
        out.write("L%-5d %-9s %-52s%s\n" % (i + 1, s, tag, flag))
out.write("\nsigned numbers checked: %d\n" % hits)
