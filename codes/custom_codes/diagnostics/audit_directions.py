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

  "NO MATCH IN TRUTH" on a 5.12 number. As of 2026-12-05 those are the
  frozen-trunk probes: drift +0.0013 / +0.0201; trunk gap 0.0236 (seed range
  0.0215-0.0253) and 0.0319 (0.0251-0.0379); LayerNorm control 0.0311
  (0.0257-0.0344) and 0.0318 (0.0235-0.0384); readout loss 0.0676 / 0.0448;
  head-retraining gain 0.0153; own-readout gap 0.0759; ensemble gains 0.0506 /
  0.0904 / 0.0787. All PER-FOLD; the aggregate file holds only 5-fold
  ensembles, so they cannot match by construction. Never put one in the same
  comparison as an ensemble number.

  "NO MATCH IN TRUTH" on a 5.13/5.14 number. 5.13 is per-fold VAL read off the
  traces (+0.0544, -0.0151, +0.0747, -0.0190); 5.14 holds the determinism check
  (0.0073, 0.0660) and the fold-0 replicate deltas (r 0.0042 / 0.0107, AUROC
  0.0663 / 0.0202, ...). Neither set is in the aggregate file. These sections
  ARE scanned -- unlike 5.12, whose body is skipped whole -- because they cite
  aggregate values under the flipped routing convention, the one place in this
  document where a sign error is both easy to make and invisible to a reader.
  So each of their own values belongs in PER_FOLD, and the passage quoting it
  has to say per-fold; the two tables that needed it now say so in the caption
  or the column header.

  That pairing is load-bearing, not decoration: 5.14's Phase3 delta AUPRC is
  +0.0150 and the aggregate's norouting-phase3 composite r is -0.0150. Value
  alone would exempt the real aggregate number wherever it appears; the truth
  table alone would claim the delta and flag it as a sign error.

As of 2026-12-05 a clean run is: 154 checked, 0 SIGN MISMATCH, 0 unsourced,
25 per-fold.

  "SIGN MISMATCH" in the routing subsection of 5.10. The table there is
  `norouting - phase3` (straight from the aggregate file) while the prose is
  deliberately `phase3 - norouting`, i.e. "routing's contribution". The
  convention block in that subsection states this. A sign mismatch ANYWHERE
  ELSE is a real finding.

  No known false positives as of 2026-12-05. The old one (-0.0279, the single-
  draw LayerNorm control) is gone because that measurement was redone with 5
  seeds and is now +0.0311.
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

# Every |value| in the truth table -- the estimate AND both CI bounds -- keyed to
# 4dp, so a number in the prose traces back to the cell it came from. Indexing
# the bounds matters: the prose quotes them constantly, and without them every
# bracket showed up as a bogus "NO MATCH" that buried the real ones.
# Each entry carries the matched value itself, so the sign check compares against
# THAT number and not the estimate -- a CI that straddles zero has a bound whose
# sign is the opposite of its estimate's.
by_val = {}
for k, v in truth.items():
    for slot, x in (("est", v[0]), ("lo", v[1]), ("hi", v[2])):
        by_val.setdefault(round(abs(x), 4), []).append((k, v, slot, x))

#  Per-fold probe values (5.12), per-fold val values (5.13) and run-to-run
#  spreads (5.14). These live in no aggregate cell, so matching them against the
#  truth table yields a "NO MATCH" at best and, when one happens to round to the
#  same 3dp as an unrelated ensemble cell, a bogus SIGN MISMATCH. Naming them
#  keeps "legitimately absent" apart from "nobody can source this".
PER_FOLD = {
    0.0013, 0.0201,                                  # 5.12 (1) probe drift
    0.0236, 0.0215, 0.0253, 0.0319, 0.0251, 0.0379,  # 5.12 (2) trunk gap
    0.0311, 0.0257, 0.0344, 0.0318, 0.0235, 0.0384,  # 5.12 (2) LayerNorm
    0.0676, 0.0448, 0.0153, 0.0759,                  # 5.12 (3) readout
    0.0506, 0.0904, 0.0787,                          # 5.12 (4) ensemble gain
    0.0057, 0.0175, 0.0285, 0.0352, 0.0208, 0.0523, 0.0517, 0.0326,  # per fold
    0.0544, 0.0151, 0.0747, 0.0190,                  # 5.13 budget matching
    0.0073, 0.0660,                                  # 5.14 determinism check
    # 0.0150 (5.14's Phase3 replicate delta AUPRC) is deliberately NOT here:
    # it collides at 4dp with the aggregate +0.0150 routing contribution that
    # 5.14 cites three times, and listing it exempted those three genuine
    # aggregate citations -- failure mode (1) all over again. Leaving it out
    # costs only a misleading tag on one delta; listing it hides real numbers.
    0.0042, 0.0107, 0.0663, 0.0202, 0.0096, 0.0009, 0.0008,  # 5.14 rep1 delta
    0.0048, 0.0489, 0.0266, 0.0423, 0.0308, 0.0044, 0.0030, 0.0032,  # 5.14 jitter
    0.0370, 0.0379, 0.0388, 0.0396,                  # 5.14 rep1 MSE levels
}

lines = open(DOC, encoding="utf-8").read().split("\n")
spans = []
for i, l in enumerate(lines):
    if re.match(r"^### 5\.1[01]|^## 7\.", l):
        spans.append(i)
end = next(i for i, l in enumerate(lines)
           if l.startswith("## 8.") or l.startswith("## 9."))
start = spans[0]

# 5.12's body is skipped whole: it is almost entirely per-fold probe values,
# and 5.15 enumerates them. 5.13-5.15 are NOT skipped -- they cite aggregate
# numbers under the flipped routing convention, which is the one place in this
# document where a sign error is both easy to make and invisible, so they get
# the full check and their own values go in PER_FOLD.
skip = []
for i, l in enumerate(lines):
    if l.startswith("### 5.12"):
        j = next(k for k in range(i + 1, len(lines))
                 if lines[k].startswith("### 5.13"))
        skip.append((i, j))
        break

# The direction-audit subsection of 5.10 documents THIS script -- its exemption
# list quotes the very values it exempts. Scanning it is circular and inflates
# the per-fold count with the bookkeeping table's own rows.
for i, l in enumerate(lines):
    if l.startswith("#### 방향 전수 대조"):
        j = next(k for k in range(i + 1, len(lines))
                 if lines[k].startswith("#### ") or lines[k].startswith("### "))
        skip.append((i, j))
        break

# The routing subsection of 5.10 writes the prose as phase3 - norouting ("what
# routing contributes") while its table is norouting - phase3, straight from the
# aggregate file. The convention block there says so explicitly, so flip the
# expected sign for norouting-pair cells inside it -- and nowhere else.
flip = []
for i, l in enumerate(lines):
    if l.startswith("#### routing의 기여"):
        j = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("#### "))
        flip.append((i, j))


def in_spans(i, sp):
    return any(a <= i < b for a, b in sp)

out.write("\n\n= EVERY SIGNED NUMBER IN 5.10 / 5.11 / 7 =\n\n")
pat = re.compile(r"[−+-]\s?0\.0\d{2,4}")
# The prose writes routing's contribution as phase3 - norouting, the opposite of
# the aggregate file's norouting - phase3. The convention block in 5.10 says so,
# and 0, 7 and 9 repeat the flipped form, so detect it by what the line is
# talking about rather than by which section it sits in. Applies ONLY to
# norouting-pair cells: a flipped sign on any other pair is a real finding.
# Deliberately narrow. "epoch" and "복제" were tried here and are far too
# broad: they appear all over 9, which let the genuine aggregate value
# +0.0150 (norouting-phase3 composite r) be exempted as per-fold there.
# A word earns a place on this list only if a passage containing it is
# always talking about a per-fold or per-run number.
PERFOLD_WORDS = ("per-fold", "프로브", "동일 head", "동일 판독",
                 "5.12", "5.13", "5.14", "per-run")


def perfold_prose(i):
    """True when line i sits in a passage that is explicitly about per-fold
    or per-run numbers.

    Scoping the allowlist by VALUE alone was wrong in both directions. Checked
    before the truth lookup it swallowed three aggregate numbers that happen to
    equal a per-fold one (CI bound -0.0201, the -0.0676 AUPRC difference, CI
    bound -0.0523). Checked after, it let the truth table claim genuine
    per-fold values (+0.0013, +0.0201) via coincidental opposite-signed CI
    bounds. So require BOTH: the value is on the list AND the passage says it
    is per-fold. Aggregate tables never say that; the 0 and 7 summaries do.
    """
    window = "".join(lines[max(0, i - 5):i + 1])
    return any(w in window for w in PERFOLD_WORDS)


def routing_prose(i):
    """True when line i sits in a passage about what routing CONTRIBUTES.

    Matching the line alone is not enough: the flipped-convention numbers often
    land several lines below the sentence that introduces them. So look back a
    short window and require both words -- "routing" and "기여" -- to appear in
    it. Even a false positive here only relaxes the sign check for norouting
    pairs, which is the only place the convention is flipped.
    """
    if in_spans(i, flip):
        return True
    window = "\n".join(lines[max(0, i - 5):i + 1])
    return "routing" in window and "기여" in window
hits = perfold = unsourced = mismatch = 0
for i in range(start, end):
    if in_spans(i, skip):
        continue
    raw = lines[i]
    txt = raw.replace("−", "-")
    routing_ctx = routing_prose(i)
    for m in pat.finditer(txt):
        s = m.group(0).replace(" ", "")
        val = abs(float(s))
        hits += 1
        ctx = re.sub(r"\s+", " ", raw.strip())[:104]

        # Allowlist AND passage must agree -- see perfold_prose().
        if round(val, 4) in PER_FOLD and perfold_prose(i):
            perfold += 1
            out.write("L%-5d %-9s PER-FOLD / PER-RUN (not in aggregate)\n"
                      % (i + 1, s))
            continue

        cand = by_val.get(round(val, 4))
        if cand is None:
            cand = [c for cs in by_val.values() for c in cs
                    if round(abs(c[3]), 3) == round(val, 3)]
        if not cand:
            unsourced += 1
            out.write("L%-5d %-9s NO MATCH IN TRUTH   | %s\n" % (i + 1, s, ctx))
            continue
        tag = ";".join("%s-%s/%s/%s.%s %s"
                       % (k[0][:6], k[1][:6], k[2][:6], k[3], slot,
                          "SIG" if v[4] else "ns")
                       for k, v, slot, x in cand[:3])
        signs = set()
        for k, v, slot, x in cand:
            signs.add("-" if x < 0 else "+")
            if routing_ctx and "norouting" in k[0]:
                signs.add("+" if x < 0 else "-")
        doc_sign = "-" if s.startswith("-") else "+"
        if doc_sign in signs:
            flag = ""
        else:
            mismatch += 1
            flag = "  <<< SIGN MISMATCH"
        out.write("L%-5d %-9s %-56s%s\n" % (i + 1, s, tag, flag))

out.write("\nsigned numbers checked: %d\n" % hits)
out.write("  per-fold / per-run (expected absent from aggregate): %d\n" % perfold)
out.write("  unsourced (NO MATCH -- investigate each):            %d\n" % unsourced)
out.write("  SIGN MISMATCH (must be 0):                           %d\n" % mismatch)
out.write("skipped section bodies: %s | routing-convention spans: %s\n"
          % ("; ".join("%d-%d" % (a + 1, b) for a, b in skip) or "none",
             "; ".join("%d-%d" % (a + 1, b) for a, b in flip) or "none"))
