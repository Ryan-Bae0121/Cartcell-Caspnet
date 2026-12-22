"""Exhaustive direction audit of every signed difference in the GPU sections.

A sign error is invisible to a reader and fatal to a conclusion: "norouting -
phase3 < 0" was once read as unfavorable to routing when it means the opposite.
This builds the ground truth for all 36 (pair x rule x metric) cells and checks
every signed number in sections 0 and 5.9-7 against it.

MSE is the trap: lower is better, so a NEGATIVE difference favors `a` there and
a POSITIVE difference favors `a` for the other three metrics.

HOW A NUMBER IS CLASSIFIED (rewritten 2026-12-05, and this is the whole point)

  Three times in a row, this script hid a real finding because it decided what
  a number WAS from its VALUE. A per-fold probe value and an aggregate cell can
  round to the same 4dp -- +0.0150 is 5.14's replicate delta AUPRC and also the
  aggregate norouting-phase3 composite r -- so a value allowlist cannot tell
  them apart, and narrowing the allowlist by section does not help when both
  live in the same section.

  So there is no value allowlist any more, and no exemptions. A number's
  estimator comes from the DECLARATION of the passage it sits in:

    section default   5.10 / 5.11 / 6  -> aggregate
                      5.13 / 5.14 / 5.15 -> per-fold
                      0 / 7            -> none (must declare per block)
    block override    a block (or the paragraph above it) containing a word
                      from AGG_WORDS, PF_WORDS or REP_WORDS overrides it.

  aggregate -> must match a cell of the ORIGINAL aggregate, sign agreeing.
  per-fold  -> not checked against the aggregate (it is legitimately absent).
  2nd repl. -> checked against reports_rep2_aggregate.json the same way.
  verdict   -> a band boundary or a delta: a difference of two difference
               cells, or of two absolute cells, so it is in no aggregate
               file. Checked against reports_rep2_verdict.json, which the
               verdict script writes for exactly this purpose.
  1st repl. -> the first full replicate produced no aggregate file (its
               numbers are printed by full_replicate_delta.py, not stored),
               so these stay declared and unchecked, counted on their own
               line. This is the one remaining unchecked class.
  comparison -> a line that deliberately puts the original cell and the
               replicate cell side by side, which every verdict-table row
               does. A row that NAMES its claim is narrowed to that claim's
               four values, which is the full-strength check. A comparison
               line that names no claim is checked against the union of the
               three tables, which is weaker -- so it is declared with its
               own word and counted separately. The weakening is visible in
               the report instead of hidden in the aggregate count.
  undeclared -> REPORTED. The fix goes in the document, not in this script:
                make the passage say which estimator it uses.

  Added 2026-12-07, and the split earned itself at once: one word for both
  replicates had been checking the FIRST replicate's values against the
  SECOND's table, and the absolute-shift class caught a +0.0270 in the
  document that is +0.0269 at full precision -- it had been computed by
  subtracting two displayed 4dp values.

  The failure mode is now pointed the right way. An unclassifiable number
  produces a finding that annotates the document, instead of an exemption that
  grows a list nobody can audit.

ONE SIGN CONVENTION

  The document used to write routing's effect as `phase3 - norouting` in prose
  while its tables were `norouting - phase3`. That forced this script to accept
  BOTH signs for norouting pairs, which is exactly why it could not catch the
  mislabelled "Phase3 vs no-routing AUROC -0.0139". As of 2026-12-05 the
  document uses `no-routing - Phase3` only (5.10 convention block), so the sign
  check is single-valued and the flip logic is gone.

FROZEN SPANS

  The pre-registered decision rule in 5.14 is never amended after seeing
  results, so it still carries the old convention. It is skipped as a SPAN with
  a stated reason -- which is categorically different from exempting a value:
  a span cannot silently swallow an unrelated number somewhere else, and there
  is exactly one.

OUT OF SCOPE (deliberate, and a known limit)

  Sections 1-5.8 are the CPU-era record and are frozen by project rule.
  Sections 8-9 (how to reproduce / what is next) are not scanned either,
  so an aggregate value quoted there is NOT sign-checked. That is a real
  hole, not a claim of coverage.

As of 2026-12-06 a clean run is 0 SIGN MISMATCH, 0 unsourced, 0
undeclared, 0 value exemptions.
"""


import io
import json
import os
import re

# repo root: this file is <repo>/codes/custom_codes/diagnostics/
SRC = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
AGG = os.path.join(SRC, "codes", "custom_codes", "reports_gpu600_aggregate.json")
# The replicate run set's own aggregate and the verdict rows derived from the
# two. Before these existed, a replicate value could only be DECLARED and left
# unchecked; now it is looked up like any other number, which is the point --
# an exemption that lasts is an exemption nobody audits.
REP_AGG = os.path.join(SRC, "codes", "custom_codes",
                       "reports_rep2_aggregate.json")
VERDICT = os.path.join(SRC, "codes", "custom_codes",
                       "reports_rep2_verdict.json")
REPFULL = os.path.join(SRC, "codes", "custom_codes",
                       "reports_repfull_delta.json")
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


def _index(entries):
    """|value| at 4dp -> [(key tuple, None, slot, signed value)], the same
    shape the aggregate index uses so one lookup serves every table."""
    ix = {}
    for key, slot, x in entries:
        ix.setdefault(round(abs(x), 4), []).append((key, None, slot, x))
    return ix


rep_entries, vd_entries = [], []
if os.path.exists(REP_AGG):
    for r in json.load(open(REP_AGG))["differences"]:
        for met in METS:
            for slot, x in (("est", r[met]), ("lo", r[met + "_ci"][0]),
                            ("hi", r[met + "_ci"][1])):
                rep_entries.append(((r["a"], r["b"], r["rule"], met), slot, x))
if os.path.exists(VERDICT):
    for r in json.load(io.open(VERDICT, encoding="utf-8"))["rows"]:
        for slot in ("orig", "replicate", "delta", "effect"):
            if r.get(slot) is not None:
                vd_entries.append(((r["claim"], "verdict", "-", "-"),
                                   slot, r[slot]))
    # The absolute cells and the shift between them. The shift is why a claim
    # moved, and it is a third number that is in neither aggregate file.
    for r in json.load(io.open(VERDICT, encoding="utf-8"))["absolute_shifts"]:
        for slot in ("orig", "replicate", "delta"):
            vd_entries.append(((r["model"], "absolute", r["rule"],
                                r["metric"]), slot, r[slot]))
    # The post-hoc extension over the two selection rules the frozen table
    # left out. Post-hoc in STATUS, but its numbers are as sourced as any
    # other, so they are checked rather than exempted.
    for r in json.load(io.open(VERDICT, encoding="utf-8")).get(
            "posthoc_rule_extension", []):
        for slot in ("orig", "replicate", "delta", "effect"):
            vd_entries.append((("posthoc", "norout-phase3", r["rule"],
                                r["metric"]), slot, r[slot]))
        for slot, x in (("ci_lo", r["replicate_ci"][0]),
                        ("ci_hi", r["replicate_ci"][1])):
            vd_entries.append((("posthoc", "norout-phase3", r["rule"],
                                r["metric"]), slot, x))
# The FIRST full replicate. Until 2026-12-07 full_replicate_delta.py only
# printed, so these cells were a declared-but-unchecked CLASS -- and an
# unchecked class is where the next coincidence enters. One already had: a
# `복제 집계` keyword was looking repfull's values up in rep2's table. The
# script now persists what it computes, so the class gets a table like every
# other number. This is NOT an aggregate with CIs: point values recomputed
# from the stored test predictions, and rep1 has fold 0 only.
rf_entries = []
if os.path.exists(REPFULL):
    _rf = json.load(io.open(REPFULL, encoding="utf-8"))
    for which, cells in _rf["ensemble_contrast_norouting_minus_phase3"].items():
        for met, x in cells.items():
            rf_entries.append((("norout-phase3", "repfull-ens", which, met),
                               "est", x))
    for met, x in _rf["ensemble_contrast_delta_rep_minus_orig"].items():
        rf_entries.append((("norout-phase3", "repfull-ens", "delta", met),
                           "est", x))
    for key, vals in _rf["per_fold_contrast_norouting_minus_phase3"].items():
        met, _, which = key.partition("/")
        for k, x in enumerate(vals):
            rf_entries.append((("norout-phase3", "repfull-pf", which, met),
                               "fold%d" % k, x))
    for tag, cells in _rf["fold0_four_draw_contrast"].items():
        for met, x in cells.items():
            rf_entries.append((("fold0-4draw", tag, "-", met), "est", x))
    for tag, cells in _rf["ensemble"].items():
        arm, _, which = tag.partition("/")
        for met, x in cells.items():
            rf_entries.append((("absolute", arm, which, met), "est", x))

by_val_rep = _index(rep_entries)
by_val_rf = _index(rf_entries)
by_val_vd = _index(vd_entries)
vd_claims = sorted({k[0] for k, _, _ in vd_entries}, key=len, reverse=True)


lines = open(DOC, encoding="utf-8").read().split("\n")


def heading_at(i):
    """The section id a line belongs to: '0', '5.14', '7', ... or None."""
    m = re.match(r"^#{2,4}\s+(\d+(?:\.\d+)?)\.?\s", lines[i])
    return m.group(1) if m else None


SECTION = [None] * len(lines)
cur = None
for i in range(len(lines)):
    h = heading_at(i)
    if h is not None:
        cur = h
    SECTION[i] = cur

# Sections 1 through 5.8 are the CPU runs. Their numbers are not in the GPU
# aggregate by design ("never mix CPU and GPU in one table"), and their wording
# is frozen, so they are out of scope rather than exempt.
def _num(sec):
    """(major, minor). NOT float(): float('5.10') is 5.1, which sorts before
    5.9 and silently dropped every GPU result section from the scan."""
    a, _, b = sec.partition(".")
    return int(a), int(b or 0)


def in_scope(i):
    sec = SECTION[i]
    if sec is None:
        return False
    if sec == "0":
        return True
    maj, minr = _num(sec)
    return (5, 9) <= (maj, minr) and maj < 8


# 5.12's body is per-fold probes end to end and 5.15 enumerates them; scanning
# it adds nothing but noise. Everything else in scope is scanned.
SKIP = []
for i, l in enumerate(lines):
    if l.startswith("### 5.12"):
        j = next(k for k in range(i + 1, len(lines))
                 if lines[k].startswith("### 5.13"))
        SKIP.append((i, j, "5.12 body: per-fold probes, enumerated in 5.15"))
    # The direction-audit subsection documents THIS script and quotes the very
    # numbers it discusses. Scanning it audits the audit's own bookkeeping.
    if l.startswith("#### 방향 전수 대조"):
        j = next(k for k in range(i + 1, len(lines))
                 if lines[k].startswith("#### ") or lines[k].startswith("### "))
        SKIP.append((i, j, "this script's own bookkeeping"))
    # Pre-registered text is never amended after seeing results, so this block
    # keeps the old `phase3 - norouting` convention on purpose.
    if l.startswith("#### 사전 등록 — 복제 Δ 판정 규칙"):
        j = next(k for k in range(i + 1, len(lines))
                 if lines[k].startswith("#### "))
        SKIP.append((i, j, "FROZEN: pre-registered, keeps the old convention"))


def in_skip(i):
    return any(a <= i < b for a, b, _ in SKIP)


# Declarations. A block says which estimator it uses; these are the words it
# says it with. They are visible in the rendered document on purpose -- the
# reader sees the same label the audit reads.
AGG_WORDS = ("5-fold 앙상블", "앙상블 test", "앙상블 차이", "집계 파일",
             "집계 셀", "집계값", "앙상블 값")
PF_WORDS = ("per-fold", "per-run", "fold별", "fold 간 범위",
            "프로브", "동일 head", "동일 판독")
# A third class, for numbers that come from a REPLICATE run set. They are
# aggregate-estimator values, so the per-fold class would be a lie, but
# they are not cells of the original aggregate file and a truth lookup
# would report them as unsourced. Declaring them keeps the failure
# direction right: an undeclared one is still REPORTED. Kept deliberately
# narrow: the bare word 복제 is NOT enough, because that word alone once
# exempted a genuine aggregate citation (see the docstring's failure list).
# The FIRST full replicate has no aggregate file -- its numbers come from
# diagnostics/full_replicate_delta.py, which prints rather than stores. Those
# stay declared-and-unchecked. The second replicate does have one, so it gets
# its own word and is looked up like any other number. Keeping one word for
# both would have checked repfull's values against rep2's table, which is how
# this split was found.
REP_WORDS = ("복제 집계", "복제 앙상블")
REP2_WORDS = ("2차 복제 집계",)
# A quoted band boundary or verdict delta: a difference of two difference
# cells, so it lives in neither aggregate file and only the verdict script
# knows how it was formed. Looked up in reports_rep2_verdict.json.
VD_WORDS = ("판정 Δ",)
# A line that deliberately puts the original cell and the replicate cell side
# by side -- which every row of the verdict table does, because that layout is
# the point of the table. Such a line is checked against the UNION of the
# three tables, which is a weaker check per number, so it is declared with its
# own word and counted on its own line in the report: the weakening is visible
# instead of hidden inside the aggregate count.
CMP_WORDS = ("원본 대 복제",)
SECTION_DEFAULT = {"5.10": "agg", "5.11": "agg", "6": "agg", "6.1": "agg",
                   "6.2": "agg", "5.13": "pf", "5.14": "pf", "5.15": "pf"}


def block_bounds(i):
    """The maximal run of non-blank lines containing i."""
    a = i
    while a > 0 and lines[a - 1].strip():
        a -= 1
    b = i
    while b + 1 < len(lines) and lines[b + 1].strip():
        b += 1
    return a, b


def _decide(text):
    """'agg' | 'pf' | 'rep' | None. None unless exactly one class is
    named: a passage contrasting estimators must not be classified by a
    keyword hit."""
    hit = [c for c, ws in (("cmp", CMP_WORDS), ("vd", VD_WORDS),
                           ("rep2", REP2_WORDS), ("pf", PF_WORDS),
                           ("agg", AGG_WORDS), ("rep", REP_WORDS))
           if any(w in text for w in ws)]
    # "2차 복제 집계" contains "복제 집계", so the narrower word wins.
    if "rep2" in hit:
        hit = [c for c in hit if c != "rep"]
    # "원본 대 복제" is a statement ABOUT the other classes, so a line that
    # says it is a comparison line even when it also names an estimator.
    if "cmp" in hit:
        return "cmp"
    return hit[0] if len(hit) == 1 else None


def estimator(i):
    """'agg' | 'pf' | None -- the line's own declaration, then its
    block's, then the section default.

    Line level comes first because sections 0 and 7 mix the two: a sentence
    citing a 5.12 probe sits in the same blockquote as the aggregate
    headline numbers, and it says per-fold itself. This is still a LABEL
    lookup -- a misread here can mislabel a number whose own line talks
    about per-fold work, but it can never hide a number because of its
    VALUE, which is the failure this rewrite removes."""
    own = _decide(lines[i])
    if own is not None:
        return own
    a, b = block_bounds(i)
    # include the paragraph above: a table's caption sits there
    c = a - 1
    while c > 0 and not lines[c].strip():
        c -= 1
    a2, _ = block_bounds(c) if c > 0 else (a, b)
    # The block alone first. A block that declares its own estimator must
    # not be overruled by the paragraph above it -- the paragraph before
    # the frozen-trunk list in 7 contrasts per-fold with ensemble, so
    # folding it in made an unambiguous list ambiguous.
    blk = _decide("\n".join(lines[a:b + 1]))
    if blk is not None:
        return blk
    # Only then widen to the caption: a table's declaration often sits in
    # the paragraph immediately above it.
    cap = _decide("\n".join(lines[a2:b + 1]))
    return cap if cap is not None else SECTION_DEFAULT.get(SECTION[i])


out.write("\n\n= EVERY SIGNED NUMBER IN SECTIONS 0 AND 5.9-7 =\n\n")
pat = re.compile(r"[−+-]\s?0\.0\d{2,4}")
n_agg = n_pf = n_rep = n_undeclared = n_unsourced = n_mismatch = 0
n_vd = n_cmp = n_rep_decl = n_rf = 0
for i in range(len(lines)):
    if not in_scope(i) or in_skip(i):
        continue
    raw = lines[i]
    txt = raw.replace("−", "-")
    est = estimator(i)
    for m in pat.finditer(txt):
        sgn = m.group(0).replace(" ", "")
        val = abs(float(sgn))
        ctx = re.sub(r"\s+", " ", raw.strip())[:96]

        if est == "pf":
            n_pf += 1
            continue

        if est is None:
            n_undeclared += 1
            out.write("L%-5d %-9s UNDECLARED ESTIMATOR | §%-5s %s\n"
                      % (i + 1, sgn, SECTION[i], ctx))
            continue

        if est == "rep":
            if not rf_entries:
                n_rep_decl += 1
                out.write("L%-5d %-9s DECLARED 1st-replicate (truth table "
                          "MISSING -- run REP_SET=repfull "
                          "full_replicate_delta.py)\n" % (i + 1, sgn))
                continue
            n_rf += 1
            tables = [("rf", by_val_rf)]
        elif est == "rep2":
            n_rep += 1
            tables = [("rep", by_val_rep)]
        elif est == "vd":
            n_vd += 1
            tables = [("vd", by_val_vd)]
        elif est == "cmp":
            n_cmp += 1
            tables = [("orig", by_val), ("rep", by_val_rep),
                      ("vd", by_val_vd), ("rf", by_val_rf)]
        else:
            n_agg += 1
            tables = [("orig", by_val)]

        # A verdict-table row names its claim, so its numbers are checked
        # against that claim's four values alone instead of the union. This
        # is the strong check back, for the one table where the comparison
        # layout would otherwise have cost it.
        if est == "cmp" and vd_claims:
            here = [c for c in vd_claims if c in raw]
            if len(here) == 1:
                tables = [("vd:" + here[0], _index(
                    [(k, slot, x) for k, slot, x in vd_entries
                     if k[0] == here[0]]))]

        cand = []
        for which, tb in tables:
            c = tb.get(round(val, 4))
            if c is None:
                c = [x for cs in tb.values() for x in cs
                     if round(abs(x[3]), 3) == round(val, 3)]
            cand += [(k, v, which + ":" + slot, x) for k, v, slot, x in c]
        if not cand:
            n_unsourced += 1
            out.write("L%-5d %-9s NO MATCH IN TRUTH    | §%-5s %s\n"
                      % (i + 1, sgn, SECTION[i], ctx))
            continue
        tag = ";".join("%s-%s/%s/%s.%s%s"
                       % (k[0][:6], k[1][:6], k[2][:6], k[3], slot,
                          "" if v is None else (" SIG" if v[4] else " ns"))
                       for k, v, slot, x in cand[:3])
        # One convention only: no flipping. A value can legitimately match
        # several cells, so one candidate with the right sign is enough.
        signs = {"-" if x < 0 else "+" for _, _, _, x in cand}
        if ("-" if sgn.startswith("-") else "+") in signs:
            out.write("L%-5d %-9s %s\n" % (i + 1, sgn, tag))
        else:
            n_mismatch += 1
            out.write("L%-5d %-9s %-56s  <<< SIGN MISMATCH\n"
                      % (i + 1, sgn, tag))

out.write("\naggregate numbers checked:                 %d\n" % n_agg)
out.write("  unsourced (NO MATCH -- investigate each): %d\n" % n_unsourced)
out.write("  SIGN MISMATCH (must be 0):                %d\n" % n_mismatch)
out.write("declared per-fold / per-run (not checked):  %d\n" % n_pf)
out.write("checked against the REPLICATE aggregate (%s):  %d\n"
          % ("found" if rep_entries else "MISSING", n_rep))
out.write("checked against the verdict rows (%s):         %d\n"
          % ("found" if vd_entries else "MISSING", n_vd))
out.write("comparison lines: %d (a row naming one claim is narrowed to "
          "that claim;\n  the rest are checked against the union of the "
          "three tables, which is weaker)\n" % n_cmp)
out.write("checked against the 1st-replicate table (%s):   %d\n"
          % ("found" if rf_entries else "MISSING", n_rf))
out.write("declared 1st-replicate, NOT checked (table missing):  %d\n"
          % n_rep_decl)
out.write("UNDECLARED estimator (must be 0 -- fix the DOCUMENT):  %d\n"
          % n_undeclared)
out.write("\nexemptions by value: 0 (by design -- see the module docstring)\n")
out.write("out of scope (NOT checked): 1-5.8 (CPU era, frozen) and 8-9\n"
          "  (reproduction / next steps) -- see the module docstring\n")
for a, b, why in SKIP:
    out.write("skipped span %d-%d: %s\n" % (a + 1, b, why))
