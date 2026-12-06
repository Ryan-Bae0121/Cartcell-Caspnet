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

  aggregate -> must match a truth cell, and the sign must agree.
  per-fold  -> not checked against the aggregate (it is legitimately absent).
  replicate -> a REPLICATE run set's value. Aggregate estimator, but not a
               cell of the original aggregate file, so a truth lookup
               would call it unsourced. Declared, counted separately, and
               sourced to diagnostics/full_replicate_delta.py.
  undeclared -> REPORTED. The fix goes in the document, not in this script:
                make the passage say which estimator it uses.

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
REP_WORDS = ("복제 집계", "복제 앙상블")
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
    hit = [c for c, ws in (("pf", PF_WORDS), ("agg", AGG_WORDS),
                           ("rep", REP_WORDS))
           if any(w in text for w in ws)]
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
        if est == "rep":
            n_rep += 1
            continue
        if est is None:
            n_undeclared += 1
            out.write("L%-5d %-9s UNDECLARED ESTIMATOR | §%-5s %s\n"
                      % (i + 1, sgn, SECTION[i], ctx))
            continue

        n_agg += 1
        cand = by_val.get(round(val, 4))
        if cand is None:
            cand = [c for cs in by_val.values() for c in cs
                    if round(abs(c[3]), 3) == round(val, 3)]
        if not cand:
            n_unsourced += 1
            out.write("L%-5d %-9s NO MATCH IN TRUTH    | §%-5s %s\n"
                      % (i + 1, sgn, SECTION[i], ctx))
            continue
        tag = ";".join("%s-%s/%s/%s.%s %s"
                       % (k[0][:6], k[1][:6], k[2][:6], k[3], slot,
                          "SIG" if v[4] else "ns")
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
out.write("declared replicate-set (not in the original aggregate): %d\n"
          % n_rep)
out.write("UNDECLARED estimator (must be 0 -- fix the DOCUMENT):  %d\n"
          % n_undeclared)
out.write("\nexemptions by value: 0 (by design -- see the module docstring)\n")
out.write("out of scope (NOT checked): 1-5.8 (CPU era, frozen) and 8-9\n"
          "  (reproduction / next steps) -- see the module docstring\n")
for a, b, why in SKIP:
    out.write("skipped span %d-%d: %s\n" % (a + 1, b, why))
