"""Budget matching from the traces already on disk -- zero extra compute.

Phase3 warm-starts from Phase2's AUPRC-selected checkpoint, so the weights that
get evaluated carry

    Phase2's selected epoch  +  Phase3's selected epoch

passes of training, while Phase2's evaluated weights carry only its own selected
epoch. That is the confound behind the +0.0376 regression lead. The matched
epoch is NOT 220+600: total compute spent is irrelevant, only what is baked into
the weights being scored.

Everything needed is in reports_*_gpu600/trace/*.jsonl -- but those traces hold
VAL metrics only (n=5126, the held-out fold), never test. So this answers the
question at val level. It cannot produce a test number: test weights at an
arbitrary epoch were never saved (train_phase2.py:186 writes only on `better`).

Three quantities per fold, all val, all on the same fold split (KFold seed 42,
identical across models):

  unmatched   Phase2 @ its own AUPRC argmax     vs Phase3 @ its AUPRC argmax
              -- selection-matched, budget-UNmatched. This is what 5.10 reports.
  matched     Phase2 @ the matched epoch (fixed) vs Phase3 @ its AUPRC argmax
              -- budget-matched, selection-UNmatched (Phase3 still gets argmax).
  window      Phase2 @ AUPRC argmax over [0, matched]  vs the same
              -- budget- AND selection-matched.

The third one is the honest version, and whether it differs from `unmatched` is
itself a finding: if Phase2's global argmax already falls inside the matched
window, restricting the budget changes Phase2's pick not at all, and then the
budget confound and the selection confound are the same confound.
"""

import io
import json
import os

CC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = io.open(1, "w", encoding="utf-8", closefd=False)

RUNS = {
    "phase2": ("reports_phase2_gpu600", "phase2"),
    "phase3": ("reports_phase3_gpu600", "phase3"),
    "norouting": ("reports_phase3_norouting_gpu600", "phase3"),
}
RULES = {
    "auprc": lambda m: m["auprc"],
    "rmax": lambda m: m["pearson_r"],
}


def trace(run, fold):
    d, pre = RUNS[run]
    p = os.path.join(CC, d, "trace", "%s_fold%d.jsonl" % (pre, fold))
    rows = []
    for line in io.open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            rows.append((r["epoch"], r["metrics"]))
    rows.sort()
    assert [e for e, _ in rows] == list(range(len(rows))), (run, fold, "gaps")
    return [m for _, m in rows]


def auprc_sel(ms):
    """The warm-start epoch. train_phase2.py:186 writes phase2_fold{k}.pt only
    when the PRIMARY (val AUPRC) score improves, and train_phase3.py:129 loads
    exactly that file -- so the inherited budget is Phase2's AUPRC-selected
    epoch under EVERY rule, never the rule currently under discussion."""
    return argmax(ms, RULES["auprc"])


def argmax(ms, key, hi=None):
    sub = ms if hi is None else ms[:hi + 1]
    best, bi = -float("inf"), -1
    for i, m in enumerate(sub):
        v = key(m)
        if v > best:
            best, bi = v, i
    return bi


T = {r: [trace(r, k) for k in range(5)] for r in RUNS}
out.write("trace lengths: %s\n\n"
          % {r: [len(x) for x in T[r]] for r in RUNS})

for rule, key in RULES.items():
    out.write("=" * 78 + "\n")
    out.write("RULE = %s   (val metrics, per fold, same KFold split)\n" % rule)
    out.write("=" * 78 + "\n")
    hdr = ("fold  P2sel  P3sel  match | P2 r@sel  P3 r@sel   unmatch |"
           "  P2 r@match   matched |  P2 win-sel  P2 r@win   window\n")
    for other in ("phase3", "norouting"):
        out.write("\n-- %s vs phase2 --\n%s" % (other, hdr))
        acc = {"unmatch": [], "matched": [], "window": [], "same": 0}
        for k in range(5):
            m2, mo = T["phase2"][k], T[other][k]
            s2, so = argmax(m2, key), argmax(mo, key)
            match = auprc_sel(m2) + so   # inherited budget is always the AUPRC one
            if match >= len(m2):
                out.write("%4d  matched epoch %d exceeds trace (%d) -- skip\n"
                          % (k, match, len(m2)))
                continue
            w2 = argmax(m2, key, hi=match)
            r2s = m2[s2]["pearson_r"]
            ros = mo[so]["pearson_r"]
            r2m = m2[match]["pearson_r"]
            r2w = m2[w2]["pearson_r"]
            acc["unmatch"].append(ros - r2s)
            acc["matched"].append(ros - r2m)
            acc["window"].append(ros - r2w)
            acc["same"] += int(w2 == s2)
            out.write("%4d  %5d  %5d  %5d | %8.4f  %8.4f  %+8.4f |"
                      "  %10.4f  %+8.4f |  %10d  %8.4f  %+8.4f\n"
                      % (k, s2, so, match, r2s, ros, ros - r2s,
                         r2m, ros - r2m, w2, r2w, ros - r2w))
        n = len(acc["unmatch"])
        if n:
            out.write("MEAN over %d folds       %s unmatched %+.4f |"
                      "              matched %+.4f |"
                      "                        window %+.4f\n"
                      % (n, " " * 18,
                         sum(acc["unmatch"]) / n,
                         sum(acc["matched"]) / n,
                         sum(acc["window"]) / n))
            out.write("   Phase2's global argmax lies inside the matched window"
                      " in %d/%d folds\n" % (acc["same"], n))
    out.write("\n")

# The asymmetry claim: how much bigger is the cumulative budget of the warm-
# started model than Phase2's, under each rule?
out.write("=" * 78 + "\n")
out.write("BUDGET ASYMMETRY BY RULE  (epochs baked into the evaluated weights)\n")
out.write("=" * 78 + "\n")
out.write("%-10s %-10s %-26s %-26s %s\n"
          % ("rule", "model", "Phase2 budget (own sel)",
             "warm model budget (P2+own)", "ratio of means"))
for rule, key in RULES.items():
    s2 = [argmax(T["phase2"][k], key) for k in range(5)]
    base = [auprc_sel(T["phase2"][k]) for k in range(5)]
    for other in ("phase3", "norouting"):
        so = [argmax(T[other][k], key) for k in range(5)]
        cum = [base[k] + so[k] for k in range(5)]
        m2, mc = sum(s2) / 5.0, sum(cum) / 5.0
        out.write("%-10s %-10s %-26s %-26s %.2fx\n"
                  % (rule, other,
                     "%s (mean %.0f)" % (s2, m2),
                     "%s (mean %.0f)" % (cum, mc),
                     mc / m2 if m2 else float("inf")))
