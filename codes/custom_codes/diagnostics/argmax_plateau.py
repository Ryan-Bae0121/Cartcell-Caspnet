"""How much information is in the val-AUPRC argmax position? (5.13 / 5.14)

The fold-0 replicate moved no-routing's selected epoch 499 -> 142 while test r
moved 0.0107 and test AUPRC 0.0096. That is a stronger statement than "the
argmax carries little information": it suggests near-equal spikes are scattered
across the whole run and which one wins is close to a coin flip.

If that is so, one claim in 5.13 loses its footing. 5.13 argued the budget
confound and the selection penalty are the same confound under the primary
rule BECAUSE Phase2's global AUPRC argmax falls inside the budget-matched
window in 5/5 folds. That 5/5 was computed from ONE draw of both models'
argmax positions. If the argmax jumps hundreds of epochs on a rerun, 5/5 is an
observed arrangement, not a structural fact.

Two things are measured here, from traces already on disk:

  (A) the near-tie set. For eps in {0.002, 0.005, 0.01}: how many epochs score
      within eps of the max, and where they sit. A set that is large and spread
      over the whole run means the argmax position is close to uninformative.

  (B) the fragility of 5.13's "5/5 inside the window". Holding the window from
      the original draw FIXED, what fraction of Phase2's own near-tie set lies
      inside it? That is the rough chance the 5/5 survives a rerun, if a rerun
      amounts to redrawing the argmax from among the near-ties.

(B) holds the window fixed on purpose. The window's upper end is itself
phase2_auprc_argmax + other_argmax, so letting both move makes the question
circular. Fixed-window is the conservative, interpretable version: it asks only
"would Phase2's pick still land inside the window we used?"

  python diagnostics/argmax_plateau.py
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
    "phase3_rep1": ("reports_phase3_rep1", "phase3"),
    "norouting_rep1": ("reports_norouting_rep1", "phase3"),
}
EPS = (0.002, 0.005, 0.01)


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
    return [m for _, m in rows]


def near(v, eps):
    m = max(v)
    return [i for i, x in enumerate(v) if x >= m - eps]


out.write("= (A) near-tie set of the val-AUPRC argmax =\n\n")
out.write("'thirds' = how many near-ties fall in epochs [0,n/3) / [n/3,2n/3) "
          "/ [2n/3,n)\n\n")
out.write("%-16s %4s %6s %7s  %s\n"
          % ("run", "fold", "argmax", "max", "  ".join(
              "eps=%.3f: count  span      thirds" % e for e in EPS)))

plateau = {}
for run in RUNS:
    folds = [0] if run.endswith("_rep1") else range(5)
    for k in folds:
        v = [m["auprc"] for m in trace(run, k)]
        n = len(v)
        row = "%-16s %4d %6d %7.4f  " % (run, k, v.index(max(v)), max(v))
        for e in EPS:
            s = near(v, e)
            t = [sum(1 for i in s if i < n // 3),
                 sum(1 for i in s if n // 3 <= i < 2 * n // 3),
                 sum(1 for i in s if i >= 2 * n // 3)]
            row += "%5d  %4d-%-4d %2d/%2d/%-2d   " % (
                len(s), min(s), max(s), t[0], t[1], t[2])
            plateau.setdefault((run, k), {})[e] = s
        out.write(row + "\n")

out.write("\n\n= (B) would 5.13's \"Phase2 argmax inside the matched window\" "
          "survive a rerun? =\n\n")
out.write("window = phase2's AUPRC argmax + the other model's argmax under the "
          "rule,\nfrom the ORIGINAL draw, held fixed. See the module docstring "
          "for why.\n\n")

RULES = {"auprc": lambda m: m["auprc"], "rmax": lambda m: m["pearson_r"]}
T = {r: [trace(r, k) for k in range(5)] for r in
     ("phase2", "phase3", "norouting")}


def argmax(ms, key, hi=None):
    sub = ms if hi is None else ms[:hi + 1]
    return max(range(len(sub)), key=lambda i: key(sub[i]))


for rule, key in RULES.items():
    for other in ("phase3", "norouting"):
        out.write("-- rule=%s, %s vs phase2 --\n" % (rule, other))
        out.write("%4s %8s %8s %8s | %s\n"
                  % ("fold", "p2 sel", "oth sel", "window",
                     "  ".join("eps=%.3f: in/all" % e for e in EPS)))
        tot = {e: [0, 0] for e in EPS}
        for k in range(5):
            m2, mo = T["phase2"][k], T[other][k]
            s2 = argmax(m2, key)
            so = argmax(mo, key)
            win = argmax(m2, RULES["auprc"]) + so
            line = "%4d %8d %8d %8d | " % (k, s2, so, win)
            for e in EPS:
                s = plateau[("phase2", k)][e] if rule == "auprc" else None
                if s is None:
                    v = [key(m) for m in m2]
                    mx = max(v)
                    s = [i for i, x in enumerate(v) if x >= mx - e]
                inside = sum(1 for i in s if i <= win)
                tot[e][0] += inside
                tot[e][1] += len(s)
                line += "%6d/%-6d " % (inside, len(s))
            out.write(line + "\n")
        out.write("%4s %8s %8s %8s | " % ("ALL", "", "", ""))
        for e in EPS:
            a, b = tot[e]
            out.write("%6d/%-6d " % (a, b))
        out.write("\n   near-ties inside the window: %s\n\n"
                  % "  ".join("eps=%.3f %.0f%%" % (e, 100.0 * tot[e][0] / tot[e][1])
                              for e in EPS))

out.write("\n= (C) does one run's near-tie set predict the other run's "
          "argmax? =\n\n")
out.write("(B) is only meaningful if a rerun redraws its argmax from roughly "
          "the same\nnear-tie set. The fold-0 replicates are the only direct "
          "test of that premise.\n\n")
for a, b in (("phase3", "phase3_rep1"), ("norouting", "norouting_rep1")):
    va = [m["auprc"] for m in trace(a, 0)]
    vb = [m["auprc"] for m in trace(b, 0)]
    ia, ib = va.index(max(va)), vb.index(max(vb))
    out.write("%s fold 0: argmax %d (orig) vs %d (replicate)\n" % (a, ia, ib))
    for e in EPS:
        sa, sb = near(va, e), near(vb, e)
        out.write("  eps=%.3f  replicate's argmax in orig's near-ties: %-5s |"
                  "  orig's argmax in replicate's near-ties: %-5s |"
                  "  overlap %d of %d/%d\n"
                  % (e, ib in sa, ia in sb,
                     len(set(sa) & set(sb)), len(sa), len(sb)))
    out.write("  orig score at the replicate's epoch %d: %.4f (orig max %.4f,"
              " gap %.4f)\n" % (ib, va[ib], max(va), max(va) - va[ib]))
    out.write("  replicate score at the orig's epoch %d: %.4f (rep max %.4f,"
              " gap %.4f)\n\n" % (ia, vb[ia], max(vb), max(vb) - vb[ia]))

out.write("= (D) the AUPRC-rule window inclusion is an IDENTITY, not a "
          "measurement =\n\n")
out.write("window = auprc_argmax(phase2) + argmax(other) and argmax(other) "
          ">= 0, so\nphase2's AUPRC argmax is <= window for every fold by "
          "construction. Under the\nPRIMARY rule 5.13's \"5/5 folds\" cannot "
          "come out any other way. Checking:\n\n")
for other in ("phase3", "norouting"):
    for k in range(5):
        a2 = argmax(T["phase2"][k], RULES["auprc"])
        so = argmax(T[other][k], RULES["auprc"])
        out.write("  %-10s fold %d: phase2 argmax %3d <= window %3d = %3d + "
                  "%3d  -> %s\n"
                  % (other, k, a2, a2 + so, a2, so, a2 <= a2 + so))
out.write("\nUnder the rmax rule it is NOT an identity: the window is still "
          "built from\nphase2's AUPRC argmax, while the pick is phase2's r "
          "argmax, which can sit\nbeyond it. Fold 2 is the case where it does "
          "-- see (B).\n")
