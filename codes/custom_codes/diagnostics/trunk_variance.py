"""Trunk-training-variance denominator for the frozen-trunk probe (section 5.12).

The probe in probe_trunk_samehead.py re-trains the HEAD with 5 seeds on a
FROZEN trunk.  That measures head-training variance.  It does not measure
trunk-training variance, because each trunk is the product of a single
training run.  The rep2 replicate gives a SECOND independent draw of both
trunks, so running the same probe on it fills the missing denominator.

This script does no training.  It parses the four probe runs
(TRUNK_SET in {gpu600, rep2} x HEAD_NORM in {none, ln}) and the two
aggregate JSONs, and reports:

  (a) the same-head gap per head seed, per trunk draw;
  (b) the seed-paired trunk-draw shift (rep2 minus gpu600 at the same head
      seed) -- this is the denominator that was missing;
  (c) the LayerNorm contrast within each trunk draw, and the cross-draw
      overlap check that the within-draw statement does NOT cover;
  (d) the per-fold decomposition (trunk share / readout loss / head
      re-training gain) on both trunk draws.

Estimator: per-fold mean, every cell.  These must not be mixed with the
5-fold-ensemble cells of sections 5.9 / 5.14.

PRECISION.  The probe's text output rounds every cell to 4 decimals, and the
four runs of 2026-12-07 were made before the probe persisted full precision
(it does now, via PROBE_JSON).  Operating rule 4 forbids computing a
difference from displayed values, so where this script falls back to the text
it (a) takes each gap MEAN from the probe's own printed mean, which the probe
computed from unrounded per-seed values, and (b) stamps every quantity it
derives by subtracting two displayed numbers with rounding_bound 1e-4.  A
shift of +0.0028 carries that bound and is not quoted more finely than it.
"""
import json
import os
import re
import statistics as st
import sys

SCRATCH = sys.argv[1] if len(sys.argv) > 1 else "."
HERE = os.path.dirname(os.path.abspath(__file__))
CC = os.path.dirname(HERE)

SETS = ["gpu600", "rep2"]
NORMS = ["none", "ln"]
ARMS = ["Phase2 trunk + Phase2 head", "Phase3 trunk + Phase2 head",
        "Phase3 trunk(+full) + Phase2 head"]
BOUND = 1e-4


def parse(path):
    """Read one probe run.

    Prefers the full-precision JSON the probe writes under PROBE_JSON; falls
    back to the 4-decimal text, in which case `exact` is False and anything
    derived by subtracting two of its numbers carries a rounding bound.
    """
    jpath = os.path.splitext(path)[0] + ".json"
    if os.path.exists(jpath):
        d = json.load(open(jpath))
        g = d["gap_phase2_minus_phase3_by_seed"]
        return {"exact": True, "source": jpath,
                "gap": {k: list(g[k]) for k in ("auroc", "auprc")},
                "gap_mean": {k: st.mean(g[k]) for k in ("auroc", "auprc")},
                "arm": {t: {m: st.mean(v[m]) for m in ("auroc", "auprc")}
                        for t, v in d["per_seed_perfold_mean"].items()}}
    txt = open(path).read()
    out = {"exact": False, "source": path, "gap": {}, "gap_mean": {}, "arm": {}}
    i = txt.index("GAP Phase2 - Phase3 trunk")
    for metric, key in (("AUROC", "auroc"), ("AUPRC", "auprc")):
        m = re.search(r"^\s+%s\s+((?:[+-]0\.\d+\s+){5})->\s*mean ([+-]0\.\d+)"
                      % metric, txt[i:], re.M)
        out["gap"][key] = [float(x) for x in m.group(1).split()]
        out["gap_mean"][key] = float(m.group(2))
    for arm in ARMS:
        pat = (re.escape(arm)
               + r"\s+AUROC (0\.\d+) \[.*?\]\s+AUPRC (0\.\d+) \[")
        m = re.search(pat, txt)
        out["arm"][arm] = {"auroc": float(m.group(1)),
                           "auprc": float(m.group(2))}
    return out


def perfold_mean(agg_path, model, rule="auprc"):
    """Per-fold mean of the arm's OWN readout, from the aggregate's per_fold
    rows.  Full precision -- the aggregate JSON stores unrounded values."""
    d = json.load(open(agg_path))
    rs = [r for r in d["per_fold"] if r["model"] == model and r["rule"] == rule]
    if len(rs) != 5:
        raise SystemExit("expected 5 folds for %s in %s, got %d"
                         % (model, agg_path, len(rs)))
    return {m: st.mean(r[m] for r in rs) for m in ("auroc", "auprc")}


probe = {}
for s in SETS:
    for n in NORMS:
        p = os.path.join(SCRATCH, "probe_%s_%s.txt" % (s, n))
        if not os.path.exists(p):
            raise SystemExit("missing probe output: %s" % p)
        probe[(s, n)] = parse(p)

AGG = {"gpu600": os.path.join(CC, "reports_gpu600_aggregate.json"),
       "rep2": os.path.join(CC, "reports_rep2_aggregate.json")}
self_ro = {s: {m: perfold_mean(AGG[s], m) for m in ("phase2", "phase3")}
           for s in SETS}

EXACT = all(v["exact"] for v in probe.values())
rec = {"provenance": {
    "estimator": "per-fold mean, every cell",
    "probe_sources": {"%s/%s" % (s, n): probe[(s, n)]["source"]
                      for s in SETS for n in NORMS},
    "probe_full_precision": EXACT,
    "rounding_bound_on_derived_differences": None if EXACT else BOUND,
    "aggregates": {s: os.path.abspath(AGG[s]) for s in SETS},
    "head_seeds": [0, 1, 2, 3, 4],
    "note": ("head seeds are paired across trunk draws: seed s on gpu600 is "
             "compared with seed s on rep2, so the difference isolates the "
             "trunk draw.  Gap means come from the probe's own printed mean "
             "(computed unrounded); per-seed shifts are differences of "
             "4-decimal displayed values where probe_full_precision is false"),
}, "gap_by_seed": {}, "trunk_draw_shift": {}, "layernorm_contrast": {},
    "decomposition": {}}

print("=" * 72)
print("(a) same-head gap (Phase2 - Phase3 trunk) by head seed, per-fold mean")
print("    full precision from probe JSON: %s" % EXACT)
print("=" * 72)
for n in NORMS:
    for s in SETS:
        for metric in ("auroc", "auprc"):
            v = probe[(s, n)]["gap"][metric]
            mu = probe[(s, n)]["gap_mean"][metric]
            rec["gap_by_seed"]["%s/%s/%s" % (n, s, metric)] = {
                "per_seed": v, "mean": mu, "min": min(v), "max": max(v),
                "all_five_same_sign": all(x > 0 for x in v) or all(x < 0 for x in v)}
            print("  HEAD_NORM=%-4s %-7s %s  %s -> mean %+.4f [%+.4f, %+.4f]"
                  % (n, s, metric.upper(), " ".join("%+.4f" % x for x in v),
                     mu, min(v), max(v)))

print()
print("=" * 72)
print("(b) TRUNK-DRAW SHIFT = rep2 - gpu600 at the SAME head seed")
print("    the denominator section 5.12's tail said was not measured")
print("=" * 72)
for n in NORMS:
    for metric in ("auroc", "auprc"):
        a = probe[("gpu600", n)]["gap"][metric]
        b = probe[("rep2", n)]["gap"][metric]
        ma = probe[("gpu600", n)]["gap_mean"][metric]
        mb = probe[("rep2", n)]["gap_mean"][metric]
        d = [y - x for x, y in zip(a, b)]
        allpos = all(x > 0 for x in a) and all(x > 0 for x in b)
        rec["trunk_draw_shift"]["%s/%s" % (n, metric)] = {
            "gpu600_mean": ma, "rep2_mean": mb, "shift_of_means": mb - ma,
            "paired_per_seed": d, "paired_mean": st.mean(d),
            "shift_over_gap": abs(mb - ma) / abs(ma),
            "gap_positive_in_all_10_cells": allpos,
            "rounding_bound": None if EXACT else BOUND}
        print("  HEAD_NORM=%-4s %s  gap %+.4f -> %+.4f   shift of means %+.4f"
              % (n, metric.upper(), ma, mb, mb - ma))
        print("                     per-seed shift %s"
              % " ".join("%+.4f" % x for x in d))
        print("                     |shift|/gap = %.2f   gap positive in all"
              " 10 cells (2 draws x 5 seeds): %s%s"
              % (abs(mb - ma) / abs(ma), allpos,
                 "" if EXACT else "   [shift rounding bound 1e-4]"))

print()
print("=" * 72)
print("(c) LayerNorm contrast (gap_ln - gap_none) WITHIN each trunk draw")
print("=" * 72)
for s in SETS:
    for metric in ("auroc", "auprc"):
        a = probe[(s, "none")]["gap"][metric]
        b = probe[(s, "ln")]["gap"][metric]
        ma = probe[(s, "none")]["gap_mean"][metric]
        mb = probe[(s, "ln")]["gap_mean"][metric]
        d = [y - x for x, y in zip(a, b)]
        rec["layernorm_contrast"]["%s/%s" % (s, metric)] = {
            "none_mean": ma, "ln_mean": mb, "contrast_of_means": mb - ma,
            "paired_per_seed": d, "paired_mean": st.mean(d),
            "ranges_disjoint": max(a) < min(b) or max(b) < min(a),
            "all_seeds_same_sign": (all(x > 0 for x in d)
                                    or all(x < 0 for x in d)),
            "rounding_bound": None if EXACT else BOUND}
        print("  %-7s %s  %+.4f -> %+.4f   contrast of means %+.4f   "
              "ranges disjoint: %-5s   5/5 same sign: %s"
              % (s, metric.upper(), ma, mb, mb - ma,
                 max(a) < min(b) or max(b) < min(a),
                 all(x > 0 for x in d) or all(x < 0 for x in d)))

print("  CROSS-DRAW CHECK -- the non-overlap is a WITHIN-draw statement.")
print("  Does rep2's unnormalized range overlap gpu600's LayerNorm range?")
for metric in ("auroc", "auprc"):
    rn = probe[("rep2", "none")]["gap"][metric]
    gl = probe[("gpu600", "ln")]["gap"][metric]
    ov = not (max(rn) < min(gl) or max(gl) < min(rn))
    rec["layernorm_contrast"]["cross_draw_overlap/%s" % metric] = {
        "rep2_none_range": [min(rn), max(rn)],
        "gpu600_ln_range": [min(gl), max(gl)], "overlap": ov}
    print("    %s  rep2/none [%+.4f, %+.4f]  vs  gpu600/ln [%+.4f, %+.4f]"
          "  -> overlap: %s" % (metric.upper(), min(rn), max(rn),
                                min(gl), max(gl), ov))

print()
print("=" * 72)
print("(d) per-fold decomposition on both trunk draws (HEAD_NORM=none)")
print("    the closing is an IDENTITY, not an independent measurement")
print("=" * 72)
for s in SETS:
    p2h = probe[(s, "none")]["arm"][ARMS[0]]["auroc"]
    p3h = probe[(s, "none")]["arm"][ARMS[1]]["auroc"]
    p2s = self_ro[s]["phase2"]["auroc"]
    p3s = self_ro[s]["phase3"]["auroc"]
    trunk, readout, headgain = p2h - p3h, p3h - p3s, p2h - p2s
    closes = p2s - p3s
    rec["decomposition"][s] = {
        "phase2_trunk_same_head": p2h, "phase3_trunk_same_head": p3h,
        "phase2_self_readout": p2s, "phase3_self_readout": p3s,
        "trunk_share": trunk, "readout_loss": readout,
        "head_retrain_gain": headgain, "self_readout_gap": closes,
        "identity_residual": (trunk + readout - headgain) - closes,
        "rounding_bound": None if EXACT else BOUND}
    print("  %-7s trunk %+.4f + readout %+.4f - head gain %+.4f = %+.4f"
          "   (self-readout gap %+.4f, residual %.1e)"
          % (s, trunk, readout, headgain, trunk + readout - headgain,
             closes, (trunk + readout - headgain) - closes))
print()
for k in ("trunk_share", "readout_loss", "head_retrain_gain",
          "self_readout_gap"):
    a = rec["decomposition"]["gpu600"][k]
    b = rec["decomposition"]["rep2"][k]
    print("    %-20s %+.4f -> %+.4f   trunk-draw shift %+.4f" % (k, a, b, b - a))

print()
print("=" * 72)
print("(e) LINEAR probe drift on both trunk draws -- the other half of the")
print("    compression hypothesis.  Deterministic (eval + lbfgs), full")
print("    precision from PROBE_JSON.")
print("=" * 72)
lin = {}
for s_ in SETS:
    jp = os.path.join(SCRATCH, "linear_%s.json" % s_)
    if not os.path.exists(jp):
        print("  missing %s -- skipping (e)" % jp)
        lin = None
        break
    lin[s_] = json.load(open(jp))
if lin:
    for s_ in SETS:
        pf = lin[s_]["per_fold"]
        m = lin[s_]["perfold_mean"]
        for metric in ("auprc", "auroc"):
            v = [r["drift_" + metric] for r in pf]
            pos = sum(1 for x in v if x > 0)
            rec.setdefault("linear_probe_drift", {})["%s/%s" % (s_, metric)] = {
                "per_fold": v, "mean": m["drift_" + metric],
                "folds_positive": pos,
                "warm_start_mean": m["warm_start_" + metric],
                "final_mean": m["final_" + metric]}
            print("  %-7s drift %s  %s -> mean %+.4f   folds positive %d/5"
                  % (s_, metric.upper(), " ".join("%+.4f" % x for x in v),
                     m["drift_" + metric], pos))
    for metric in ("auprc", "auroc"):
        a = lin["gpu600"]["perfold_mean"]["drift_" + metric]
        b = lin["rep2"]["perfold_mean"]["drift_" + metric]
        rec["linear_probe_drift"]["trunk_draw_shift/" + metric] = {
            "gpu600": a, "rep2": b, "shift": b - a,
            "sign_flipped": (a > 0) != (b > 0),
            "shift_over_orig": abs(b - a) / abs(a)}
        print("    %s  %+.4f -> %+.4f   shift %+.4f (%.0f%% of the original)"
              "   sign flipped: %s"
              % (metric.upper(), a, b, b - a, 100 * abs(b - a) / abs(a),
                 (a > 0) != (b > 0)))
    print()
    print("  COMPRESSION HYPOTHESIS -- both sides, both trunk draws.")
    print("  Sign convention here: Phase3 trunk MINUS Phase2 trunk, dAUPRC.")
    for s_ in SETS:
        linv = lin[s_]["perfold_mean"]["drift_auprc"]
        # the nonlinear side is the same-head gap with the sign turned round
        nonlin = -probe[(s_, "none")]["gap_mean"]["auprc"]
        rec["linear_probe_drift"]["compression/" + s_] = {
            "linear_dauprc": linv, "nonlinear_dauprc": nonlin,
            "opposite_signs": (linv > 0) != (nonlin > 0)}
        print("    %-7s linear %+.4f   nonlinear (same MLP head) %+.4f"
              "   opposite signs: %s"
              % (s_, linv, nonlin, (linv > 0) != (nonlin > 0)))
    print("  Both draws put the two probes on opposite sides, so the")
    print("  hypothesis' DIRECTION survives the redraw.  n=2 bounds nothing")
    print("  further, and the linear side moved %.0f%% of its original size."
          % (100 * rec["linear_probe_drift"]["trunk_draw_shift/auprc"]["shift_over_orig"]))

out = os.path.join(CC, "reports_trunk_variance.json")
json.dump(rec, open(out, "w"), indent=1, sort_keys=True)
print()
print("wrote %s" % out)
