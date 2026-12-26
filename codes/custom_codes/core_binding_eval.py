"""Task B-1: our models' binding-core picks against the labelled 36 rows.

This is the piece that was missing. DeepMHCII scores its own core prediction
with ``--mode binding`` and got 29 of 36; nothing extracted a core from our
side, so the paired test section 5.5 specifies could not run.

Where our core comes from
-------------------------
``CoreRegister`` emits ``pos_prob``, a softmax over T = 17 tensor positions
(25-mer tensor, 9-mer window). The predicted core is the argmax of the
distribution **averaged across the fold checkpoints**, which is what
register_shift.predict_variants does and therefore what the 3.13-3.23x figures
in section 4 already mean. The same convention is kept here deliberately: a
second definition of "the core our model picks" would make this table
incomparable with those.

For a plain peptide there is no shift and no flank, so the tensor position IS
the peptide-relative position, and the 9-mer is ``peptide[t:t+9]`` when
``t + 9 <= len(peptide)``. A model is free to point past the peptide's end --
it did in 27 of 300 reference cases in section 4 -- and such a pick is scored
as a miss, not dropped.

Matching is on the 9-mer STRING
-------------------------------
Not on the index, because a 9-mer can repeat inside one peptide. That is also
why both chance levels are enumerated rather than taken as 1/n:

  A  uniform over the model's actual output space, t in 0..16.
  B  uniform over the valid anchor windows only, r in 0..L-9, which credits
     the model for locating the peptide and asks only about register.

Same A/B as core_baseline.py, for the same reason.

Statistics
----------
``--their-cores`` takes a TSV of ``pdb <tab> predicted_core`` from DeepMHCII's
binding mode and runs **McNemar** on the paired disagreements -- the right test
when both arms see the same 36 rows, and much stronger here than comparing two
independent proportions. Without that file only our own arms are compared,
pairwise, the same way.

Power, stated before any number is read: at n = 36 a proportion's 95% CI is
roughly +/-16 points. This can refute a claim that allele-conditioned core
selection is essential; it cannot establish a small advantage. 27 of the 51
rows are DRB1, so only pooled figures are reported.

Usage
-----
    python -I core_binding_eval.py --binding ../../../DeepMHCII/data/binding.txt
    python -I core_binding_eval.py --binding <path> --their-cores deepmhcii_cores.tsv

Needs the fold checkpoints, so it runs on the machine that holds
``reports_*_gpu600/checkpoints/``.
"""

import argparse
import json
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import deepmhcii_binding_check as bc  # noqa: E402
from register_shift import encode_pep_at, load_models  # noqa: E402
from seq_encoding import PSEUDO_LEN, simple_blosum10_encode  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEVICE = torch.device(os.environ.get("DEVICE") or
                      ("cuda" if torch.cuda.is_available() else "cpu"))
T = 17          # tensor positions, matches core_idx_tensor range 0..16
CORE_LEN = 9

# arm -> (config, checkpoint dir). Same gpu600 run the headline table uses.
ARMS = {
    "phase2":    ("config/phase2_gpu600.json",    "reports_phase2_gpu600"),
    "phase3":    ("config/phase3_gpu600.json",    "reports_phase3_gpu600"),
    "norouting": ("config/norouting_gpu600.json", "reports_phase3_norouting_gpu600"),
}


def _resolve(p):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(HERE, p))


def build_for(arm):
    """phase2 checkpoints need the phase2 builder, the other two phase3's.

    load_models() wants the factory itself, not a built model, so this returns
    the function -- the same two modules aggregate_gpu600._build picks between.
    """
    if arm == "phase2":
        from models.phase2 import build_from_config
    else:
        from models.phase3 import build_from_config
    return build_from_config


@torch.no_grad()
def predict_cores(models, rows, pseudo_seq, batch_size=64):
    """Argmax of the fold-averaged pos_prob, as register_shift does it."""
    peps = [r["peptide"] for r in rows]
    mhcs = [r["our_allele"] for r in rows]
    idx = np.zeros(len(rows), dtype=int)
    conf = np.zeros(len(rows))

    cache = {}
    for start in range(0, len(rows), batch_size):
        sl = slice(start, start + batch_size)
        pep = torch.stack([encode_pep_at(s, 0) for s in peps[sl]]).to(DEVICE)
        mhc_t = []
        for h in mhcs[sl]:
            if h not in cache:
                cache[h] = simple_blosum10_encode(pseudo_seq[h], PSEUDO_LEN)[0]
            mhc_t.append(cache[h])
        mhc = torch.stack(mhc_t).to(DEVICE)

        pos_acc = None
        for m in models:
            out = m(pep, mhc)          # phase3 returns extra coupling tensors
            pp = out[2].cpu().numpy()
            pos_acc = pp if pos_acc is None else pos_acc + pp
        pos_mean = pos_acc / len(models)
        idx[sl] = pos_mean.argmax(axis=1)
        conf[sl] = pos_mean.max(axis=1)
    return idx, conf


def core_at(peptide, t):
    """The 9-mer at tensor position t, or '' when it runs past the peptide."""
    return peptide[t:t + CORE_LEN] if t + CORE_LEN <= len(peptide) else ""


def chance_levels(peptide, label):
    """Enumerated P(hit the label as a string), over space A and space B."""
    hits_a = sum(core_at(peptide, t) == label for t in range(T))
    n_b = len(peptide) - CORE_LEN + 1
    hits_b = sum(peptide[r:r + CORE_LEN] == label for r in range(max(n_b, 0)))
    return hits_a / T, (hits_b / n_b if n_b > 0 else 0.0)


def offset_error(peptide, label, t):
    """Distance to the NEAREST occurrence of the label; None if it is absent."""
    starts = [r for r in range(len(peptide) - CORE_LEN + 1)
              if peptide[r:r + CORE_LEN] == label]
    return min(abs(t - r) for r in starts) if starts else None


def mcnemar(a_hit, b_hit):
    """Exact two-sided binomial McNemar on the discordant pairs."""
    from scipy.stats import binomtest
    b = int(sum(x and not y for x, y in zip(a_hit, b_hit)))   # a right, b wrong
    c = int(sum(y and not x for x, y in zip(a_hit, b_hit)))
    n = b + c
    p = float(binomtest(b, n, 0.5).pvalue) if n else None
    return {"a_only": b, "b_only": c, "discordant": n, "p": p}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--binding", required=True,
                    help="path to the clone's data/binding.txt")
    ap.add_argument("--their-cores",
                    help="TSV 'pdb<TAB>core' from DeepMHCII's binding mode, "
                         "for the paired test")
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--out", default="reports_core_binding_eval.json")
    args = ap.parse_args()

    # ---------------------------------------------------- the 36 rows
    df = bc.read_binding(args.binding)
    pseudo = pd.read_csv(bc.PSEUDO_CSV)
    ours = set(pseudo["allele_key"])
    pseudo_seq = dict(zip(pseudo["allele_key"], pseudo["pseudo_sequence"]))
    df["our_allele"] = df["mhc"].map(bc.convert_allele)
    df["len"] = df["peptide"].str.len()
    df["has_X"] = df["peptide"].str.contains("X")
    evaluable, _reasons = bc.classify(df, ours)
    rows = df[df["pdb"].isin(evaluable)].to_dict("records")
    if not rows:
        raise SystemExit("no evaluable rows -- is --binding pointing at the clone?")

    # Exposure, by the same rule as the check script.
    tr = pd.read_csv(bc.TRAIN_TSV, sep="\t")
    te = pd.read_csv(bc.TEST_TSV, sep="\t")
    tr_pairs = set(zip(tr["HLA"], tr["peptide"]))
    te_pairs = set(zip(te["HLA"], te["peptide"]))
    for r in rows:
        key = (r["our_allele"], r["peptide"])
        r["exposure"] = ("train" if key in tr_pairs else
                         "test" if key in te_pairs else "unseen")

    print(f"rows {len(df)} | evaluable {len(rows)} | device {DEVICE}")
    print(f"exposure: " + " ".join(
        f"{k} {sum(r['exposure'] == k for r in rows)}"
        for k in ("train", "test", "unseen")))

    # Chance is a property of the row, not of the model.
    for r in rows:
        r["chance_a"], r["chance_b"] = chance_levels(r["peptide"], r["core"])
        r["label_absent"] = (r["core"] not in r["peptide"])
    absent = [r["pdb"] for r in rows if r["label_absent"]]
    if absent:
        print(f"  note: label core is not a substring of the peptide in "
              f"{len(absent)} row(s): {' '.join(absent)} -- scored as "
              f"unreachable, chance 0")
    print(f"  mean chance  A {np.mean([r['chance_a'] for r in rows]):.4f}"
          f"   B {np.mean([r['chance_b'] for r in rows]):.4f}")

    # ---------------------------------------------------- our arms
    per_arm, hits = {}, {}
    for arm in args.arms:
        cfg_path, out_dir = ARMS[arm]
        cfg = json.load(open(_resolve(cfg_path)))
        ckpt_dir = os.path.join(_resolve(out_dir), "checkpoints")
        if not os.path.isdir(ckpt_dir):
            print(f"  SKIP {arm}: no {ckpt_dir}")
            continue
        models, paths = load_models(ckpt_dir, cfg, build=build_for(arm))
        idx, conf = predict_cores(models, rows, pseudo_seq)

        recs = []
        for r, t, c in zip(rows, idx, conf):
            pred = core_at(r["peptide"], int(t))
            recs.append({
                "pdb": r["pdb"], "allele": r["our_allele"],
                "exposure": r["exposure"], "label": r["core"],
                "pred_core": pred, "core_idx_tensor": int(t),
                "outside_peptide": pred == "",
                "hit": bool(pred == r["core"] and pred != ""),
                "offset_error": offset_error(r["peptide"], r["core"], int(t)),
                "conf": float(c),
            })
        per_arm[arm] = recs
        hits[arm] = [x["hit"] for x in recs]
        n = len(recs)
        k = sum(hits[arm])
        off = [x["offset_error"] for x in recs if x["offset_error"] is not None]
        print(f"  {arm:10s} folds {len(paths)}  exact {k}/{n} = {k / n:.3f}"
              f"   median |offset| {np.median(off):.1f}"
              f"   outside {sum(x['outside_peptide'] for x in recs)}")

    # ---------------------------------------------------- theirs
    if args.their_cores:
        theirs = {}
        with open(_resolve(args.their_cores), encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                f = line.split()
                if len(f) < 2:
                    raise SystemExit(f"--their-cores: want 'pdb core', got {line!r}")
                theirs[f[0]] = f[1]
        missing = [r["pdb"] for r in rows if r["pdb"] not in theirs]
        if missing:
            raise SystemExit("--their-cores is missing %d of the evaluable rows "
                             "(%s); a paired test needs all of them"
                             % (len(missing), " ".join(missing)))
        recs = [{"pdb": r["pdb"], "exposure": r["exposure"], "label": r["core"],
                 "pred_core": theirs[r["pdb"]],
                 "hit": bool(theirs[r["pdb"]] == r["core"])} for r in rows]
        per_arm["deepmhcii"] = recs
        hits["deepmhcii"] = [x["hit"] for x in recs]
        k = sum(hits["deepmhcii"])
        print(f"  {'deepmhcii':10s} (given)      exact {k}/{len(recs)} = "
              f"{k / len(recs):.3f}")
    else:
        print("  deepmhcii: --their-cores not given, so no paired test. "
              "Binding mode printed 29/36; per-row picks have to be re-emitted "
              "for McNemar.")

    # ---------------------------------------------------- comparisons
    pairs = {}
    for a, b in combinations([k for k in hits], 2):
        pairs[f"{a}-vs-{b}"] = mcnemar(hits[a], hits[b])
    if pairs:
        print("\npaired (McNemar, exact two-sided):")
        for k, v in pairs.items():
            p_txt = "n/a" if v["p"] is None else f"{v['p']:.3f}"
            print(f"  {k:26s} {v['a_only']:2d} / {v['b_only']:2d} "
                  f"discordant {v['discordant']:2d}  p={p_txt}")

    # Exposure split -- free, and section 5.5 asks for it.
    print("\nexact match by exposure:")
    for arm, recs in per_arm.items():
        parts = []
        for e in ("train", "test", "unseen"):
            sub = [x for x in recs if x["exposure"] == e]
            if sub:
                parts.append(f"{e} {sum(x['hit'] for x in sub)}/{len(sub)}")
        print(f"  {arm:12s} " + "  ".join(parts))

    payload = {
        "provenance": {
            "binding_path": args.binding, "n_rows": len(df),
            "n_evaluable": len(rows), "device": str(DEVICE),
            "core_rule": "argmax of fold-averaged pos_prob, tensor coords, "
                         "matched on the 9-mer string",
            "T": T,
            "mean_chance_a": float(np.mean([r["chance_a"] for r in rows])),
            "mean_chance_b": float(np.mean([r["chance_b"] for r in rows])),
            "power_note": "n=36; a proportion's 95% CI is about +/-16 points",
        },
        "per_row": per_arm,
        "paired": pairs,
    }
    with open(_resolve(args.out), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
