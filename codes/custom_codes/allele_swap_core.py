"""Task B-2, our side: does the predicted core move when the allele changes?

Correction this script exists because of
---------------------------------------
``gpu_handoff.md`` section 5.5 and ``ablate_pseudo.py``'s own docstring both say
``pos_prob`` cannot depend on the allele, because ``mhc_vec`` is fused only
after the core is picked -- and both describe the architecture as it was before
``core_conditioning``. ``models/common.py`` now does:

    score = self.score_conv(x).squeeze(1)
    if self.mhc_proj is not None:
        cos = (F.normalize(feat, dim=1) * m.unsqueeze(2)).sum(dim=1)
        score = score + self.cond_gate * cos
    pos_prob = F.softmax(score, dim=1)

The allele enters the score **before** the softmax, so it enters core selection.
CoreRegister's own error message says as much: "the caller must encode the
allele before selecting the core, not after." All three gpu600 configs set
``core_conditioning: true``, so every arm of the headline table is conditioned.

Our shift rate is therefore a measurement, not the 0 that section 5.5 asserts.
Only an arm built with ``mhc_dim=None`` -- no ``cond_gate`` at all -- is 0 by
construction.

What it measures
----------------
For every peptide, the core predicted with its real allele is the reference.
The allele is then swapped for other real alleles and the core re-predicted.
The shift rate is the fraction of swaps whose predicted 9-mer differs from the
reference. No labels are needed, so this runs on all 6,407 test rows rather
than B-1's 36, which is why section 5.5 ranks it above B-1.

Reading it
----------
A large rate means conditioning is doing real work that an allele-blind
register cannot. A rate near zero means the pathway exists and is not used --
the same shape of result as the routing null in section 6, where 88-91% of the
coupling turned out to be a fixed input-independent pattern. Either way the
number is the answer, which is why it is worth running before any comparison to
DeepMHCII.

``cond_gate`` is reported per fold alongside it: it is the scalar the model
learned for how strongly the pocket may move the register, so a near-zero rate
with a non-trivial gate means something other than the gate is flattening the
effect.

The control
-----------
``--zero-gate-control`` re-runs with every ``cond_gate`` forced to 0, which must
give a shift rate of exactly 0. That is not a formality: it proves the measured
movement travels through the conditioning pathway and not through some other
difference in how this script batches or encodes. If it comes back non-zero the
measurement is wrong, not the model.

Usage
-----
    python -I allele_swap_core.py                       # 8 swaps/row, test set
    python -I allele_swap_core.py --n-swaps 0           # every allele, 68x cost
    python -I allele_swap_core.py --zero-gate-control
    python -I allele_swap_core.py --limit 500           # quick shape check

Needs the fold checkpoints, so it runs on the machine that holds
``reports_*_gpu600/checkpoints/``.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core_binding_eval import ARMS, build_for, core_at, _resolve  # noqa: E402
from register_shift import encode_pep_at, load_models  # noqa: E402
from mhc_pseudo import placeholder_pseudo  # noqa: E402
from seq_encoding import PSEUDO_LEN, simple_blosum10_encode  # noqa: E402

DEVICE = torch.device(os.environ.get("DEVICE") or
                      ("cuda" if torch.cuda.is_available() else "cpu"))
T = 17


@torch.no_grad()
def cores_for(models, peptides, alleles, pseudo_seq, batch_size=256):
    """Predicted core index per (peptide, allele), fold-averaged pos_prob argmax."""
    idx = np.zeros(len(peptides), dtype=int)
    cache = {}
    for start in range(0, len(peptides), batch_size):
        sl = slice(start, start + batch_size)
        pep = torch.stack([encode_pep_at(s, 0) for s in peptides[sl]]).to(DEVICE)
        mhc_t = []
        for h in alleles[sl]:
            if h not in cache:
                cache[h] = simple_blosum10_encode(pseudo_seq[h], PSEUDO_LEN)[0]
            mhc_t.append(cache[h])
        mhc = torch.stack(mhc_t).to(DEVICE)
        pos_acc = None
        for m in models:
            pp = m(pep, mhc)[2].cpu().numpy()
            pos_acc = pp if pos_acc is None else pos_acc + pp
        idx[sl] = (pos_acc / len(models)).argmax(axis=1)
    return idx


def build_swaps(peptides, alleles, all_alleles, n_swaps, seed):
    """(peptide, swapped allele) pairs, excluding each row's own allele."""
    rng = np.random.default_rng(seed)
    pep_out, al_out, row_out = [], [], []
    for i, (pep, own) in enumerate(zip(peptides, alleles)):
        others = [a for a in all_alleles if a != own]
        pick = others if n_swaps <= 0 else list(
            rng.choice(others, size=min(n_swaps, len(others)), replace=False))
        for a in pick:
            pep_out.append(pep)
            al_out.append(a)
            row_out.append(i)
    return pep_out, al_out, np.asarray(row_out)


AXES = ("swap", "zero", "permute", "unseen")
# Only these three have a faithful counterpart on the DeepMHCII side: each is a
# real 34-mer over the 20 standard residues, which their ACIDS table encodes the
# same way ours does. "zero" is ours only -- see build_perturbations.
SHARED_AXES = ("swap", "permute", "unseen")


def build_perturbations(axis, peptides, alleles, all_alleles, pseudo_seq,
                        n_draws, seed):
    """Perturbed (peptide, allele-key) pairs for one axis.

    Returns ``(pep, key, row, extra_seq)``. ``key`` indexes a pseudo-sequence:
    a real allele for ``swap``, a synthetic name for the rest, with
    ``extra_seq`` carrying the sequence those names stand for. Keeping every
    axis in that one shape is what lets the DeepMHCII side stay unchanged --
    it already looks a name up in the sidecar.

    The perturbations are built at the SEQUENCE level, not on the encoded
    tensor, for the same reason. ``simple_blosum10_encode`` is per-position
    independent, so permuting the 34-mer is identical to permuting the tensor's
    columns (which is what ``ablate_pseudo.ablate`` does), but only the sequence
    form can be handed to another model.

    The axes, and what each one asks:

    swap     a different REAL allele -- the question B-2 started with.
    zero     the MHC input removed. A ceiling: no perturbation of this pathway
             can move the core more than deleting its input does. OURS ONLY --
             an all-zero tensor has no 34-mer that means the same thing to
             DeepMHCII, whose padding index is a LEARNED embedding row, not
             zeros, so a row of '0' there is a value and not an absence.
    permute  the row's own residues, positions shuffled. Composition kept,
             pocket geometry destroyed -- separates "which residues" from
             "where they sit".
    unseen   a fresh sha256 fingerprint: what an allele never seen in training
             looks like to the model. Nearest thing to LOMO without retraining.
    """
    if axis == "swap":
        pep, key, row = build_swaps(peptides, alleles, all_alleles,
                                    n_draws, seed)
        return pep, key, row, {}

    rng = np.random.default_rng(seed)
    pep_out, key_out, row_out, extra = [], [], [], {}
    for i, (peptide, own) in enumerate(zip(peptides, alleles)):
        if axis == "zero":
            # Deterministic, so one draw is every draw. The empty sequence
            # encodes to the all-zero tensor, which is ablate_pseudo's "zero".
            draws = [("<zero>", "")]
        elif axis == "permute":
            seq = pseudo_seq[own]
            draws = []
            for d in range(n_draws):
                perm = "".join(seq[j] for j in rng.permutation(len(seq)))
                draws.append((f"<permute:{i}:{d}>", perm))
        elif axis == "unseen":
            draws = [(f"<unseen:{i}:{d}>",
                      placeholder_pseudo(f"ABLATE*{int(rng.integers(10 ** 9)):09d}"))
                     for d in range(n_draws)]
        else:
            raise ValueError(axis)
        for name, seq in draws:
            pep_out.append(peptide)
            key_out.append(name)
            row_out.append(i)
            extra[name] = seq
    return pep_out, key_out, np.asarray(row_out), extra


def shift_stats(peptides, ref_idx, swap_rows, swap_idx):
    """Shift rate on the 9-mer STRING, plus the index-level rate for contrast."""
    same_str = np.zeros(len(swap_rows), dtype=bool)
    same_idx = np.zeros(len(swap_rows), dtype=bool)
    empty = np.zeros(len(swap_rows), dtype=bool)
    for k, (r, t) in enumerate(zip(swap_rows, swap_idx)):
        pep = peptides[r]
        a, b = core_at(pep, int(t)), core_at(pep, int(ref_idx[r]))
        same_idx[k] = (t == ref_idx[r])
        # An out-of-peptide pick is represented by its index, not by the empty
        # string, so two DIFFERENT picks past the end count as movement while
        # the same one does not. Collapsing them all to "" would make an
        # unchanged pick look moved and break the zero-gate control; treating
        # "" as a value would make two different picks look identical.
        #
        # This is deliberately NOT core_baseline's same_core, which is
        # (core_9mer == ref_core_9mer) & (core_9mer != ""). That asks whether
        # the model is tracking the same 9-mer, and a non-core tracks nothing.
        # This asks whether the pick MOVED when the allele changed, and a pick
        # that stayed where it was has not moved wherever it is.
        key_a = a if a else f"<out:{int(t)}>"
        key_b = b if b else f"<out:{int(ref_idx[r])}>"
        same_str[k] = (key_a == key_b)
        empty[k] = (a == "") or (b == "")
    per_row = pd.Series(~same_str).groupby(swap_rows).mean()
    return {
        "n_swaps": int(len(swap_rows)),
        # pooled over swaps, and the mean over rows -- they differ when rows
        # get unequal swap counts, which happens at --n-swaps 0.
        "shift_rate_pooled": float((~same_str).mean()),
        "shift_rate_per_row_mean": float(per_row.mean()),
        "rows_that_ever_shift": float((per_row > 0).mean()),
        "index_shift_rate_pooled": float((~same_idx).mean()),
        # Reported so a shift rate inflated by out-of-peptide picks is visible
        # rather than inferred.
        "swaps_with_empty_core": float(empty.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--n-swaps", type=int, default=8,
                    help="draws per row; for `swap` that is swapped alleles, "
                         "and 0 means every other allele")
    ap.add_argument("--axes", nargs="*", default=["swap"], choices=list(AXES),
                    help="perturbation axes to measure (default: swap only, "
                         "which is what the committed numbers are)")
    ap.add_argument("--limit", type=int, default=0, help="first N test rows only")
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--zero-gate-control", action="store_true",
                    help="also run with every cond_gate forced to 0; the shift "
                         "rate must come back exactly 0")
    ap.add_argument("--out", default="reports_allele_swap_core.json")
    args = ap.parse_args()

    base_cfg = json.load(open(_resolve(ARMS["phase2"][0])))
    test = pd.read_csv(_resolve(base_cfg["test_txt"]), sep="\t")
    if args.limit:
        test = test.head(args.limit)
    pseudo = pd.read_csv(_resolve(base_cfg["pseudo_csv"]))
    pseudo_seq = dict(zip(pseudo["allele_key"], pseudo["pseudo_sequence"]))
    all_alleles = sorted(pseudo_seq)

    peptides = test["peptide"].astype(str).tolist()
    alleles = test["HLA"].astype(str).tolist()

    # One perturbation set per axis, built up front so a missing checkpoint
    # cannot leave the axes built from different draws of the RNG.
    axes = {}
    for axis in args.axes:
        pep, key, row, extra = build_perturbations(
            axis, peptides, alleles, all_alleles, pseudo_seq,
            args.n_swaps, args.seed)
        axes[axis] = {"pep": pep, "key": key, "row": row,
                      "seq": {**pseudo_seq, **extra}}
    print(f"test rows {len(peptides)} | alleles {len(all_alleles)} | device {DEVICE}")
    for axis, a in axes.items():
        print(f"  axis {axis:8s} {len(a['pep']):7d} perturbations"
              f"{'' if axis in SHARED_AXES else '   (ours only -- no DeepMHCII counterpart)'}")

    results = {}
    for arm in args.arms:
        cfg_path, out_dir = ARMS[arm]
        cfg = json.load(open(_resolve(cfg_path)))
        ckpt_dir = os.path.join(_resolve(out_dir), "checkpoints")
        if not os.path.isdir(ckpt_dir):
            print(f"  SKIP {arm}: no {ckpt_dir}")
            continue
        models, paths = load_models(ckpt_dir, cfg, build=build_for(arm))
        gates = [None if m.core.cond_gate is None else float(m.core.cond_gate.item())
                 for m in models]
        conditioned = any(g is not None for g in gates)

        print(f"  {arm:10s} folds {len(paths)}  conditioned={conditioned}  "
              f"gate {', '.join('n/a' if g is None else f'{g:.4f}' for g in gates)}")

        ref = cores_for(models, peptides, alleles, pseudo_seq, args.batch_size)
        per_axis = {}
        for axis, a in axes.items():
            st = shift_stats(peptides, ref,
                             a["row"],
                             cores_for(models, a["pep"], a["key"], a["seq"],
                                       args.batch_size))
            st["shared_with_deepmhcii"] = axis in SHARED_AXES
            if not conditioned:
                # mhc_dim=None: no pathway at all, so anything but 0 is a bug.
                assert st["shift_rate_pooled"] == 0.0, (
                    f"an unconditioned arm shifted its core on axis {axis}: "
                    "pos_prob cannot depend on the allele without cond_gate, so "
                    "this is a bug in the measurement, not a finding")
            print(f"             {axis:8s} shift(9-mer) {st['shift_rate_pooled']:.4f}  "
                  f"rows ever {st['rows_that_ever_shift']:.4f}  "
                  f"shift(index) {st['index_shift_rate_pooled']:.4f}  "
                  f"out-of-peptide {st['swaps_with_empty_core']:.4f}")
            per_axis[axis] = st

        if args.zero_gate_control and conditioned:
            saved = [m.core.cond_gate.detach().clone() for m in models]
            for m in models:
                m.core.cond_gate.data.zero_()
            ref0 = cores_for(models, peptides, alleles, pseudo_seq, args.batch_size)
            for axis, a in axes.items():
                st0 = shift_stats(peptides, ref0, a["row"],
                                  cores_for(models, a["pep"], a["key"], a["seq"],
                                            args.batch_size))
                per_axis[axis]["zero_gate_control"] = st0
                ok = st0["shift_rate_pooled"] == 0.0
                print(f"             {axis:8s} zero-gate control "
                      f"{st0['shift_rate_pooled']:.6f}"
                      f"  {'OK' if ok else 'FAILED -- the measurement is wrong'}")
                if not ok:
                    raise SystemExit(
                        f"zero-gate control did not give 0 on axis {axis}; "
                        "stopping rather than reporting a rate that may not be "
                        "coming from the conditioning pathway")
            for m, g in zip(models, saved):
                m.core.cond_gate.data.copy_(g)

        # The swap axis stays at the top level: reports_allele_swap_core.json is
        # already read that way by deepmhcii_swap.py and quoted that way in
        # project_status 5.16c, and an axis sweep should not silently move the
        # number those refer to.
        entry = dict(per_axis.get("swap", {}))
        entry["cond_gate_per_fold"] = gates
        entry["conditioned"] = conditioned
        entry["axes"] = per_axis
        results[arm] = entry

    payload = {
        "provenance": {
            "n_test_rows": len(peptides), "n_alleles": len(all_alleles),
            "axes": {a: len(v["pep"]) for a, v in axes.items()},
            "shared_with_deepmhcii": list(SHARED_AXES),
            "n_swaps": len(axes["swap"]["pep"]) if "swap" in axes else 0,
            "swaps_per_row": args.n_swaps or "all",
            "seed": args.seed, "device": str(DEVICE),
            "core_rule": "argmax of fold-averaged pos_prob; shift judged on the "
                         "9-mer string, as in core_baseline/register_shift",
            "architecture_note": "core_conditioning adds cond_gate * cos(mhc) to "
                                 "the score BEFORE the softmax (models/common.py), "
                                 "so pos_prob does depend on the allele; "
                                 "gpu_handoff 5.5 and ablate_pseudo's docstring "
                                 "say otherwise and predate the flag",
        },
        "arms": results,
    }
    with open(_resolve(args.out), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
