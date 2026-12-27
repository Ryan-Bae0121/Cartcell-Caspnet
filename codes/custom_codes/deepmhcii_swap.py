"""Task B-2, the bridge: hand DeepMHCII our exact swap set, and score its picks.

Why this is two steps and not one
---------------------------------
DeepMHCII runs in its own interpreter (python 3.9, torch 1.10.2, beside the
clone) and cannot import our model code, and we cannot import its network.
Section 5.5 is explicit about the risk that creates:

    "맞춰야 할 규약은 allele_swap_core.py와 같게 두세요 -- 같은 test 6,407행,
     행당 같은 swap 집합(같은 seed), 이동 판정은 9-mer 문자열, peptide 밖 pick은
     인덱스로 표현. 안 맞추면 두 이동률이 비교 가능한 수가 아닙니다."

Re-deriving the swap set over there with the same seed would *probably* match,
since ``np.random.default_rng`` is stable across versions. "Probably" is how
this project has produced unattributable numbers before, so instead:

``emit``   writes the swap set that ``allele_swap_core.build_swaps`` produces,
           by calling that function -- not a copy of it -- so the two sides are
           the same list by construction rather than by coincidence.
``report`` reads the picks DeepMHCII made for that list and folds them through
           ``allele_swap_core.shift_stats`` -- again the same function our own
           arms went through, so "peptide 밖 pick은 인덱스로" and "이동 판정은
           9-mer 문자열" hold on both sides because it is literally one
           implementation.

The scoring in between is ``deepmhcii_swap_infer.py``, which is the only part
that runs in their interpreter, and is kept as small as that allows.

Usage
-----
    python -I deepmhcii_swap.py emit --out reports_swapset.tsv
    # ... run deepmhcii_swap_infer.py in the clone's venv ...
    python -I deepmhcii_swap.py report --picks reports_deepmhcii_swap_picks.tsv

The swap set file is ``row_idx, peptide, allele, kind`` with kind ``ref`` for
each row's own allele and ``swap`` for the rest; the reference rows are in the
same file so the other side scores reference and swap in one pass, under one
batching, which is itself one fewer thing that can differ between the sides.
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from allele_swap_core import (SHARED_AXES, build_perturbations,  # noqa: E402
                              shift_stats)
from core_binding_eval import ARMS, _resolve  # noqa: E402

DEFAULT_SEED = 20261226      # allele_swap_core's default; must not drift
DEFAULT_N_SWAPS = 8          # likewise


def load_test():
    """Our test rows and pseudo-sequences, exactly as allele_swap_core reads them."""
    base_cfg = json.load(open(_resolve(ARMS["phase2"][0])))
    test = pd.read_csv(_resolve(base_cfg["test_txt"]), sep="\t")
    pseudo = pd.read_csv(_resolve(base_cfg["pseudo_csv"]))
    pseudo_seq = dict(zip(pseudo["allele_key"], pseudo["pseudo_sequence"]))
    return (test["peptide"].astype(str).tolist(),
            test["HLA"].astype(str).tolist(),
            pseudo_seq)


def _axis_or_die(axis):
    if axis not in SHARED_AXES:
        raise SystemExit(
            f"axis {axis!r} has no faithful DeepMHCII counterpart, so a rate "
            f"from it is not comparable to ours. Shared axes: "
            f"{', '.join(SHARED_AXES)}. (`zero` is ours only -- their padding "
            "index is a learned embedding row, not zeros, so a row of '0' is a "
            "value over there and not an absence.)")


def cmd_emit(args):
    _axis_or_die(args.axis)
    peptides, alleles, pseudo_seq = load_test()
    if args.limit:
        peptides, alleles = peptides[:args.limit], alleles[:args.limit]
    all_alleles = sorted(pseudo_seq)
    sw_pep, sw_al, sw_row, extra = build_perturbations(
        args.axis, peptides, alleles, all_alleles, pseudo_seq,
        args.n_swaps, args.seed)

    with open(_resolve(args.out), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("row_idx\tpeptide\tallele\tkind\n")
        for i, (pep, own) in enumerate(zip(peptides, alleles)):
            fh.write(f"{i}\t{pep}\t{own}\tref\n")
        for pep, al, r in zip(sw_pep, sw_al, sw_row):
            fh.write(f"{r}\t{pep}\t{al}\tswap\n")

    # The pseudo-sequences go with it: their mhc_name_seq is built from the
    # clone's own .dat, and a swap that silently fell back to a different
    # spelling of the same allele would look like "no movement".
    #
    # For permute/unseen the "allele" is a synthetic name, and the sequence it
    # stands for exists only here -- so it has to travel in this sidecar. The
    # other side needs no change for that: deepmhcii_swap_infer resolves every
    # name through this file and already dies on one it cannot find.
    pseudo_out = os.path.splitext(_resolve(args.out))[0] + "_pseudo.tsv"
    with open(pseudo_out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("allele\tpseudo_sequence\n")
        for a in all_alleles:
            fh.write(f"{a}\t{pseudo_seq[a]}\n")
        for name in sorted(extra):
            fh.write(f"{name}\t{extra[name]}\n")

    print(f"axis {args.axis} | rows {len(peptides)} | alleles {len(all_alleles)}"
          f"{f' + {len(extra)} synthetic' if extra else ''} | "
          f"perturbations {len(sw_pep)} | lines {len(peptides) + len(sw_pep)}")
    print(f"wrote {args.out}")
    print(f"wrote {os.path.basename(pseudo_out)}")


def cmd_report(args):
    _axis_or_die(args.axis)
    peptides, alleles, pseudo_seq = load_test()
    # emit takes --limit, so report has to as well: without it a limited emit
    # can only ever come back as "the two sides are not scoring the same rows".
    if args.limit:
        peptides, alleles = peptides[:args.limit], alleles[:args.limit]

    picks = pd.read_csv(_resolve(args.picks), sep="\t")
    for col in ("row_idx", "kind", "core_idx"):
        if col not in picks.columns:
            raise SystemExit(f"--picks is missing the {col!r} column")

    ref_df = picks[picks["kind"] == "ref"].sort_values("row_idx")
    sw_df = picks[picks["kind"] == "swap"]
    if len(ref_df) != len(peptides):
        raise SystemExit(
            f"--picks has {len(ref_df)} reference rows for {len(peptides)} test "
            "rows. The two sides are not scoring the same rows, so no shift "
            "rate from this file is comparable to ours.")
    if (ref_df["row_idx"].to_numpy() != np.arange(len(peptides))).any():
        raise SystemExit("--picks reference rows are not 0..n-1 exactly once")

    # Re-emitted swap set must be the same list, in the same order: rebuild it
    # and compare, rather than trusting the file's own ordering. For the
    # synthetic axes the names are generated, so rebuilding checks the NAMES
    # line up; whether each name carried the right sequence is the sidecar's
    # job, and the other side dies on a name it cannot resolve.
    pool = sorted({a for a in picks["allele"] if not str(a).startswith("<")})
    expected = build_perturbations(args.axis, peptides, alleles, pool,
                                   pseudo_seq, args.n_swaps, args.seed)
    exp_row, exp_al = expected[2], expected[1]
    if len(sw_df) != len(exp_row):
        raise SystemExit(f"--picks has {len(sw_df)} swaps, the swap set has "
                         f"{len(exp_row)}")
    if (sw_df["row_idx"].to_numpy() != exp_row).any() or \
       (sw_df["allele"].to_numpy() != np.asarray(exp_al)).any():
        raise SystemExit(
            "--picks swaps do not line up with the swap set row by row. "
            "Re-run emit and score that file; a shift rate over a different "
            "swap set is not comparable to ours.")

    st = shift_stats(peptides,
                     ref_df["core_idx"].to_numpy(),
                     sw_df["row_idx"].to_numpy(),
                     sw_df["core_idx"].to_numpy())
    st["n_models"] = (int(picks["n_models"].iloc[0])
                      if "n_models" in picks.columns else None)

    print(f"deepmhcii   swaps {st['n_swaps']}")
    print(f"            shift(9-mer) pooled {st['shift_rate_pooled']:.4f}  "
          f"per-row {st['shift_rate_per_row_mean']:.4f}  "
          f"rows ever shifting {st['rows_that_ever_shift']:.4f}  "
          f"shift(index) {st['index_shift_rate_pooled']:.4f}")
    print(f"            swaps with an out-of-peptide pick "
          f"{st['swaps_with_empty_core']:.4f}")

    ours_path = _resolve(args.ours)
    payload = {"provenance": {
        "picks": os.path.basename(_resolve(args.picks)),
        "n_test_rows": len(peptides), "seed": args.seed,
        "axis": args.axis,
        "swaps_per_row": args.n_swaps or "all",
        "core_rule": "argmax of the model-averaged per-position score, as "
                     "main.py get_binding_core does; shift judged by "
                     "allele_swap_core.shift_stats, the same function our arms "
                     "went through",
    }, "deepmhcii": st}
    if os.path.exists(ours_path):
        ours = json.load(open(ours_path))
        payload["ours"] = ours["arms"]
        print(f"\nside by side -- axis {args.axis}, shift rate on the 9-mer string:")
        missing = []
        for arm, a in ours["arms"].items():
            cell = a.get("axes", {}).get(args.axis)
            if cell is None:
                missing.append(arm)
                print(f"  {arm:10s}     --   (not measured on this axis)")
            else:
                print(f"  {arm:10s} {cell['shift_rate_pooled']:.4f}")
        print(f"  {'deepmhcii':10s} {st['shift_rate_pooled']:.4f}")
        if missing:
            print(f"  -> re-run allele_swap_core.py --axes {args.axis} for "
                  f"{', '.join(missing)} before quoting this side by side")
    else:
        print(f"\n(no {args.ours} yet, so ours is not shown)")

    with open(_resolve(args.out), "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    print(f"\nwrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("emit", help="write the swap set for the other side")
    e.add_argument("--out", default="reports_swapset.tsv")
    e.add_argument("--n-swaps", type=int, default=DEFAULT_N_SWAPS)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--seed", type=int, default=DEFAULT_SEED)
    e.add_argument("--axis", default="swap", choices=list(SHARED_AXES))
    e.set_defaults(fn=cmd_emit)

    r = sub.add_parser("report", help="score the picks that came back")
    r.add_argument("--picks", default="reports_deepmhcii_swap_picks.tsv")
    r.add_argument("--ours", default="reports_allele_swap_core.json")
    r.add_argument("--out", default="reports_deepmhcii_swap.json")
    r.add_argument("--n-swaps", type=int, default=DEFAULT_N_SWAPS)
    r.add_argument("--seed", type=int, default=DEFAULT_SEED)
    r.add_argument("--axis", default="swap", choices=list(SHARED_AXES))
    r.add_argument("--limit", type=int, default=0,
                   help="must match the --limit the swap set was emitted with")
    r.set_defaults(fn=cmd_report)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
