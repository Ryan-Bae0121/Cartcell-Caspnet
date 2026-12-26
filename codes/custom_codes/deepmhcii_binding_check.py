"""Check DeepMHCII's data/binding.txt against what our models can evaluate.

docs/gpu_handoff.md section 5.5 settles the core-comparison design on numbers
that were transcribed from a fetch, not read off the file: 51 rows, 18 alleles,
36 evaluable, 15 dropped with named PDB IDs, and -- the claim the whole design
turns on -- no peptide whose labelled core changes with the allele. The handoff
says in as many words to clone the repo and diff those numbers before using
them. This is that diff, so the answer is reproducible rather than remembered.

It reads binding.txt out of the clone by path and writes nothing into it.

    python deepmhcii_binding_check.py --binding <clone>/data/binding.txt

Exit status is 1 if any count disagrees with the handoff, so it can gate the
run. Disagreement is not automatically the handoff's fault -- upstream may have
changed the file -- but it does mean section 5.5 has to be re-read before the
36-row comparison means anything.
"""

import argparse
import json
import os
import re
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "..", "custom_dataset", "Anthem_dataset")
PSEUDO_CSV = os.path.join(DATA_DIR, "mhc_ii_pseudo.csv")
TRAIN_TSV = os.path.join(DATA_DIR, "train_data.txt")
TEST_TSV = os.path.join(DATA_DIR, "test_data.txt")

# What section 5.5 asserts. Checked, not trusted.
EXPECTED = {
    "rows": 51,
    "evaluable": 36,
    "dropped": 15,
    "allele_dependent_cores": 0,
    # Section 5.5 assigns each PDB to one reason and says so ("사유가 겹치는 행이
    # 있습니다"); this script counts a row under every reason it fails, so the
    # per-reason sets here are the handoff's plus its named overlaps -- 1IAO
    # (12 aa and mouse), 1S9V (11 aa and no allele), 1PYW (11 aa and X). The
    # union is 15 either way, which is what the comparison actually rests on.
    "dropped_pdb": {
        "mouse": {"1MUJ", "4P23", "1IAO", "2IAD"},
        "no_allele": {"1JK8", "1S9V", "4OZG"},
        "short": {"2Q6W", "4H26", "2SEB", "4I5B", "4P4K", "3WEX",
                  "1IAO", "1S9V", "1PYW"},
        "has_X": {"2IPK", "1PYW"},
    },
    "exposed_train": 15,
    "exposed_test": 2,
}

# Our models were trained on 13-25mers; shorter peptides are outside that range.
MIN_LEN = 13
MAX_LEN = 25


def convert_allele(name):
    """DeepMHCII's allele spelling -> ours. Rules, not a lookup table.

    DRB1_0101            -> DRB1*01:01
    HLA-DQA10303-DQB10302 -> DQA1*03:03-DQB1*03:02
    H-2-IAb              -> None (mouse; we have no pseudo-sequence)
    """
    if name.startswith("H-2"):
        return None
    m = re.fullmatch(r"(DRB\d)_(\d\d)(\d\d)", name)
    if m:
        return f"{m.group(1)}*{m.group(2)}:{m.group(3)}"
    if name.startswith("HLA-"):
        parts = name[4:].split("-")
        out = []
        for p in parts:
            m = re.fullmatch(r"([A-Z]+\d)(\d\d)(\d\d)", p)
            if not m:
                return None
            out.append(f"{m.group(1)}*{m.group(2)}:{m.group(3)}")
        return "-".join(out)
    return None


def read_binding(path):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            f = line.split()
            if len(f) != 5:
                raise SystemExit(f"{path}:{ln}: expected 5 fields, got {len(f)}")
            pdb, mhc, pseudo, peptide, core = f
            # get_binding_data asserts this upstream; fail here instead of there.
            if len(core) != 9:
                raise SystemExit(f"{path}:{ln}: core {core!r} is not a 9-mer")
            rows.append({"pdb": pdb, "mhc": mhc, "pseudo": pseudo,
                         "peptide": peptide, "core": core})
    return pd.DataFrame(rows)


def classify(df, ours):
    """Split read_binding's rows into evaluable PDB ids and per-reason lists.

    A row is counted under EVERY reason it fails, so 1IAO (mouse and 12 aa),
    1S9V (no allele and 11 aa) and 1PYW (11 aa and an X) appear twice. The
    union is what the evaluable count rests on, so the per-reason lists sum to
    more than len(dropped) by design.

    Shared with core_binding_eval.py so the allele mapping and the filter have
    one home: a second copy would drift and the 36 would stop meaning one thing.
    """
    reasons = {"mouse": [], "no_allele": [], "short": [], "has_X": [], "long": []}
    evaluable = []
    for _, r in df.iterrows():
        why = []
        if r["mhc"].startswith("H-2"):
            why.append("mouse")
        elif r["our_allele"] is None or r["our_allele"] not in ours:
            why.append("no_allele")
        if r["len"] < MIN_LEN:
            why.append("short")
        if r["len"] > MAX_LEN:
            why.append("long")
        if r["has_X"]:
            why.append("has_X")
        if why:
            for w in why:
                reasons[w].append(r["pdb"])
        else:
            evaluable.append(r["pdb"])
    return evaluable, reasons


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binding", required=True,
                    help="path to the clone's data/binding.txt")
    ap.add_argument("--json", help="write the full breakdown here")
    ap.add_argument("--emit",
                    help="write the evaluable rows here, respelled for our "
                         "pseudo-sequence file, as --mode binding's input")
    args = ap.parse_args()

    df = read_binding(args.binding)
    pseudo = pd.read_csv(PSEUDO_CSV)
    ours = set(pseudo["allele_key"])
    our_seq = dict(zip(pseudo["allele_key"], pseudo["pseudo_sequence"]))

    df["our_allele"] = df["mhc"].map(convert_allele)
    df["len"] = df["peptide"].str.len()
    df["has_X"] = df["peptide"].str.contains("X")

    evaluable, reasons = classify(df, ours)

    dropped = {p for v in reasons.values() for p in v}

    print(f"binding.txt           {len(df)} rows, {df['mhc'].nunique()} alleles")
    print(f"peptide length        {df['len'].min()}-{df['len'].max()}")
    print(f"evaluable by us       {len(evaluable)}")
    print(f"dropped (unique PDB)  {len(dropped)}")
    for why in ("mouse", "no_allele", "short", "has_X", "long"):
        got = sorted(set(reasons[why]))
        exp = EXPECTED["dropped_pdb"].get(why, set())
        mark = "" if set(got) == exp else f"   <-- handoff says {sorted(exp)}"
        print(f"  {why:10s} {len(got):2d}  {' '.join(got)}{mark}")

    # The claim section 5.5 rests on: does the labelled core ever move with the
    # allele? If it never does, this file cannot test allele conditioning at
    # all, and task B-2 -- not B-1 -- is what answers the project's question.
    print()
    multi = df.groupby("peptide").filter(lambda g: g["mhc"].nunique() > 1)
    shifting = []
    for pep, g in multi.groupby("peptide"):
        print(f"  {pep:26s} {g['mhc'].nunique()} alleles, "
              f"{g['core'].nunique()} distinct core(s): {sorted(set(g['core']))}")
        if g["core"].nunique() > 1:
            shifting.append(pep)
    print(f"  peptides whose core moves with allele: {len(shifting)}")

    # Exposure. The core labels leak nowhere -- neither side trains on them --
    # but the affinity of these pairs is in our split, so seen/unseen is worth
    # splitting B-1 on. DeepMHCII trains on the same split, so it applies to
    # both sides equally.
    tr = pd.read_csv(TRAIN_TSV, sep="\t")
    te = pd.read_csv(TEST_TSV, sep="\t")
    tr_pairs = set(zip(tr["HLA"], tr["peptide"]))
    te_pairs = set(zip(te["HLA"], te["peptide"]))
    ev = df[df["pdb"].isin(evaluable)]
    in_tr = [r["pdb"] for _, r in ev.iterrows()
             if (r["our_allele"], r["peptide"]) in tr_pairs]
    in_te = [r["pdb"] for _, r in ev.iterrows()
             if (r["our_allele"], r["peptide"]) in te_pairs]
    print()
    print(f"exposure of the {len(evaluable)} evaluable pairs:")
    print(f"  in our train  {len(in_tr):2d}  {' '.join(sorted(in_tr))}")
    print(f"  in our test   {len(in_te):2d}  {' '.join(sorted(in_te))}")
    print(f"  unseen        {len(evaluable) - len(in_tr) - len(in_te):2d}")

    checks = {
        "rows": (len(df), EXPECTED["rows"]),
        "evaluable": (len(evaluable), EXPECTED["evaluable"]),
        "dropped": (len(dropped), EXPECTED["dropped"]),
        "allele_dependent_cores": (len(shifting), EXPECTED["allele_dependent_cores"]),
        "exposed_train": (len(in_tr), EXPECTED["exposed_train"]),
        "exposed_test": (len(in_te), EXPECTED["exposed_test"]),
    }
    print()
    bad = {k: v for k, v in checks.items() if v[0] != v[1]}
    for k, (got, exp) in checks.items():
        print(f"  {'ok  ' if got == exp else 'DIFF'} {k:24s} got {got}, handoff says {exp}")

    # --mode binding reads its own file, and reads it strictly: get_binding_data
    # looks every row's allele up in mhc_seq (KeyError on a name we do not
    # carry, which is every DeepMHCII spelling), so the file it is handed has to
    # be respelled and cut to the rows we can evaluate. Column 3 is parsed and
    # then discarded -- the sequence actually used comes from mhc_seq -- but it
    # must be there, so our own pseudo-sequence goes in it to keep the file
    # self-consistent rather than carrying theirs under our allele name.
    if args.emit:
        with open(args.emit, "w", encoding="utf-8", newline="\n") as fh:
            for _, r in ev.iterrows():
                fh.write(f"{r['pdb']} {r['our_allele']} {our_seq[r['our_allele']]} "
                         f"{r['peptide']} {r['core']}\n")
        print(f"\nwrote {args.emit}: {len(ev)} rows, "
              f"{ev['our_allele'].nunique()} alleles")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump({"evaluable": sorted(evaluable),
                       "dropped": {k: sorted(set(v)) for k, v in reasons.items()},
                       "exposed_train": sorted(in_tr), "exposed_test": sorted(in_te),
                       "allele_dependent_core_peptides": shifting,
                       "checks": {k: {"got": g, "expected": e}
                                  for k, (g, e) in checks.items()}}, fh, indent=2)
        print(f"\nwrote {args.json}")

    if bad:
        print(f"\nFAIL: {len(bad)} count(s) disagree with section 5.5 -- "
              "re-read it before using the 36-row comparison.")
        return 1
    print("\nOK: binding.txt matches section 5.5.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
