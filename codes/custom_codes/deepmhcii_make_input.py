"""Convert our dataset into DeepMHCII's input format, folds included.

Why this exists
---------------
The meeting asked for a DeepMHCII comparison. DeepMHCII ships no pretrained
weights (its Releases page is empty and the README links none), so it has to be
trained on OUR split -- quoting its paper's BD2016 numbers would compare across
different data, different rows and different alleles, which is not a comparison
at all. Training it on our split means handing it our data in its format, and
crucially handing it OUR fold assignment, so that "DeepMHCII fold 2" and
"Phase2 fold 2" hold out the same rows.

What DeepMHCII expects (read from deepmhcii/data_utils.py, not guessed)
----------------------------------------------------------------------
  data.txt / test_binary.txt   peptide_seq  score  mhc_name   (3 whitespace-
                               separated fields; ``line.split()`` must give
                               exactly 3, and rows with len(peptide) < 9 are
                               dropped silently)
  pseudosequence file          mhc_name  mhc_seq              (exactly 2 fields)
  cv_id.txt                    one integer per training line; main.py asserts
                               the count equals the training line count

ROW ORDER IS LOAD-BEARING. ``get_data`` returns rows in file order and cv_id is
read in file order, so this script writes data.txt in the same order as
train_data.txt and never sorts or shuffles. The fold column is written for that
same order.

The fold assignment is taken from the identical object the training code uses --
``KFold(n_splits=5, shuffle=True, random_state=42).split(np.arange(n))``
(train_phase2.py:220) -- so DeepMHCII's fold k holds out exactly the rows our
fold k holds out. ``cv_id[i] = k`` means row i is in fold k's VALIDATION split,
which is how main.py's 5cv mode reads it.

peptide_len must be raised to 25
--------------------------------
Their configure/deepmhcii.yaml trains with ``peptide_len: 21``, but our
peptides run to 25 aa (157 train rows and 44 test rows are longer than 21).
Leaving it at 21 silently truncates or mis-pads those rows. This script emits a
model config with ``peptide_len: 25``; everything else is left at their values,
because padding width is a property of the data, not of their method. Their own
binding mode already uses 40, so the architecture takes any width.

Usage
-----
    python -I deepmhcii_make_input.py            # write deepmhcii_input/
    python -I deepmhcii_make_input.py --verify   # re-check what is on disk

Then on the GPU machine, with DeepMHCII cloned elsewhere:

    cp deepmhcii_input/*.cartcell.txt              <DeepMHCII>/data/
    cp deepmhcii_input/pseudosequence.cartcell.dat <DeepMHCII>/data/
    cp deepmhcii_input/*_cartcell.yaml             <DeepMHCII>/configure/
    cd <DeepMHCII>
    python main.py -d configure/data_cartcell.yaml -m configure/deepmhcii_cartcell.yaml --mode 5cv

Every file written here carries `.cartcell`, including the three whose names
would otherwise be data.txt / test_binary.txt / cv_id.txt. The clone ships files
by exactly those names -- its published IEDB2016 benchmark -- and copying ours on
top of them would overwrite the baseline silently, leaving the repo looking
intact and every later number unattributable. The yaml points at the new names,
which is the only place the names are read.

binding.cartcell.txt is NOT written here; it comes from
deepmhcii_binding_check.py --emit, which is where the allele respelling and the
36-row cut live.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "..", "custom_dataset", "Anthem_dataset")
OUT_DIR = os.path.join(HERE, "deepmhcii_input")

TRAIN_TSV = os.path.join(DATA_DIR, "train_data.txt")
TEST_TSV = os.path.join(DATA_DIR, "test_data.txt")
PSEUDO_CSV = os.path.join(DATA_DIR, "mhc_ii_pseudo.csv")

# Must match train_phase2.py:220 and config/phase2_gpu600.json exactly.
N_FOLDS = 5
SEED = 42

# deepmhcii/data_utils.py: ACIDS = '0-ACDEFGHIKLMNPQRSTVWY'; index 0 pads.
VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")
MIN_PEPTIDE_LEN = 9  # get_data() drops anything shorter


def load():
    train = pd.read_csv(TRAIN_TSV, sep="\t")
    test = pd.read_csv(TEST_TSV, sep="\t")
    pseudo = pd.read_csv(PSEUDO_CSV)
    for df in (train, test):
        df["peptide"] = df["peptide"].astype(str)
        df["HLA"] = df["HLA"].astype(str)
    return train, test, pseudo


def check_inputs(train, test, pseudo):
    """Fail loudly here rather than inside DeepMHCII's asserts."""
    problems = []

    for name, df in (("train", train), ("test", test)):
        lens = df["peptide"].str.len()
        if (lens < MIN_PEPTIDE_LEN).any():
            n = int((lens < MIN_PEPTIDE_LEN).sum())
            problems.append(
                f"{name}: {n} peptides shorter than {MIN_PEPTIDE_LEN} aa. "
                "get_data() would drop them, which breaks the cv_id row-count "
                "assert. Drop them here first and regenerate.")
        bad_aa = set("".join(df["peptide"])) - VALID_AA
        if bad_aa:
            problems.append(f"{name}: non-standard residues {sorted(bad_aa)} "
                            "-- not in DeepMHCII's ACIDS alphabet")
        if df["peptide"].str.contains(r"\s").any():
            problems.append(f"{name}: whitespace inside a peptide breaks line.split()")
        if df["HLA"].str.contains(r"\s").any():
            problems.append(f"{name}: whitespace inside an allele name breaks line.split()")
        lo, hi = df["affinity"].min(), df["affinity"].max()
        if lo < 0.0 or hi > 1.0:
            problems.append(f"{name}: affinity outside [0,1] ({lo}..{hi}); "
                            "DeepMHCII's sigmoid + MSELoss expects [0,1]")
        missing = sorted(set(df["HLA"]) - set(pseudo["allele_key"]))
        if missing:
            problems.append(f"{name}: {len(missing)} alleles have no "
                            f"pseudo-sequence: {missing[:5]}")

    if pseudo["pseudo_sequence"].str.len().nunique() != 1:
        problems.append("pseudo-sequences are not all the same length; "
                        "mhc_len in the config assumes one width")
    if pseudo["allele_key"].str.contains(r"\s").any():
        problems.append("whitespace inside an allele_key breaks the 2-field split")
    if (pseudo["source"] != "real").any():
        n = int((pseudo["source"] != "real").sum())
        problems.append(f"{n} pseudo-sequences are not source=real -- "
                        "placeholder rows must not reach an external comparison")

    return problems


def fold_ids(n):
    """cv_id[i] = the fold whose VALIDATION split holds row i.

    Same splitter, same seed, same call as train_phase2.py:220, so fold k here
    is fold k there.
    """
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    ids = np.full(n, -1, dtype=int)
    for fold, (_tr_idx, va_idx) in enumerate(kf.split(np.arange(n))):
        ids[va_idx] = fold
    assert (ids >= 0).all(), "some row was never in a validation split"
    return ids


def write_rows(path, df):
    """peptide_seq <tab> score <tab> mhc_name, in the dataframe's own order."""
    with open(path, "w", newline="\n") as fh:
        for pep, score, hla in zip(df["peptide"], df["affinity"], df["HLA"]):
            fh.write(f"{pep}\t{score!r}\t{hla}\n")
    return len(df)


def write_pseudo(path, pseudo):
    with open(path, "w", newline="\n") as fh:
        for key, seq in zip(pseudo["allele_key"], pseudo["pseudo_sequence"]):
            fh.write(f"{key}\t{seq}\n")
    return len(pseudo)


def write_cv_id(path, ids):
    with open(path, "w", newline="\n") as fh:
        for v in ids:
            fh.write(f"{v}\n")
    return len(ids)


DATA_YAML = """\
# Generated by deepmhcii_make_input.py -- our split in DeepMHCII's layout.
# Paths are relative to the DeepMHCII repo root, matching its configure/data.yaml.
mhc_seq: data/pseudosequence.cartcell.dat
train: data/data.cartcell.txt
test: data/test_binary.cartcell.txt
cv_id: data/cv_id.cartcell.txt
binding: data/binding.cartcell.txt
results: results

# `binding` is their own data/binding.txt, respelled to our allele names and cut
# to the 36 rows we can evaluate, by `deepmhcii_binding_check.py --emit`. It
# cannot be their file as shipped: get_binding_data looks every row's allele up
# in mhc_seq and raises KeyError on `DRB1_0101`, which is how the whole file is
# spelled. Nothing about the labelled cores changes -- only the allele column
# and which rows are present.
#
# `epitope` and `seq2logo` stay omitted; we have no equivalent, and main.py
# reads each only under its own mode.
#
# No `valid` key, so train() falls back to holding out 1000 training peptides
# with train_test_split(random_state=1240). That is their default and is left
# alone.
"""

MODEL_YAML = """\
# Generated by deepmhcii_make_input.py.
# Every value is DeepMHCII's own (configure/deepmhcii.yaml) EXCEPT peptide_len,
# raised 21 -> 25 because our peptides run to 25 aa ({n_long_train} train rows
# and {n_long_test} test rows exceed 21). Padding width is a property of the
# data, not of their method; their own binding block already uses 40.
name: DeepMHCII-cartcell
path: models

model:
  emb_size: 16
  conv_size: [9, 11, 13, 15]
  conv_num: [256, 128, 64, 64]
  conv_off: [3, 2, 1, 0]
  dropout: 0.25
  linear_size: [256, 128]
  peptide_pad: 3

padding:
  peptide_len: 25
  peptide_pad: 3
  mhc_len: 34

# --mode binding does `model_cnf['padding'] = model_cnf['binding']`, so without
# this block it raises KeyError before loading a model. Their own values, kept
# verbatim: 40 is wide enough for our 36 rows (13-25 aa), and the window has to
# match theirs for the per-position scores to be read the same way.
binding:
  peptide_len: 40
  peptide_pad: 3
  mhc_len: 34

train:
  batch_size: 128
  num_epochs: 20
  opt_params:
    optimizer_cls: Adadelta
    lr: 0.9
    weight_decay: 1.0e-4

valid:
  batch_size: 128

test:
  batch_size: 128
"""


def verify(out_dir):
    """Re-read the outputs the way deepmhcii/data_utils.py does."""
    data_p = os.path.join(out_dir, "data.cartcell.txt")
    test_p = os.path.join(out_dir, "test_binary.cartcell.txt")
    cv_p = os.path.join(out_dir, "cv_id.cartcell.txt")
    pse_p = os.path.join(out_dir, "pseudosequence.cartcell.dat")

    missing = [p for p in (data_p, test_p, cv_p, pse_p) if not os.path.exists(p)]
    if missing:
        print("MISSING: " + ", ".join(os.path.basename(p) for p in missing))
        return False

    ok = True

    # get_mhc_name_seq: exactly 2 fields per line
    mhc = {}
    for i, line in enumerate(open(pse_p), 1):
        parts = line.split()
        if len(parts) != 2:
            print(f"FAIL pseudosequence line {i}: {len(parts)} fields, expected 2")
            ok = False
            break
        mhc[parts[0]] = parts[1]

    # get_data: exactly 3 fields, float(score), len(peptide) >= 9
    counts = {}
    for path in (data_p, test_p):
        n_kept = n_lines = 0
        for i, line in enumerate(open(path), 1):
            n_lines += 1
            parts = line.split()
            if len(parts) != 3:
                print(f"FAIL {os.path.basename(path)} line {i}: "
                      f"{len(parts)} fields, expected 3")
                ok = False
                break
            pep, score, name = parts
            try:
                s = float(score)
            except ValueError:
                print(f"FAIL {os.path.basename(path)} line {i}: score not a float")
                ok = False
                break
            if not 0.0 <= s <= 1.0:
                print(f"FAIL {os.path.basename(path)} line {i}: score {s} outside [0,1]")
                ok = False
                break
            if name not in mhc:
                print(f"FAIL {os.path.basename(path)} line {i}: "
                      f"allele {name} not in the pseudosequence file")
                ok = False
                break
            if len(pep) >= MIN_PEPTIDE_LEN:
                n_kept += 1
        counts[os.path.basename(path)] = (n_lines, n_kept)
        if not ok:
            break

    if ok:
        n_lines, n_kept = counts["data.cartcell.txt"]
        if n_lines != n_kept:
            print(f"FAIL data.txt: get_data() would drop {n_lines - n_kept} rows, "
                  "so the cv_id assert cannot hold")
            ok = False
        n_cv = sum(1 for _ in open(cv_p))
        if n_cv != n_kept:
            print(f"FAIL cv_id.txt has {n_cv} lines but get_data() keeps {n_kept} "
                  "-- main.py asserts these are equal")
            ok = False

    if ok:
        # the folds must still be the ones the training code builds
        ids = np.loadtxt(cv_p, dtype=int)
        if not np.array_equal(ids, fold_ids(len(ids))):
            print("FAIL cv_id.txt does not match "
                  "KFold(5, shuffle=True, random_state=42) -- folds would not "
                  "line up with ours")
            ok = False

    if ok:
        print("VERIFY OK")
        for name, (n_lines, _) in counts.items():
            print(f"  {name:<16} {n_lines:>6} rows")
        print(f"  cv_id.txt        {len(ids):>6} rows, "
              f"fold sizes {np.bincount(ids).tolist()}")
        print(f"  pseudosequence   {len(mhc):>6} alleles")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verify", action="store_true",
                    help="re-check existing output instead of regenerating")
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()

    if args.verify:
        sys.exit(0 if verify(args.out) else 1)

    train, test, pseudo = load()
    problems = check_inputs(train, test, pseudo)
    if problems:
        print("Refusing to write -- fix these first:")
        for p in problems:
            print(f"  * {p}")
        sys.exit(1)

    os.makedirs(args.out, exist_ok=True)
    ids = fold_ids(len(train))

    n_tr = write_rows(os.path.join(args.out, "data.cartcell.txt"), train)
    n_te = write_rows(os.path.join(args.out, "test_binary.cartcell.txt"), test)
    n_cv = write_cv_id(os.path.join(args.out, "cv_id.cartcell.txt"), ids)
    n_ps = write_pseudo(os.path.join(args.out, "pseudosequence.cartcell.dat"), pseudo)

    n_long_train = int((train["peptide"].str.len() > 21).sum())
    n_long_test = int((test["peptide"].str.len() > 21).sum())

    with open(os.path.join(args.out, "data_cartcell.yaml"), "w", newline="\n") as fh:
        fh.write(DATA_YAML)
    with open(os.path.join(args.out, "deepmhcii_cartcell.yaml"), "w", newline="\n") as fh:
        fh.write(MODEL_YAML.format(n_long_train=n_long_train, n_long_test=n_long_test))

    print(f"wrote {args.out}")
    print(f"  data.cartcell.txt             {n_tr:>6} rows")
    print(f"  test_binary.cartcell.txt      {n_te:>6} rows")
    print(f"  cv_id.cartcell.txt            {n_cv:>6} rows, "
          f"fold sizes {np.bincount(ids).tolist()}")
    print(f"  pseudosequence.cartcell.dat   {n_ps:>6} alleles")
    print(f"  data_cartcell.yaml / deepmhcii_cartcell.yaml")
    print(f"  (peptide_len 25: {n_long_train} train / {n_long_test} test rows "
          f"are longer than their default 21)")
    print()
    verify(args.out)


if __name__ == "__main__":
    main()
