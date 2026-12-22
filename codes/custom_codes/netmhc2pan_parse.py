"""Parse NetMHCIIpan-4.3 output and compare core tracking against our model.

Works on web-server output and standalone output alike -- 4.3 emits the same
column block either way, so this is the parser for the final paper run too.

What is being compared
----------------------
Our register-shift experiment asks: when the peptide moves, does the model
still point at the same 9-mer? Phase2 / Phase3 / no-routing all answer 0.41,
within 2pp, so they cannot validate one another. NetMHCIIpan scans offsets
explicitly, from a different codebase and different training data, so its rate
on the SAME sequences says whether 0.41 is the difficulty of the task or a
defect in ours.

Two metrics, and they are not interchangeable
---------------------------------------------
position_match  the core starts at the same place in the anchor as it did in
                the reference. Defined for every condition. This is the
                offset-level question and the primary metric.
core9_match     the core is literally the same 9-mer string as the reference's.
                Only meaningful where the variant PRESERVES the anchor's
                residues, i.e. shift_flank and flank_resample. core_mutate and
                scramble_all overwrite those residues, so the reference 9-mer
                cannot reappear and the rate is 0 by construction -- not
                evidence of anything. Reported as NA there.

That distinction matters because our own summary got it wrong: register_shift.py
cuts core_9mer out of ``anchor_seq`` rather than ``variant_seq``, so for
core_mutate and scramble_all it reports residues that are absent from the
sequence actually scored. Those conditions' published "same_core" figures
(0.168 / 0.121) are positional coincidence rates wearing a 9-mer label. This
script recomputes our side from variant_seq so both sides answer one question.

Inverted
--------
Kept as a stratum, never dropped. 4.3 can place a core in reverse orientation;
its ``Of`` still locates the core, so position_match stays defined, while a
9-mer string comparison against a forward reference is meaningless. The
inverted RATE is itself a reportable property of the variant set.

Core_Rel
--------
NetMHCIIpan's own confidence that it picked the right register. If it sits low
on our variants, then the external tool is also unsure, and "0.41 is the task,
not the model" rests on more than our single number.

Usage
-----
  python netmhc2pan_parse.py \
      --netmhc-out netmhc2pan_compare/raw/*.txt \
      --variants   reports_register_shift_final/variant_predictions.tsv \
      --out-dir    netmhc2pan_compare
"""

import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd

CONTENT_PRESERVING = ("shift_flank", "flank_resample")


# ---------------------------------------------------------------------------
# allele name mapping (inverse of netmhc2pan_make_input.to_netmhc2pan_name)
# ---------------------------------------------------------------------------
def from_netmhc2pan_name(name):
    """NetMHCIIpan allele name -> our 'DRB1*01:01' / 'DQA1*01:01-DQB1*05:01'."""
    def unflat(tok):
        m = re.match(r"^([A-Z]+\d*)[_]?(\d{2})(\d{2,})$", tok)
        if not m:
            return tok
        return "%s*%s:%s" % (m.group(1), m.group(2), m.group(3))

    n = name.strip()
    if n.startswith("HLA-"):
        n = n[4:]
    if "-" in n:
        return "-".join(unflat(t) for t in n.split("-"))
    return unflat(n.replace("_", ""))


# ---------------------------------------------------------------------------
# output parsing
# ---------------------------------------------------------------------------
def parse_one(path):
    """Read one NetMHCIIpan output file into a DataFrame.

    The format interleaves banner text, dashed rules, per-allele headers and
    trailing summary lines with the data. Rather than guess at line offsets we
    latch onto the most recent header row (first field 'Pos') and keep any
    following line whose first field is an integer and whose field count
    matches that header.
    """
    rows, header = [], None
    with open(path, "r", errors="replace") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if not line.strip() or set(line.strip()) <= {"-", "="}:
                continue
            fields = line.split()
            if fields[0] == "Pos":
                header = fields
                continue
            if header is None or not fields[0].lstrip("-").isdigit():
                continue
            if len(fields) == len(header):
                rows.append(fields)
            elif len(fields) == len(header) + 2 and fields[-2] == "<=":
                # BindLevel arrives as a trailing '<= WB' / '<= SB' pair.
                rows.append(fields[:len(header) - 1] + [" ".join(fields[-2:])])

    if not rows:
        raise ValueError("no data rows parsed from %s "
                         "(is this a NetMHCIIpan output file?)" % path)

    df = pd.DataFrame(rows, columns=header)
    df["__source"] = os.path.basename(path)
    return df


def load_netmhc(patterns):
    paths = sorted({p for pat in patterns for p in glob.glob(pat)})
    if not paths:
        raise SystemExit("no files matched: %s" % " ".join(patterns))
    df = pd.concat([parse_one(p) for p in paths], ignore_index=True)

    for col, dtype in (("Of", int), ("Inverted", int), ("Core_Rel", float)):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Inverted" not in df.columns:
        # Pre-4.3 output has no orientation column; treat everything forward
        # and say so, rather than silently reporting a 0% inverted rate.
        df["Inverted"] = 0
        print("WARNING: no 'Inverted' column -- output predates 4.3. "
              "Inverted stratum is not available.")

    df["HLA"] = df["MHC"].map(from_netmhc2pan_name)
    df = df.rename(columns={"Peptide": "variant_seq"})

    before = len(df)
    df = df.drop_duplicates(subset=["HLA", "variant_seq"])
    if len(df) < before:
        print("dropped %d duplicate (allele, peptide) rows across files"
              % (before - len(df)))
    return df


# ---------------------------------------------------------------------------
# comparison
# ---------------------------------------------------------------------------
def anchor_relative(df, offset_col):
    """Core offset expressed relative to the ANCHOR, not the submitted string.

    shift_flank pads the anchor with real flanking residues, so an offset
    measured against the submitted sequence is shifted by left_flank_n. Without
    this correction a perfectly tracking model looks like it moved.
    """
    return df[offset_col] - df["left_flank_n"].fillna(0).astype(int)


def summarise(df, label, pos_col, core_col):
    """Per-condition tracking rates, with the inverted stratum split out."""
    ref = (df[df.condition == "reference"]
           .set_index("case_id")[[pos_col, core_col]]
           .rename(columns={pos_col: "ref_pos", core_col: "ref_core"}))
    d = df[df.condition != "reference"].join(ref, on="case_id")
    d = d[d.ref_pos.notna()]

    d["position_match"] = d[pos_col] == d.ref_pos
    d["core9_match"] = (d[core_col].notna() & (d[core_col] == d.ref_core))

    out = []
    for (cond, inv), g in d.groupby(["condition", d.Inverted.astype(bool)
                                     if "Inverted" in d else False]):
        n_off = (g.anchor_seq.str.len() - 9 + 1).median()
        out.append({
            "model": label,
            "condition": cond,
            "inverted": bool(inv),
            "n": int(len(g)),
            "position_match": float(g.position_match.mean()),
            # Chance is 1/(number of offsets the anchor admits), so a rate must
            # be read against this and not against an assumed 1/9.
            "chance": float(1.0 / n_off) if n_off and n_off > 0 else np.nan,
            "core9_match": (float(g.core9_match.mean())
                            if cond in CONTENT_PRESERVING and not inv else None),
            "core_rel_median": (float(g.Core_Rel.median())
                                if "Core_Rel" in g else None),
            "core_rel_q25": (float(g.Core_Rel.quantile(0.25))
                             if "Core_Rel" in g else None),
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--netmhc-out", nargs="+", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    ours = pd.read_csv(args.variants, sep="\t")
    ours = ours[ours.condition != "shift_pad"].copy()

    net = load_netmhc(args.netmhc_out)

    # Join NetMHCIIpan's per-(allele, peptide) call onto every condition that
    # peptide appears in. The server scored each peptide against all alleles in
    # its submission; rows outside our pair list fall away here.
    merged = ours.merge(
        net[["HLA", "variant_seq", "Of", "Core", "Core_Rel", "Inverted"]],
        on=["HLA", "variant_seq"], how="left", validate="many_to_one")

    missing = merged.Of.isna().sum()
    if missing:
        print("WARNING: %d/%d of our (allele, peptide) rows got no "
              "NetMHCIIpan call. Check allele names against the server's "
              "MHC_allele_names.txt -- an unrecognised allele is dropped "
              "silently, not reported." % (missing, len(merged)))
    merged.to_csv(os.path.join(args.out_dir, "merged_predictions.tsv"),
                  sep="\t", index=False)

    # --- NetMHCIIpan side -------------------------------------------------
    net_df = merged[merged.Of.notna()].copy()
    net_df["pos"] = anchor_relative(net_df, "Of")
    net_df["core"] = net_df["Core"]
    net_tbl = summarise(net_df, "NetMHCIIpan-4.3", "pos", "core")

    # --- our side, recomputed on the same basis ---------------------------
    # core_idx_tensor is in tensor coordinates; subtracting the tensor offset
    # gives the offset within the submitted sequence, which is what Of is.
    ours["of_var"] = (ours.core_idx_tensor
                      - ours.offset.fillna(0).astype(int))
    ours["pos"] = anchor_relative(ours, "of_var")
    L = ours.variant_seq.str.len()
    inside = (ours.of_var >= 0) & (ours.of_var <= L - 9)
    # Cut from variant_seq, NOT anchor_seq: for core_mutate / scramble_all the
    # anchor no longer describes the sequence that was scored.
    ours["core"] = [s[o:o + 9] if v else None
                    for s, o, v in zip(ours.variant_seq, ours.of_var, inside)]
    ours["Inverted"] = 0
    ours["Core_Rel"] = np.nan
    our_tbl = summarise(ours, "ours(Phase2)", "pos", "core")

    tbl = pd.concat([our_tbl, net_tbl], ignore_index=True)
    tbl.to_csv(os.path.join(args.out_dir, "tracking_comparison.tsv"),
               sep="\t", index=False)

    inv_rate = float(net_df.Inverted.mean()) if len(net_df) else float("nan")
    meta = {
        "n_pairs_ours": int(len(ours)),
        "n_pairs_with_netmhc_call": int(len(net_df)),
        "netmhc_inverted_rate": inv_rate,
        "netmhc_core_rel_median_all": (float(net_df.Core_Rel.median())
                                       if "Core_Rel" in net_df else None),
        "excluded": "shift_pad (tensor-padding artefact, no NetMHCIIpan analogue)",
        "primary_metric": "position_match (anchor-relative core offset)",
        "core9_match_scope": "shift_flank, flank_resample only",
    }
    with open(os.path.join(args.out_dir, "comparison_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    pd.set_option("display.width", 200)
    print()
    print(tbl.to_string(index=False))
    print()
    print("NetMHCIIpan inverted rate: %.3f" % inv_rate)


if __name__ == "__main__":
    main()
