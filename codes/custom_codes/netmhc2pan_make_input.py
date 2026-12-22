"""Build NetMHCIIpan-4.3 submission inputs from the register-shift variant set.

Why this exists
---------------
The register-shift experiment measures how often our model points at the same
9-mer after the peptide moves. Phase2 / Phase3 / no-routing all sit at 0.41,
within 2pp of each other, so they cannot validate one another. NetMHCIIpan-4.3
is the external reference point: an explicit offset scan over the same
sequences, from a different codebase and different training data.

Submission constraints (verified on the DTU service page, 2026-11)
------------------------------------------------------------------
  * max 5000 sequences per submission
  * max 15 alleles per submission   <- the binding constraint here (45 alleles)
  * no stated cap on total predictions

INPUT MODE IS NOT OPTIONAL
--------------------------
Submit as a PEPTIDE list, not FASTA. In FASTA mode NetMHCIIpan chops the input
into overlapping windows of the configured length, which destroys the 1:1
mapping between our variants and its rows. In peptide mode each line is scored
whole and ``Of`` is the core offset inside that line, which is exactly the
quantity we want.

shift_pad is excluded by design: padding position inside a 25-wide tensor is an
artefact of our architecture and has no NetMHCIIpan analogue.

Usage
-----
  python netmhc2pan_make_input.py \
      --variants reports_register_shift_final/variant_predictions.tsv \
      --out-dir  netmhc2pan_compare
"""

import argparse
import os

import pandas as pd

MAX_SEQS_PER_SUBMISSION = 5000
MAX_ALLELES_PER_SUBMISSION = 15


def to_netmhc2pan_name(hla):
    """Our allele label -> NetMHCIIpan-4.3 allele name.

    DR    DRB1*01:01            -> DRB1_0101
    DQ    DQA1*01:01-DQB1*05:01 -> HLA-DQA10101-DQB10501
    DP    DPA1*01:03-DPB1*02:01 -> HLA-DPA10103-DPB10201

    These are the documented 4.x conventions, but they MUST be checked against
    the server's own MHC_allele_names.txt before submitting -- a silently
    unrecognised name is dropped by the server, not reported as an error.
    """
    def flat(s):
        return s.replace("*", "").replace(":", "")

    if "-" in hla:
        a, b = hla.split("-")
        return "HLA-%s-%s" % (flat(a), flat(b))
    gene, rest = hla.split("*", 1)
    return "%s_%s" % (gene, rest.replace(":", ""))


def pack(counts):
    """Greedy pack alleles into submissions under both caps.

    Largest-first, so the allele that could overflow a submission on its own is
    placed while the submission is still empty.
    """
    subs, cur, cur_n = [], [], 0
    for allele, n in counts.items():
        if cur and (cur_n + n > MAX_SEQS_PER_SUBMISSION
                    or len(cur) >= MAX_ALLELES_PER_SUBMISSION):
            subs.append(cur)
            cur, cur_n = [], 0
        cur.append(allele)
        cur_n += n
    if cur:
        subs.append(cur)
    return subs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.variants, sep="\t")
    df = df[df.condition != "shift_pad"].copy()

    # One row per (allele, sequence): that is the unit NetMHCIIpan scores. A
    # sequence reused across conditions or alleles is submitted once per allele
    # and joined back to every condition it belongs to at parse time.
    pairs = (df[["HLA", "variant_seq"]]
             .drop_duplicates()
             .sort_values(["HLA", "variant_seq"])
             .reset_index(drop=True))

    counts = pairs.groupby("HLA").variant_seq.nunique().sort_values(ascending=False)
    subs = pack(counts)

    manifest = []
    for i, alleles in enumerate(subs, start=1):
        sub = pairs[pairs.HLA.isin(alleles)]
        peptides = sorted(sub.variant_seq.unique())

        pep_path = os.path.join(args.out_dir, "submission_%d_peptides.txt" % i)
        with open(pep_path, "w", newline="\n") as fh:
            fh.write("\n".join(peptides) + "\n")

        alle_path = os.path.join(args.out_dir, "submission_%d_alleles.txt" % i)
        names = [to_netmhc2pan_name(a) for a in alleles]
        with open(alle_path, "w", newline="\n") as fh:
            fh.write(",".join(names) + "\n")

        # Peptides are pooled across the submission's alleles, so the server
        # scores every peptide against every selected allele. Rows outside our
        # own (allele, sequence) pairs are discarded at parse time; this column
        # records how much of the job is such overshoot.
        manifest.append({
            "submission": i,
            "n_alleles": len(alleles),
            "n_peptides": len(peptides),
            "n_rows_expected": len(peptides) * len(alleles),
            "n_pairs_wanted": len(sub),
            "alleles_ours": ";".join(alleles),
            "alleles_netmhc2pan": ";".join(names),
        })

    man = pd.DataFrame(manifest)
    man.to_csv(os.path.join(args.out_dir, "submission_manifest.tsv"),
               sep="\t", index=False)

    # The pair list is the join key for the parser.
    pairs.to_csv(os.path.join(args.out_dir, "wanted_pairs.tsv"),
                 sep="\t", index=False)

    print(man[["submission", "n_alleles", "n_peptides",
               "n_rows_expected", "n_pairs_wanted"]].to_string(index=False))
    print("\ntotal pairs wanted: %d" % len(pairs))
    print("sanity: all peptides >=9aa and standard AA only: %s"
          % bool(pairs.variant_seq.str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]{9,}").all()))
    print("\nSubmit as PEPTIDE list, not FASTA.")
    print("Run submission %d first (smallest row count) to check the queue "
          "completes before sending the rest."
          % int(man.loc[man.n_rows_expected.idxmin(), "submission"]))


if __name__ == "__main__":
    main()
