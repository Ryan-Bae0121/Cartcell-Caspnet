"""Task B-2, DeepMHCII's side: score our swap set and report the picked core.

This is the only piece that runs in the clone's interpreter (python 3.9, torch
1.10.2). It is kept thin on purpose: it scores rows and writes indices, and
every judgement about what counts as movement is made back on our side by
``allele_swap_core.shift_stats``, so one implementation decides it for both.

Run it from OUTSIDE the clone, with the clone's path as an argument:

    .../DeepMHCII_clone/.venv39/Scripts/python.exe -I deepmhcii_swap_infer.py \
        --clone .../DeepMHCII_clone/DeepMHCII \
        --swapset reports_swapset.tsv \
        --pseudo reports_swapset_pseudo.tsv \
        --out reports_deepmhcii_swap_picks.tsv

The swap, mechanically
----------------------
Section 5.5 warns that ``MHCIIDataset`` resolves the MHC by name, so a swap has
to change the pseudo-sequence rather than the label. Reading the class settles
how: it takes ``(mhc_name, peptide_seq, mhc_seq, score)`` and encodes the
``mhc_seq`` it is handed. ``get_binding_data`` is what looks the name up, so by
building the list here the sequence is ours to set, and the name is only a
label. Each line of the swap set therefore becomes one tuple carrying the
*swapped* allele's pseudo-sequence.

The core rule
-------------
``main.py``'s ``get_binding_core``: build each model with ``pooling=False``,
average the per-position scores over the models, ``argmax(-1)``. Reused rather
than reimplemented -- the same call, the same ``binding`` padding block -- so
the picks here are the same kind of object as the ones that produced the 29/36.

``--selftest-binding`` scores the 36 labelled rows through this script's own
path and writes those picks too, so they can be diffed against the picks the
real ``--mode binding`` run logged. If the two agree the alignment between a
score index and a peptide index is right; nothing else in this script proves
that, and an off-by-one there would quietly change every number downstream.
"""

import argparse
import os
import sys

import numpy as np


def load_clone(clone):
    """Put the clone on sys.path and import what main.py imports."""
    clone = os.path.abspath(clone)
    if not os.path.isdir(os.path.join(clone, "deepmhcii")):
        raise SystemExit(f"--clone has no deepmhcii package: {clone}")
    # -I keeps this script's own directory off sys.path and we never chdir into
    # the clone, so the clone goes on explicitly and nothing else moves.
    sys.path.insert(0, clone)
    # ruamel.yaml, not pyyaml: that is what main.py uses and what the venv has.
    from ruamel.yaml import YAML
    yaml = YAML(typ="safe")
    from deepmhcii.models import Model
    from deepmhcii.networks import DeepMHCII
    from deepmhcii.datasets import MHCIIDataset
    from torch.utils.data import DataLoader
    return clone, yaml, Model, DeepMHCII, MHCIIDataset, DataLoader


def read_tsv(path, cols):
    rows = []
    with open(path, encoding="utf-8") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        miss = [c for c in cols if c not in head]
        if miss:
            raise SystemExit(f"{path}: missing column(s) {miss}; has {head}")
        idx = [head.index(c) for c in cols]
        for line in fh:
            if not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            rows.append([f[i] for i in idx])
    return rows


def score_positions(data_list, deps, clone, model_cnf, pad_block, batch_size,
                    num_models, start_id):
    """Model-averaged per-position scores, as get_binding_core computes them."""
    _, _, Model, DeepMHCII, MHCIIDataset, DataLoader = deps
    import pathlib
    model_path = pathlib.Path(clone) / model_cnf["path"] / f"{model_cnf['name']}.pt"
    loader = DataLoader(
        MHCIIDataset(data_list, **pad_block), batch_size=batch_size)
    acc = None
    for model_id in range(start_id, start_id + num_models):
        p = model_path.with_stem(f"{model_path.stem}-{model_id}")
        if not p.exists():
            raise SystemExit(f"missing model {p}. --mode train writes these; "
                             "the 5cv checkpoints (-CV*) are not the ones "
                             "binding mode uses.")
        model = Model(DeepMHCII, model_path=p, pooling=False,
                      **model_cnf["model"])
        s = model.predict(loader)
        acc = s if acc is None else acc + s
        print(f"  model {model_id}: scored {s.shape}", flush=True)
        del model
    return acc / num_models


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--clone", required=True)
    ap.add_argument("--model-cnf", default="configure/deepmhcii_cartcell.yaml",
                    help="relative to --clone")
    ap.add_argument("--swapset", default="reports_swapset.tsv")
    ap.add_argument("--pseudo", default="reports_swapset_pseudo.tsv")
    ap.add_argument("--out", default="reports_deepmhcii_swap_picks.tsv")
    ap.add_argument("--num-models", type=int, default=20)
    ap.add_argument("--start-id", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0,
                    help="0 means the config's test batch size")
    ap.add_argument("--pad-block", default="binding",
                    choices=("binding", "padding"),
                    help="which padding block to use; binding is what "
                         "--mode binding uses and what the 29/36 came from")
    ap.add_argument("--selftest-binding",
                    help="also score this binding file (pdb allele seq peptide "
                         "core) through the same path, to check alignment")
    ap.add_argument("--selftest-out", default="reports_deepmhcii_selftest.tsv")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    deps = load_clone(args.clone)
    clone, yaml = deps[0], deps[1]
    with open(os.path.join(clone, args.model_cnf)) as fh:
        model_cnf = yaml.load(fh)
    pad_block = dict(model_cnf[args.pad_block])
    batch_size = args.batch_size or model_cnf["test"]["batch_size"]
    print(f"clone {clone}\nmodel {model_cnf['name']} | pad {args.pad_block} "
          f"{pad_block} | batch {batch_size} | models {args.num_models}",
          flush=True)

    pseudo = dict(read_tsv(args.pseudo, ["allele", "pseudo_sequence"]))
    rows = read_tsv(args.swapset, ["row_idx", "peptide", "allele", "kind"])
    if args.limit:
        rows = rows[:args.limit]
    unknown = sorted({r[2] for r in rows} - set(pseudo))
    if unknown:
        raise SystemExit(f"{len(unknown)} allele(s) in the swap set have no "
                         f"pseudo-sequence: {unknown[:5]}")
    too_long = [r for r in rows if len(r[1]) > pad_block["peptide_len"]]
    if too_long:
        # MHCIIDataset truncates with [:peptide_len] and says nothing.
        raise SystemExit(f"{len(too_long)} peptide(s) are longer than "
                         f"peptide_len {pad_block['peptide_len']} and would be "
                         f"silently truncated, e.g. {too_long[0][1]}")

    # (name, peptide, mhc_seq, score): the sequence is set here, which is the
    # swap. The name rides along only so the row stays identifiable.
    data_list = [(f"{r[0]}|{r[2]}", r[1], pseudo[r[2]], 0.0) for r in rows]
    print(f"rows {len(data_list)} | alleles {len({r[2] for r in rows})}",
          flush=True)

    scores = score_positions(data_list, deps, clone, model_cnf, pad_block,
                             batch_size, args.num_models, args.start_id)
    if len(scores) != len(rows):
        raise SystemExit(f"got {len(scores)} score rows for {len(rows)} inputs")
    core_idx = np.asarray(scores).argmax(-1)

    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("row_idx\tallele\tkind\tcore_idx\tcore\tn_models\n")
        for r, t in zip(rows, core_idx):
            pep, t = r[1], int(t)
            core = pep[t:t + 9] if t + 9 <= len(pep) else ""
            fh.write(f"{r[0]}\t{r[2]}\t{r[3]}\t{t}\t{core}\t{args.num_models}\n")
    print(f"wrote {args.out}", flush=True)

    if args.selftest_binding:
        bind = []
        with open(args.selftest_binding, encoding="utf-8") as fh:
            for line in fh:
                f = line.split()
                if len(f) >= 5:
                    bind.append((f[0], f[3], f[2], f[4]))   # pdb, peptide, seq, core
        print(f"selftest: {len(bind)} binding rows", flush=True)
        dl = [(p, pep, seq, 0.0) for p, pep, seq, _ in bind]
        s = score_positions(dl, deps, clone, model_cnf, pad_block, batch_size,
                            args.num_models, args.start_id)
        t_idx = np.asarray(s).argmax(-1)
        hit = 0
        with open(args.selftest_out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("pdb\tcore\tcore_idx\tlabel\thit\n")
            for (pdb, pep, _, lab), t in zip(bind, t_idx):
                t = int(t)
                core = pep[t:t + 9] if t + 9 <= len(pep) else ""
                hit += core == lab
                fh.write(f"{pdb}\t{core}\t{t}\t{lab}\t{core == lab}\n")
        print(f"selftest: {hit}/{len(bind)} exact; --mode binding logged 29/36. "
              f"Diff {args.selftest_out} against the logged picks before "
              f"believing the swap numbers.", flush=True)


if __name__ == "__main__":
    main()
