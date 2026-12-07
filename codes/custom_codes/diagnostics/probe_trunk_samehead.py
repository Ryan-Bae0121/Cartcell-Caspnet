"""Same-capacity head on a frozen trunk: is Phase3's classification deficit in the readout?

The linear probe showed Phase3's trunk is as separable as Phase2's, and that
Phase3's own cls_logit = ||v_pos|| - ||v_neg|| readout scores 0.082 AUROC BELOW
a linear probe on its own features. But a linear probe is a different readout
family, so it cannot by itself attribute the Phase2-vs-Phase3 gap to the readout.

This gives both trunks the IDENTICAL readout: Phase2's exact head
(Linear(192,128) - LeakyReLU - Dropout(.5) - Linear(128,128) - LeakyReLU -
Dropout(.5) - Linear(128,1)) on Phase2's exact input cat([core_vec, mhc_vec]),
trained with the same weighted BCE (pos_weight 18.71) while the trunk stays
frozen. A second variant feeds Phase3's full trunk cat([full_vec, core_vec,
mhc_vec]) so Phase3 is not denied a feature its own readout sees.

Checkpoints are each model's OWN primary (AUPRC-selected) checkpoint, matched
per fold, and everything is reported per fold -- never per-fold probe against a
5-fold ensemble, which is the error this replaces.

  Phase3 trunk + Phase2 head reaches Phase2's level -> readout-only deficit.
  It stalls near Phase3's own level                 -> the trunk really holds less.
"""

import io
import json
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from data_provider import DataProvider                              # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from models.phase2 import build_from_config as build2               # noqa: E402
from models.phase3 import build_from_config as build3               # noqa: E402

out = io.open(1, "w", encoding="utf-8", closefd=False)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
c2 = json.load(open("config/phase2_gpu600.json"))
c3 = json.load(open("config/phase3_gpu600.json"))

train_dp = DataProvider(c2["train_txt"], c2["pseudo_csv"])
test_dp = DataProvider(c2["test_txt"], c2["pseudo_csv"])
PW = float(train_dp.pos_weight())


@torch.no_grad()
def feats(model, dp, use_full):
    model.eval()
    F = []
    for b in dp.iter_batches(list(range(len(dp.labels))), batch_size=512):
        pep, ps = b["peptide"].to(DEV), b["pseudo"].to(DEV)
        pf = model.pep_stem(pep)
        mhc = model.pseudo_encoder(ps)
        core, _ = model.core(pf, mhc)
        parts = [core, mhc]
        if use_full:
            pool = getattr(model, "full_pool", None)
            full = (pool(pf).squeeze(2) if pool is not None
                    else nn.functional.adaptive_avg_pool1d(pf, 1).squeeze(2))
            parts = [full] + parts
        F.append(torch.cat(parts, dim=1).cpu())
    return torch.cat(F)


NORM = os.environ.get("HEAD_NORM", "none")


def phase2_head(din, hidden=128, dropout=0.5):
    """Phase2's head verbatim. With HEAD_NORM=ln a LayerNorm is prepended, so a
    feature-scale difference between the two trunks cannot masquerade as a
    difference in how much classification information they hold."""
    pre = [nn.LayerNorm(din)] if NORM == "ln" else []
    return nn.Sequential(
        *pre,
        nn.Linear(din, hidden), nn.LeakyReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, hidden), nn.LeakyReLU(), nn.Dropout(dropout),
        nn.Linear(hidden, 1))


def train_head(Xtr, ytr, Xva, yva, Xte, yte, seed, epochs=300):
    torch.manual_seed(seed)
    head = phase2_head(Xtr.shape[1]).to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=2e-4, weight_decay=1e-6)
    pw = torch.tensor(PW, device=DEV)
    Xtr_d, ytr_d = Xtr.to(DEV), torch.tensor(ytr, device=DEV).float().view(-1, 1)
    best = (-1.0, None)
    n = len(Xtr_d)
    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n - 31, 512):
            idx = perm[i:i + 512]
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                head(Xtr_d[idx]), ytr_d[idx], pos_weight=pw)
            loss.backward()
            opt.step()
        if ep % 5 == 0 or ep == epochs - 1:
            head.eval()
            with torch.no_grad():
                sv = head(Xva.to(DEV)).cpu().numpy().ravel()
            ap = average_precision_score(yva, sv)
            if ap > best[0]:
                with torch.no_grad():
                    st = head(Xte.to(DEV)).cpu().numpy().ravel()
                best = (ap, st)
    return roc_auc_score(yte, best[1]), average_precision_score(yte, best[1])


yte = test_dp.labels
kf = KFold(n_splits=5, shuffle=True, random_state=c2["seed"])
folds = list(kf.split(np.arange(len(train_dp.labels))))

# The head carries two Dropout(.5) layers and a random init, so a single draw is
# a sample, not a measurement. The gradient-scale probe reported 667x from one
# unseeded draw and did not reproduce (median 1.60, range [0.30, 129]); that is
# the error this guards against. Features are extracted once per (case, fold) --
# eval mode, no dropout, fully deterministic -- and only the head training
# repeats, so extra seeds are nearly free.
SEEDS = [0, 1, 2, 3, 4]

# Which TRUNK training draw to probe. The head seeds measure head variance;
# the trunk was a single draw, so the probe's numbers carried no denominator
# for trunk training variance. TRUNK_SET=rep2 points the same probe at the
# replicate's trunks, which fills that in. Default stays gpu600 so the
# published numbers reproduce. Both arms move together or not at all: probing
# a replicate Phase3 trunk against an original Phase2 trunk would put two
# different training draws on the two sides of one gap.
TRUNK_SET = os.environ.get("TRUNK_SET", "gpu600")
_suf = "gpu600" if TRUNK_SET == "gpu600" else TRUNK_SET
P2_CKPT = "reports_phase2_%s/checkpoints/phase2_fold%%d.pt" % _suf
P3_CKPT = "reports_phase3_%s/checkpoints/phase3_fold%%d.pt" % _suf

CASES = [
    ("Phase2 trunk + Phase2 head", c2, build2, P2_CKPT, False),
    ("Phase3 trunk + Phase2 head", c3, build3, P3_CKPT, False),
    ("Phase3 trunk(+full) + Phase2 head", c3, build3, P3_CKPT, True),
]

out.write("TRUNK_SET=%s  HEAD_NORM=%s\n" % (TRUNK_SET, NORM))
out.write("  trunks: %s | %s\n\n" % (P2_CKPT, P3_CKPT))
for _p in (P2_CKPT, P3_CKPT):
    for _k in range(5):
        if not os.path.exists(_p % _k):
            raise SystemExit("missing trunk checkpoint: %s" % (_p % _k))

summary = {}

for tag, cfg, build, ckpt_fmt, use_full in CASES:
    # per_seed[s] = list of (auroc, auprc) over the 5 folds for that head seed
    per_seed = {s: [] for s in SEEDS}
    for k in range(5):
        m = build(cfg).to(DEV)
        m.load_state_dict(torch.load(ckpt_fmt % k, map_location=DEV,
                                     weights_only=True))
        Ftr = feats(m, train_dp, use_full)
        Fte = feats(m, test_dp, use_full)
        if k == 0:
            out.write("  %-34s feature scale: mean|x| %.4f  std %.4f  "
                      "rownorm %.3f  (dim %d)\n"
                      % (tag, Ftr.abs().mean(), Ftr.std(),
                         Ftr.norm(dim=1).mean(), Ftr.shape[1]))
        tr, va = folds[k]
        for s in SEEDS:
            a, p = train_head(Ftr[tr], train_dp.labels[tr],
                              Ftr[va], train_dp.labels[va], Fte, yte, seed=s)
            per_seed[s].append((a, p))
        out.write("  %-34s fold %d  AUROC %s | AUPRC %s\n"
                  % (tag, k,
                     " ".join("%.4f" % per_seed[s][k][0] for s in SEEDS),
                     " ".join("%.4f" % per_seed[s][k][1] for s in SEEDS)))

    # One number per seed = the per-fold mean for that seed. The spread across
    # seeds is the uncertainty that a single draw hides.
    As = [float(np.mean([r[0] for r in per_seed[s]])) for s in SEEDS]
    Ps = [float(np.mean([r[1] for r in per_seed[s]])) for s in SEEDS]
    summary[tag] = (As, Ps)
    out.write("%-36s per-fold mean by seed: AUROC %s | AUPRC %s\n"
              % (tag, " ".join("%.4f" % x for x in As),
                 " ".join("%.4f" % x for x in Ps)))
    out.write("%-36s AUROC %.4f [%.4f, %.4f]   AUPRC %.4f [%.4f, %.4f]"
              "   (mean over %d seeds [min, max])\n\n"
              % (tag, np.mean(As), min(As), max(As),
                 np.mean(Ps), min(Ps), max(Ps), len(SEEDS)))

# The gap is the quantity the document actually claims, so bound IT across
# seeds, not just each side separately: pair the seeds, since a seed that makes
# one head lucky need not make the other lucky.
k2 = "Phase2 trunk + Phase2 head"
k3 = "Phase3 trunk + Phase2 head"
if k2 in summary and k3 in summary:
    dA = [summary[k2][0][i] - summary[k3][0][i] for i in range(len(SEEDS))]
    dP = [summary[k2][1][i] - summary[k3][1][i] for i in range(len(SEEDS))]
    out.write("GAP Phase2 - Phase3 trunk, same head, seed-paired:\n")
    out.write("  AUROC  %s   -> mean %+.4f [%+.4f, %+.4f]\n"
              % (" ".join("%+.4f" % x for x in dA), np.mean(dA),
                 min(dA), max(dA)))
    out.write("  AUPRC  %s   -> mean %+.4f [%+.4f, %+.4f]\n"
              % (" ".join("%+.4f" % x for x in dP), np.mean(dP),
                 min(dP), max(dP)))
    out.write("  sign stable across seeds: AUROC %s  AUPRC %s\n"
              % (all(x > 0 for x in dA) or all(x < 0 for x in dA),
                 all(x > 0 for x in dP) or all(x < 0 for x in dP)))

# Persist FULL PRECISION. The text block above rounds to 4 decimals, and
# operating rule 4 forbids computing a difference from displayed values: a
# downstream script that wants the trunk-draw shift (rep2 minus gpu600 at the
# same head seed) must subtract the unrounded per-seed means, not these.
_jp = os.environ.get("PROBE_JSON")
if _jp:
    json.dump({"trunk_set": TRUNK_SET,
               "head_norm": os.environ.get("HEAD_NORM", "none"),
               "seeds": SEEDS,
               "trunks": {"phase2": P2_CKPT, "phase3": P3_CKPT},
               "per_seed_perfold_mean": {
                   t: {"auroc": summary[t][0], "auprc": summary[t][1]}
                   for t in summary},
               "gap_phase2_minus_phase3_by_seed": {
                   "auroc": dA, "auprc": dP}},
              open(_jp, "w"), indent=1, sort_keys=True)
    out.write("  full-precision JSON: %s\n" % _jp)
