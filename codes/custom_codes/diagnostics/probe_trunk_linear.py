"""Linear probe: did capsule training damage the shared representation, or only its readout?

Two hypotheses for Phase3's classification deficit:

  (A) readout only -- the trunk is fine, but cls_logit = ||v_pos|| - ||v_neg||
      with squash is bounded in (-1,1) and cannot satisfy a BCE with
      pos_weight 18.71, so the classification METRIC suffers.
  (B) representation damaged -- the saturated loss keeps pushing gradients
      through the shared trunk and degrades the representation itself.

A frozen-trunk linear probe separates them. The probe target is the
warm-started trunk output concat(full_vec, core_vec, mhc_vec): precisely the
part copied from Phase2 by warm_start_from_phase2 (pep_stem / core /
pseudo_encoder). The projections and routing are NOT warm-started -- they are
random at epoch 0 -- so probing `primary` or `v` would confound representation
drift with an untrained projection.

Epoch 0 of Phase3 therefore has, by construction, exactly Phase2's trunk. The
comparison is that trunk versus the same trunk after 600 epochs of capsule
training.

The probe trains on all training rows and is scored on the held-out test set,
the same 6407 rows every other number in 5.10 uses. The backbone saw 4/5 of the
probe's training rows, which is mildly optimistic -- but identically so in both
conditions, so the DIFFERENCE is what this measures.
"""

import io
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from data_provider import DataProvider                      # noqa: E402
from models.phase3 import build_from_config, warm_start_from_phase2  # noqa: E402

out = io.open(1, "w", encoding="utf-8", closefd=False)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
cfg = json.load(open("config/phase3_gpu600.json"))

# TRUNK_SET switches the run set.  It moves BOTH ends of the drift together --
# the warm-start source (Phase2 fold k) and the trained Phase3 trunk -- because
# a drift measured from one run's warm-start to another run's final trunk would
# put two different training draws on the two ends of one difference.
# Default gpu600 so the published numbers reproduce unchanged.
TRUNK_SET = os.environ.get("TRUNK_SET", "gpu600")
_suf = "gpu600" if TRUNK_SET == "gpu600" else TRUNK_SET
P2_CKPT = "reports_phase2_%s/checkpoints/phase2_fold%%d.pt" % _suf
P3_CKPT = "reports_phase3_%s/checkpoints/phase3_fold%%d.pt" % _suf
for _p in (P2_CKPT, P3_CKPT):
    for _k in range(5):
        if not os.path.exists(_p % _k):
            raise SystemExit("missing trunk checkpoint: %s" % (_p % _k))
out.write("TRUNK_SET=%s\n  warm-start source: %s\n  trained trunk:     %s\n\n"
          % (TRUNK_SET, P2_CKPT, P3_CKPT))


def rs(q):
    return q if os.path.isabs(q) else os.path.normpath(os.path.join(".", q))


train_dp = DataProvider(rs(cfg["train_txt"]), rs(cfg["pseudo_csv"]))
test_dp = DataProvider(rs(cfg["test_txt"]), rs(cfg["pseudo_csv"]))


@torch.no_grad()
def trunk_feats(model, dp):
    """concat(full_vec, core_vec, mhc_vec) -- the warm-started shared trunk."""
    model.eval()
    F, Y = [], []
    for b in dp.iter_batches(list(range(len(dp.labels))), batch_size=512):
        pep, ps = b["peptide"].to(DEV), b["pseudo"].to(DEV)
        pep_feat = model.pep_stem(pep)
        mhc_vec = model.pseudo_encoder(ps)
        core_vec, _ = model.core(pep_feat, mhc_vec)
        full_vec = model.full_pool(pep_feat).squeeze(2)
        F.append(torch.cat([full_vec, core_vec, mhc_vec], dim=1).cpu().numpy())
        Y.append(b["label"].numpy())
    return np.concatenate(F), np.concatenate(Y)


def probe(model):
    Xtr, ytr = trunk_feats(model, train_dp)
    Xte, yte = trunk_feats(model, test_dp)
    sc = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0)
    lr.fit(sc.transform(Xtr), ytr)
    s = lr.decision_function(sc.transform(Xte))
    return roc_auc_score(yte, s), average_precision_score(yte, s), Xte.shape[1]


rows = []
for k in range(5):
    m = build_from_config(cfg).to(DEV)

    # epoch 0: Phase3 as the run actually initialised it -- Phase2's trunk copied in
    p2 = torch.load(P2_CKPT % k, map_location=DEV, weights_only=True)
    copied = warm_start_from_phase2(m, p2)
    a0, p0, dim = probe(m)

    # final: the same trunk after 600 epochs of capsule training
    m.load_state_dict(torch.load(P3_CKPT % k, map_location=DEV,
                                 weights_only=True))
    a1, p1, _ = probe(m)

    rows.append((k, a0, p0, a1, p1))
    out.write("fold %d  warm-start trunk: AUROC %.4f AUPRC %.4f  ->  "
              "after 600ep: AUROC %.4f AUPRC %.4f   (dAUROC %+.4f dAUPRC %+.4f)\n"
              % (k, a0, p0, a1, p1, a1 - a0, p1 - p0))
    if k == 0:
        out.write("        probe dim %d | warm-started tensors copied: %d\n"
                  % (dim, len(copied)))

A0 = np.mean([r[1] for r in rows]); P0 = np.mean([r[2] for r in rows])
A1 = np.mean([r[3] for r in rows]); P1 = np.mean([r[4] for r in rows])
out.write("\nmean over 5 folds\n")
out.write("  warm-start trunk (= Phase2)  AUROC %.4f  AUPRC %.4f\n" % (A0, P0))
out.write("  after 600ep capsule training AUROC %.4f  AUPRC %.4f\n" % (A1, P1))
out.write("  drift                        AUROC %+.4f  AUPRC %+.4f\n" % (A1 - A0, P1 - P0))

# Persist FULL PRECISION.  Operating rule 4: a downstream comparison of two run
# sets must subtract unrounded values, not the 4-decimal text above.
_jp = os.environ.get("PROBE_JSON")
if _jp:
    json.dump({"trunk_set": TRUNK_SET,
               "trunks": {"phase2_warm_start": P2_CKPT,
                          "phase3_final": P3_CKPT},
               "per_fold": [{"fold": r[0], "warm_start_auroc": r[1],
                             "warm_start_auprc": r[2], "final_auroc": r[3],
                             "final_auprc": r[4],
                             "drift_auroc": r[3] - r[1],
                             "drift_auprc": r[4] - r[2]} for r in rows],
               "perfold_mean": {"warm_start_auroc": float(A0),
                                "warm_start_auprc": float(P0),
                                "final_auroc": float(A1),
                                "final_auprc": float(P1),
                                "drift_auroc": float(A1 - A0),
                                "drift_auprc": float(P1 - P0)}},
              open(_jp, "w"), indent=1, sort_keys=True)
    out.write("  full-precision JSON: %s\n" % _jp)
