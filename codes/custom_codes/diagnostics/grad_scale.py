"""Which head drives the shared trunk? Measure it instead of arguing from coefficients.

The hypothesis under test: Phase3's classification collapse happens because the
BCE term is effectively starved relative to lambda_reg * MSE, so the shared
representation is pulled toward regression. The loss coefficients say the
opposite (1.0 vs 0.5) but a coefficient is not a gradient, so this takes the
actual per-term gradient norm into the shared trunk at the real checkpoints.

Also checks a structural asymmetry found by reading models/phase3.py:
cls_logit = ||v_pos|| - ||v_neg|| with squash giving ||v|| < 1, so the logit is
bounded in (-1, 1) by construction -- while pos_weight 18.71 pushes BCE to want
large positive logits that the architecture cannot emit.
"""

import io
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_provider import DataProvider          # noqa: E402
from losses import Phase2Loss, Phase3Loss       # noqa: E402
from models.phase2 import build_from_config as build2       # noqa: E402
from models.phase3 import build_from_config as build3       # noqa: E402

out = io.open(1, "w", encoding="utf-8", closefd=False)
DEV = "cuda" if torch.cuda.is_available() else "cpu"

CASES = [
    ("phase2", "config/phase2_gpu600.json",
     "reports_phase2_gpu600/checkpoints/phase2_fold0.pt", build2, Phase2Loss),
    ("phase3", "config/phase3_gpu600.json",
     "reports_phase3_gpu600/checkpoints/phase3_fold0.pt", build3, Phase3Loss),
    ("norouting", "config/norouting_gpu600.json",
     "reports_phase3_norouting_gpu600/checkpoints/phase3_fold0.pt", build3, Phase3Loss),
]


def trunk_params(model):
    """Everything both heads share: the encoders and (for Phase3) the routing."""
    keep = ("pep_encoder", "peptide_encoder", "pseudo_encoder", "mhc_encoder",
            "core", "full_proj", "core_proj", "mhc_proj", "routing", "conv")
    return [p for n, p in model.named_parameters()
            if p.requires_grad and any(k in n for k in keep)]


def gnorm(params):
    tot = 0.0
    for p in params:
        if p.grad is not None:
            tot += float(p.grad.detach().pow(2).sum())
    return tot ** 0.5


SEEDS = [0, 1, 2, 3, 4]


def one_pass(model, dp, lam, pw, train_mode, seed):
    """Gradient norms for a single dropout draw (train_mode) or without dropout."""
    torch.manual_seed(seed)
    model.train(train_mode)

    # one reasonably large batch, so the numbers are not a single-batch accident
    b = next(iter(dp.iter_batches(list(range(1024)), batch_size=1024,
                                  shuffle=False)))
    pep, pseudo = b["peptide"].to(DEV), b["pseudo"].to(DEV)
    label, aff = b["label"].to(DEV), b["affinity"].to(DEV)

    o = model(pep, pseudo)
    cls_logit, reg_yhat = o[0], o[1]

    lab = label.view(-1, 1).float()
    af = aff.view(-1, 1).float()
    l_cls = torch.nn.functional.binary_cross_entropy_with_logits(
        cls_logit, lab, pos_weight=torch.tensor(float(pw), device=DEV))
    l_reg = torch.nn.functional.mse_loss(reg_yhat, af)

    tp = trunk_params(model)
    gs = {}
    for tag, term in (("L_cls", l_cls), ("lam*L_reg", lam * l_reg)):
        model.zero_grad(set_to_none=True)
        term.backward(retain_graph=True)
        gs[tag] = (float(term), gnorm(tp))
    return cls_logit.detach(), gs


for name, cfgp, ckpt, build, Loss in CASES:
    cfg = json.load(open(cfgp))
    base = os.path.dirname(os.path.abspath(cfgp))
    rs = lambda q: q if os.path.isabs(q) else os.path.normpath(os.path.join(base, "..", q))
    dp = DataProvider(rs(cfg["train_txt"]), rs(cfg["pseudo_csv"]))
    model = build(cfg).to(DEV)
    model.load_state_dict(torch.load(ckpt, map_location=DEV, weights_only=True))

    pw = dp.pos_weight()
    lam = cfg["lambda_reg"]
    crit = Loss(pw, lam, cfg["entropy_beta"]).to(DEV)

    out.write("\n=== %s  (lambda_reg=%s, pos_weight=%.2f, %s) ===\n"
              % (name, lam, pw, ckpt.split("/")[-1]))

    # The cls_logit range is a claim about the ARCHITECTURE, so read it with
    # dropout off -- that is also the condition every reported metric uses.
    logit, _ = one_pass(model, dp, lam, pw, train_mode=False, seed=0)
    out.write("  cls_logit range (eval, no dropout): [%.4f, %.4f]   mean %.4f"
              "   |  sigmoid(max)=%.3f\n"
              % (float(logit.min()), float(logit.max()), float(logit.mean()),
                 torch.sigmoid(logit.max()).item()))

    # Gradient norms need train mode, which means dropout is live and the
    # numbers move from draw to draw. An unseeded single draw gave 748x / 2.42 /
    # 2.39 on one run and 667x / 5.5 / 5.9 on another -- same conclusion, very
    # different number. So: fixed seeds, and report the spread.
    ratios, cls_sh = [], []
    for sd in SEEDS:
        _, gs = one_pass(model, dp, lam, pw, train_mode=True, seed=sd)
        gc, gr = gs["L_cls"][1], gs["lam*L_reg"][1]
        ratios.append(gc / gr if gr else float("inf"))
        cls_sh.append(100 * gc / (gc + gr) if (gc + gr) else 0.0)
        out.write("  seed %d  L_cls %9.5f g %10.6f | lam*L_reg %9.5f g %10.6f"
                  "   ratio %8.2f   (L_cls %5.1f%% of the two)\n"
                  % (sd, gs["L_cls"][0], gc, gs["lam*L_reg"][0], gr,
                     ratios[-1], cls_sh[-1]))
    out.write("  ratio grad(L_cls)/grad(lam*L_reg) over %d seeds:"
              " median %.2f  min %.2f  max %.2f   |  L_cls share median %.1f%%\n"
              % (len(SEEDS), sorted(ratios)[len(ratios) // 2], min(ratios),
                 max(ratios), sorted(cls_sh)[len(cls_sh) // 2]))
