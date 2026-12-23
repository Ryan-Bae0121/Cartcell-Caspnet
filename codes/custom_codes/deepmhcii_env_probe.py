"""Does this torch build actually run DeepMHCII's ops on an RTX 4090 (sm_89)?

The question is not whether torch imports. DeepMHCII pins torch==1.10.2, whose
CUDA builds predate Ada: their kernels are compiled for sm_86 and below, and
sm_89 is reachable only if the build shipped PTX for the last arch and the
driver JITs it. cuDNN is the part with no PTX fallback, and DeepMHCII's IConv
is a grouped conv1d with groups=batch_size -- a cuDNN path, and an unusual one.

So this probe runs the ops themselves, cheapest first, and reports which one
breaks rather than a verdict on the version.

Run it against a clone without entering that clone:

    python sm89_probe.py --repo <path to DeepMHCII clone>

--repo is optional; without it the probe stops after the generic ops and skips
the real network.
"""

import argparse
import sys
import time
import traceback


def section(name):
    print(f"\n--- {name}")


def attempt(name, fn):
    """Run one op, report, and keep going. Returns True on success."""
    try:
        t0 = time.time()
        detail = fn()
        print(f"  OK    {name}  ({time.time() - t0:.2f}s){'  ' + detail if detail else ''}")
        return True
    except Exception as exc:                                   # noqa: BLE001
        print(f"  FAIL  {name}")
        print(f"        {type(exc).__name__}: {exc}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", help="path to the DeepMHCII clone, to test IConv itself")
    ap.add_argument("--batch", type=int, default=128, help="batch size for IConv")
    args = ap.parse_args()

    import torch

    section("build")
    print(f"  torch            {torch.__version__}")
    print(f"  cuda runtime     {torch.version.cuda}")
    print(f"  cudnn            {torch.backends.cudnn.version()}")
    print(f"  available        {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("\nVERDICT: no CUDA. DeepMHCII hardcodes .cuda(); it cannot run here.")
        return 2

    print(f"  device           {torch.cuda.get_device_name(0)}")
    cap = torch.cuda.get_device_capability(0)
    print(f"  capability       sm_{cap[0]}{cap[1]}")
    archs = torch.cuda.get_arch_list()
    print(f"  built for        {' '.join(archs)}")
    target = f"sm_{cap[0]}{cap[1]}"
    ptx = [a for a in archs if a.startswith("compute_")]
    if target in archs:
        print(f"  -> {target} has native kernels in this build")
    else:
        print(f"  -> no native {target}; PTX shipped: {ptx or 'none'}")
    # Measured 2026-12-23: torch 1.10.2+cu113 lists sm_37..sm_86 + compute_37
    # and runs; torch 2.6.0+cu124 lists sm_50..sm_90 with NO PTX at all and also
    # runs. So this list does not predict what executes on sm_89 -- read it as
    # context, and let the ops below decide.
    print("  (the arch list does not settle this -- the ops below do)")

    section("generic ops")
    ok = True
    ok &= attempt("matmul", lambda: str(tuple(
        (torch.randn(512, 512, device="cuda") @ torch.randn(512, 512, device="cuda")).shape)))
    ok &= attempt("embedding", lambda: str(tuple(
        torch.nn.Embedding(21, 16).cuda()(
            torch.randint(0, 21, (8, 25), device="cuda")).shape)))
    ok &= attempt("conv1d (cuDNN)", lambda: str(tuple(
        torch.nn.Conv1d(16, 32, 3).cuda()(
            torch.randn(8, 16, 25, device="cuda")).shape)))
    ok &= attempt("batchnorm1d", lambda: str(tuple(
        torch.nn.BatchNorm1d(32).cuda()(
            torch.randn(8, 32, 17, device="cuda")).shape)))
    ok &= attempt("einsum (IConv kernel gen)", lambda: str(tuple(
        torch.einsum("nld,okl->nodk",
                     torch.randn(8, 34, 16, device="cuda"),
                     torch.randn(256, 9, 34, device="cuda")).shape)))

    section(f"grouped conv1d, groups={args.batch}  <- the IConv path")

    def grouped():
        bs, emb, L, out_c, k = args.batch, 16, 25, 256, 9
        x = torch.randn(1, bs * emb, L, device="cuda")
        w = torch.randn(bs * out_c, emb, k, device="cuda")
        y = torch.nn.functional.conv1d(x, w, groups=bs)
        torch.cuda.synchronize()
        return str(tuple(y.shape))

    ok &= attempt("F.conv1d grouped", grouped)

    if args.repo:
        section("DeepMHCII network itself")
        sys.path.insert(0, args.repo)
        try:
            from deepmhcii.networks import DeepMHCII
        except Exception:                                      # noqa: BLE001
            print("  FAIL  import deepmhcii.networks")
            traceback.print_exc()
            return 1

        def real_forward():
            # configure/deepmhcii.yaml, with padding.peptide_len raised to 25
            # the way deepmhcii_make_input.py sets it for our peptides.
            net = DeepMHCII(emb_size=16, conv_size=[9, 11, 13, 15],
                            conv_num=[256, 128, 64, 64], conv_off=[3, 2, 1, 0],
                            dropout=0.25, linear_size=[256, 128],
                            peptide_pad=3, mhc_len=34).cuda()
            n_param = sum(p.numel() for p in net.parameters())
            bs = args.batch
            pep = torch.randint(1, 21, (bs, 25 + 2 * 3), device="cuda")
            mhc = torch.randint(1, 21, (bs, 34), device="cuda")
            out = net(pep, mhc)
            loss = torch.nn.MSELoss()(out, torch.rand(bs, device="cuda"))
            loss.backward()
            torch.cuda.synchronize()
            return f"{n_param:,} params, out {tuple(out.shape)}, backward OK"

        ok &= attempt("forward + backward", real_forward)

        def timed_steps():
            net = DeepMHCII(emb_size=16, conv_size=[9, 11, 13, 15],
                            conv_num=[256, 128, 64, 64], conv_off=[3, 2, 1, 0],
                            dropout=0.25, linear_size=[256, 128],
                            peptide_pad=3, mhc_len=34).cuda()
            opt = torch.optim.Adadelta(net.parameters(), lr=0.9, weight_decay=1e-4)
            bs = args.batch
            pep = torch.randint(1, 21, (bs, 31), device="cuda")
            mhc = torch.randint(1, 21, (bs, 34), device="cuda")
            tgt = torch.rand(bs, device="cuda")
            for _ in range(5):                                  # warm up / JIT
                opt.zero_grad(); torch.nn.MSELoss()(net(pep, mhc), tgt).backward(); opt.step()
            torch.cuda.synchronize()
            t0 = time.time()
            n = 30
            for _ in range(n):
                opt.zero_grad(); torch.nn.MSELoss()(net(pep, mhc), tgt).backward(); opt.step()
            torch.cuda.synchronize()
            ms = (time.time() - t0) / n * 1000
            # --mode 5cv: per fold train() takes 4/5 of our 25,628 rows and then
            # holds out 1000 for selection, so 19,502 rows -> 153 steps/epoch at
            # bs=128, x20 epochs x20 ensemble models x5 folds = 306,000 steps.
            # Default train mode: 24,628 rows -> 193 steps x20 x20 = 77,200.
            # Compute only: no DataLoader, no per-epoch valid pass, so the real
            # run is somewhat slower than this.
            cv_h = ms / 1000 * 306_000 / 3600
            tr_h = ms / 1000 * 77_200 / 3600
            return (f"{ms:.1f} ms/step -> 5cv ~{cv_h:.1f} h, "
                    f"train mode ~{tr_h:.1f} h (compute only)")

        attempt("30 timed train steps", timed_steps)

    print()
    print("VERDICT:", "all probed ops run" if ok else "something above FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
