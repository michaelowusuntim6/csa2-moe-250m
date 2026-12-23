# ==============================================================================
# RUNTIME OPTIMISATION VERIFICATION & BENCHMARK
# ==============================================================================
# Verifies grouped MoE GEMM and fused chunked CE against exact PyTorch references
# on the actual GPU, times them, and disables either independently on mismatch
# or regression. Prints one-line timings for the throughput log.
import time
import torch
import torch.nn.functional as F

import csa2_layers
import fused_ce
import fused_ops
from csa2_layers import MoEBlock, MLARMSNorm


def _time_fn(fn, reps=3):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def verify_optimisations(device, dtype=torch.float16):
    device = torch.device(device)
    if device.type != "cuda":
        return "cpu: optimisations default"

    msgs = []
    # ---- 1. Grouped MoE GEMM (real dimensions, 1024-token sample) ----
    try:
        m = MoEBlock(256, 60, 1, 264, 96).to(device=device, dtype=dtype)
        x0 = torch.randn(1024, 256, device=device, dtype=dtype)
        logits = torch.randn(1024, 60, device=device, dtype=dtype)
        tp, ti = torch.topk(F.softmax(logits, -1), 1, -1)
        fi = ti.reshape(-1)
        fw = tp.reshape(-1)
        tok = torch.arange(1024, device=device)

        def run(grouped):
            m.zero_grad(set_to_none=True)
            x = x0.clone().requires_grad_(True)
            y = m._forward_grouped(x, fi, fw, tok) if grouped else m._forward_fallback(x, fi, fw, tok)
            y.sum().backward()
            return y.detach(), {n: p.grad.detach().clone() for n, p in m.named_parameters()
                                if n.startswith("w") and p.grad is not None}

        yg, gg = run(True)
        yf, gf = run(False)
        yerr = (yg.float() - yf.float()).abs().max().item()
        gerr = max((gg[k].float() - gf[k].float()).abs().max().item() for k in gg)
        tg = _time_fn(lambda: run(True))
        tf = _time_fn(lambda: run(False))
        ok = torch.isfinite(yg).all().item() and yerr < 0.05 and gerr < 0.2
        csa2_layers.ENABLE_GROUPED = ok and tg < tf * 1.10
        msgs.append(
            f"groupedMoE={csa2_layers.ENABLE_GROUPED} (fwd+bwd {tg*1e3:.1f}ms vs {tf*1e3:.1f}ms, "
            f"yerr={yerr:.4f}, gerr={gerr:.4f})"
        )
        del m, x0, logits
        torch.cuda.empty_cache()
    except Exception as e:
        csa2_layers.ENABLE_GROUPED = False
        msgs.append(f"groupedMoE=False ({type(e).__name__}: {str(e)[:90]})")

    # ---- 2. Fused chunked linear CE (real vocab, 1024 tokens) ----
    try:
        N, H, V = 1024, 256, 13053
        h0 = torch.randn(N, H, device=device, dtype=dtype, requires_grad=True)
        w0 = torch.randn(V, H, device=device, dtype=dtype, requires_grad=True)
        labels = torch.randint(0, V, (N,), device=device)
        labels[::7] = -100

        def run(fused):
            h = h0.detach().clone().requires_grad_(True)
            w = w0.detach().clone().requires_grad_(True)
            if fused:
                loss = fused_ce.chunked_linear_ce(h, w, labels, 2048)
            else:
                loss = F.cross_entropy(F.linear(h, w).float(), labels, ignore_index=-100)
            loss.backward()
            return loss.detach(), h.grad, w.grad

        lf, dhf, dwf = run(True)
        lp, dhp, dwp = run(False)
        lerr = abs(lf.item() - lp.item())
        derr = max((dhf.float() - dhp.float()).abs().max().item(),
                   (dwf.float() - dwp.float()).abs().max().item())
        tf_ = _time_fn(lambda: run(True))
        tp_ = _time_fn(lambda: run(False))
        ok = torch.isfinite(lf).all().item() and lerr < 1e-2 and derr < 0.05
        # Keep only if numerically exact and no slower than plain CE (VRAM win
        # is only useful if throughput does not regress on this GPU).
        fused_ce.ENABLED = ok and tf_ <= tp_ * 1.05
        msgs.append(
            f"fusedCE={fused_ce.ENABLED} (fwd+bwd {tf_*1e3:.1f}ms vs {tp_*1e3:.1f}ms, "
            f"lerr={lerr:.5f}, derr={derr:.5f})"
        )
        del h0, w0
        torch.cuda.empty_cache()
    except Exception as e:
        fused_ce.ENABLED = False
        msgs.append(f"fusedCE=False ({type(e).__name__}: {str(e)[:90]})")

    # ---- 3. Fused RMSNorm fwd+bwd ----
    try:
        N, D = 4096, 256
        x0 = torch.randn(N, D, device=device, dtype=dtype, requires_grad=True)
        w0 = torch.ones(D, device=device, dtype=dtype, requires_grad=True)
        eps = 1e-5

        def run(fused):
            x = x0.detach().clone().requires_grad_(True)
            w = w0.detach().clone().requires_grad_(True)
            if fused:
                out = fused_ops._FusedRMSNormFn.apply(x, w, eps)
            else:
                xf = x.float()
                out = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w).to(dtype)
            out.sum().backward()
            return out.detach(), x.grad, w.grad

        yf, dxf, dwf = run(True)
        yp, dxp, dwp = run(False)
        oerr = (yf.float() - yp.float()).abs().max().item()
        derr = max((dxf.float() - dxp.float()).abs().max().item(),
                   (dwf.float() - dwp.float()).abs().max().item())
        tf_ = _time_fn(lambda: run(True))
        tp_ = _time_fn(lambda: run(False))
        fused_ops.ENABLED = torch.isfinite(yf).all().item() and oerr < 0.01 and derr < 0.1 and tf_ <= tp_ * 1.15
        msgs.append(
            f"fusedRMSNorm={fused_ops.ENABLED} (fwd+bwd {tf_*1e3:.2f}ms vs {tp_*1e3:.2f}ms, "
            f"oerr={oerr:.5f}, derr={derr:.5f})"
        )
        del x0, w0
        torch.cuda.empty_cache()
    except Exception as e:
        fused_ops.ENABLED = False
        msgs.append(f"fusedRMSNorm=False ({type(e).__name__}: {str(e)[:90]})")

    # ---- 5. Opt-in w13 gate+up fusion (auto-disable if slower/non-finite) ----
    try:
        from config_csa2 import USE_W13_FUSION
        if not USE_W13_FUSION:
            csa2_layers.ENABLE_W13 = False
            msgs.append("w13Fusion=False (default v30 w1/w2)")
        else:
            mb_v30 = MoEBlock(256, 60, 1, 264, 96, use_w13=False).to(device=device, dtype=dtype)
            mb_w13 = MoEBlock(256, 60, 1, 264, 96, use_w13=True).to(device=device, dtype=dtype)
            csa2_layers.ENABLE_W13 = True
            x0 = torch.randn(1024, 256, device=device, dtype=dtype)
            lg = torch.randn(1024, 60, device=device, dtype=dtype)
            tp, ti = torch.topk(F.softmax(lg, -1), 1, -1)
            fi, fw, tok = ti.reshape(-1), tp.reshape(-1), torch.arange(1024, device=device)
            scaler = torch.amp.GradScaler("cuda", init_scale=2**12, enabled=(dtype == torch.float16))

            def _bench_moe(mb):
                def run():
                    mb.zero_grad(set_to_none=True)
                    x = x0.clone().requires_grad_(True)
                    y = mb._forward_grouped(x, fi, fw, tok)
                    scaler.scale(y.sum()).backward()
                    scaler.unscale_(torch.optim.SGD(mb.parameters(), lr=0.01))
                    return y.detach(), all(torch.isfinite(p.grad).all().item()
                                           for p in mb.parameters() if p.grad is not None)
                return run

            r_v30 = _time_fn(_bench_moe(mb_v30))
            r_w13 = _time_fn(_bench_moe(mb_w13))
            y_w13, finite_w13 = _bench_moe(mb_w13)()
            csa2_layers.ENABLE_W13 = bool(finite_w13) and r_w13 < r_v30 * 0.98
            msgs.append(f"w13Fusion={csa2_layers.ENABLE_W13} ({r_w13*1e3:.1f}ms vs {r_v30*1e3:.1f}ms, finite={finite_w13})")
            del mb_v30, mb_w13, x0, lg
            torch.cuda.empty_cache()
    except Exception as e:
        csa2_layers.ENABLE_W13 = False
        msgs.append(f"w13Fusion=False ({type(e).__name__}: {str(e)[:90]})")

    return " | ".join(msgs)
