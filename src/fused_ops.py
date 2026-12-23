# ==============================================================================
# FUSED ELEMENTWISE KERNELS FOR T4 (sm75 MMA backend)
# ==============================================================================
# Fused RMSNorm forward+backward in Triton (matches Liger-Kernel design): one
# kernel stores rstd and writes output; backward recomputes dx per row with a
# Triton kernel and reduces dw in one op. Avoids ~6 PyTorch elementwise kernels
# per RMSNorm call (40 RMSNorm calls/step across 20 layers).
import torch

try:
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception:
    class _Stub:
        def jit(self, fn):
            return fn
    triton = _Stub()
    tl = None
    _TRITON_OK = False

ENABLED = True  # runtime verification can disable


@triton.jit
def _rmsnorm_fwd_kernel(X, W, Y, RSTD, D: tl.constexpr, eps, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    x = tl.load(X + row * D + d, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + d, mask=mask, other=0.0).to(tl.float32)
    rstd = 1.0 / tl.sqrt(tl.sum(x * x, 0) / D + eps)
    y = x * rstd * w
    tl.store(Y + row * D + d, y.to(Y.dtype.element_ty), mask=mask)
    tl.store(RSTD + row, rstd)


@triton.jit
def _rmsnorm_bwd_kernel(dY, X, W, RSTD, dX, D: tl.constexpr, BLOCK_D: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK_D)
    mask = d < D
    dy = tl.load(dY + row * D + d, mask=mask, other=0.0).to(tl.float32)
    x = tl.load(X + row * D + d, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + d, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + row)
    xhat = x * rstd
    c = tl.sum(dy * w * xhat, 0) / D
    dx = rstd * (dy * w - xhat * c)
    tl.store(dX + row * D + d, dx.to(dX.dtype.element_ty), mask=mask)


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        shape = x.shape
        x2 = x.reshape(-1, shape[-1]).contiguous()
        D = x2.shape[1]
        block_d = triton.next_power_of_2(D)
        y = torch.empty_like(x2)
        rstd = torch.empty((x2.shape[0],), dtype=torch.float32, device=x.device)
        _rmsnorm_fwd_kernel[(x2.shape[0],)](
            x2, weight.contiguous(), y, rstd, D=D, eps=eps,
            BLOCK_D=block_d, num_warps=4,
        )
        ctx.save_for_backward(x2, weight, rstd)
        ctx.eps = eps
        return y.view(shape)

    @staticmethod
    def backward(ctx, dy):
        x2, weight, rstd = ctx.saved_tensors
        D = x2.shape[1]
        block_d = triton.next_power_of_2(D)
        dy2 = dy.reshape(-1, D).contiguous()
        dx = torch.empty_like(x2)
        _rmsnorm_bwd_kernel[(x2.shape[0],)](
            dy2, x2, weight, rstd, dx, D=D, BLOCK_D=block_d, num_warps=4,
        )
        dw = (dy2.float() * x2.float() * rstd[:, None]).sum(0).to(weight.dtype)
        return dx.view(dy.shape), dw, None


def fused_rmsnorm(x, weight, eps=1e-5):
    if not _TRITON_OK or not ENABLED or x.device.type != "cuda":
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight).to(x.dtype)
    return _FusedRMSNormFn.apply(x, weight, eps)
