# ==============================================================================
# CUSTOM SPARSE-ATTENTION KERNELS (Triton, flash-style forward + backward)
# ==============================================================================
# One fused pair of kernels handles all CSA2 modes:
#   - full / SWA : SEL_LEN=0, CAUSAL=True, optional sliding WINDOW
#   - reuse/reindex: SEL_LEN=topk cached INT8 K/V prefix + causal local chunk
# MLA's asymmetric head dims (q/k=64, v=8) are supported directly. No O(S^2)
# score matrix is materialised in either forward or backward. Full autograd is
# implemented via a torch.autograd.Function + two backward kernels (dQ and dK/dV).
# A one-time runtime self-check compares forward + gradients against SDPA and
# falls back to SDPA if Triton is unavailable or mismatched.
import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception:
    class _TritonStub:
        def jit(self, fn):
            return fn
    triton = _TritonStub()
    tl = None
    _TRITON_OK = False

try:
    from config_csa2 import USE_TRITON_ATTN
except Exception:
    USE_TRITON_ATTN = False
ENABLE_TRITON = bool(USE_TRITON_ATTN)  # opt-in; verify_triton_backend() can toggle


@triton.jit
def _fwd_kernel(
    Q, K, V, O, LSE, PAD,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    stride_pb, stride_pm,
    S_Q, S_K, SEL_LEN, SCALE,
    H: tl.constexpr,
    CAUSAL: tl.constexpr,
    WINDOW: tl.constexpr,
    HAS_PAD: tl.constexpr,
    DQ: tl.constexpr,
    DV_REAL: tl.constexpr,
    DV_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid % NUM_M
    pid_bh = pid // NUM_M
    b = pid_bh // H
    h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV_PAD)
    q = tl.load(
        Q + b * stride_qb + h * stride_qh
        + offs_m[:, None] * stride_qm + offs_dq[None, :] * stride_qd,
        mask=(offs_m[:, None] < S_Q), other=0.0,
    ).to(tl.float16)

    m_i = tl.full([BLOCK_M], -1.0e6, dtype=tl.float32)
    l_i = tl.full([BLOCK_M], 0.0, dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, DV_PAD], dtype=tl.float32)

    n_start_min = 0  # cached prefix starts at 0 when SEL_LEN > 0
    if WINDOW > 0:
        n_start_min = tl.maximum(n_start_min, SEL_LEN + pid_m * BLOCK_M - WINDOW + 1)
    n_start_max = S_K
    if CAUSAL:
        n_start_max = tl.minimum(n_start_max, SEL_LEN + tl.minimum(S_Q, (pid_m + 1) * BLOCK_M))

    for n_start in range(n_start_min, n_start_max, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        j = offs_n - SEL_LEN
        is_cur = offs_n >= SEL_LEN
        cur_ok = is_cur & (offs_n < S_K) & (j >= 0) & (j < S_Q)
        if CAUSAL:
            cur_ok = cur_ok & (j <= offs_m[:, None])
        if WINDOW > 0:
            cur_ok = cur_ok & (j >= offs_m[:, None] - WINDOW + 1)
        if HAS_PAD:
            j_safe = tl.minimum(tl.maximum(j, 0), S_Q - 1)
            pad = tl.load(
                PAD + b * stride_pb + j_safe * stride_pm,
                mask=(j >= 0) & (j < S_Q) & is_cur,
                other=1,
            )
            cur_ok = cur_ok & (pad[None, :] == 1)
        allowed = ((~is_cur) & (offs_n < SEL_LEN) & (offs_n < S_K)) | cur_ok

        k = tl.load(
            K + b * stride_kb + h * stride_kh
            + offs_n[:, None] * stride_kn + offs_dq[None, :] * stride_kd,
            mask=(offs_n[:, None] < S_K), other=0.0,
        ).to(tl.float16)
        v = tl.load(
            V + b * stride_vb + h * stride_vh
            + offs_n[:, None] * stride_vn + offs_dv[None, :] * stride_vd,
            mask=(offs_n[:, None] < S_K) & (offs_dv[None, :] < DV_REAL), other=0.0,
        ).to(tl.float16)

        qk = tl.dot(q, tl.trans(k)) * SCALE
        qk = tl.where(allowed, qk, -1.0e9)
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new

    acc = acc / tl.maximum(l_i, 1.0e-6)[:, None]
    tl.store(
        O + b * stride_ob + h * stride_oh
        + offs_m[:, None] * stride_om + offs_dv[None, :] * stride_od,
        acc.to(O.dtype.element_ty),
        mask=(offs_m[:, None] < S_Q) & (offs_dv[None, :] < DV_REAL),
    )
    lse = m_i + tl.log(tl.maximum(l_i, 1.0e-6))
    tl.store(
        LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm,
        lse, mask=(offs_m < S_Q),
    )


@triton.jit
def _bwd_dq_kernel(
    Q, K, V, O, dO, LSE, dQ, PAD,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    stride_pb, stride_pm,
    S_Q, S_K, SEL_LEN, SCALE,
    H: tl.constexpr, CAUSAL: tl.constexpr, WINDOW: tl.constexpr,
    HAS_PAD: tl.constexpr, DQ: tl.constexpr, DV_REAL: tl.constexpr,
    DV_PAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_m = pid % NUM_M
    pid_bh = pid // NUM_M
    b = pid_bh // H
    h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV_PAD)
    q = tl.load(Q + b * stride_qb + h * stride_qh
                + offs_m[:, None] * stride_qm + offs_dq[None, :] * stride_qd,
                mask=(offs_m[:, None] < S_Q), other=0.0).to(tl.float16)
    do = tl.load(dO + b * stride_ob + h * stride_oh
                 + offs_m[:, None] * stride_om + offs_dv[None, :] * stride_od,
                 mask=(offs_m[:, None] < S_Q) & (offs_dv[None, :] < DV_REAL), other=0.0).to(tl.float16)
    o = tl.load(O + b * stride_ob + h * stride_oh
                + offs_m[:, None] * stride_om + offs_dv[None, :] * stride_od,
                mask=(offs_m[:, None] < S_Q) & (offs_dv[None, :] < DV_REAL), other=0.0).to(tl.float32)
    delta = tl.sum(do.to(tl.float32) * o, 1)
    lse = tl.load(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm,
                  mask=(offs_m < S_Q), other=0.0)
    dq = tl.zeros([BLOCK_M, DQ], dtype=tl.float32)

    n_start_min = 0
    if WINDOW > 0:
        n_start_min = tl.maximum(n_start_min, SEL_LEN + pid_m * BLOCK_M - WINDOW + 1)
    n_start_max = S_K
    if CAUSAL:
        n_start_max = tl.minimum(n_start_max, SEL_LEN + tl.minimum(S_Q, (pid_m + 1) * BLOCK_M))

    for n_start in range(n_start_min, n_start_max, BLOCK_N):
        offs_n = n_start + tl.arange(0, BLOCK_N)
        j = offs_n - SEL_LEN
        is_cur = offs_n >= SEL_LEN
        cur_ok = is_cur & (offs_n < S_K) & (j >= 0) & (j < S_Q)
        if CAUSAL:
            cur_ok = cur_ok & (j <= offs_m[:, None])
        if WINDOW > 0:
            cur_ok = cur_ok & (j >= offs_m[:, None] - WINDOW + 1)
        if HAS_PAD:
            j_safe = tl.minimum(tl.maximum(j, 0), S_Q - 1)
            pad = tl.load(PAD + b * stride_pb + j_safe * stride_pm,
                          mask=(j >= 0) & (j < S_Q) & is_cur, other=1)
            cur_ok = cur_ok & (pad[None, :] == 1)
        allowed = ((~is_cur) & (offs_n < SEL_LEN) & (offs_n < S_K)) | cur_ok

        k = tl.load(K + b * stride_kb + h * stride_kh
                    + offs_n[:, None] * stride_kn + offs_dq[None, :] * stride_kd,
                    mask=(offs_n[:, None] < S_K), other=0.0).to(tl.float16)
        v = tl.load(V + b * stride_vb + h * stride_vh
                    + offs_n[:, None] * stride_vn + offs_dv[None, :] * stride_vd,
                    mask=(offs_n[:, None] < S_K) & (offs_dv[None, :] < DV_REAL), other=0.0).to(tl.float16)

        qk = tl.where(allowed, tl.dot(q, tl.trans(k)) * SCALE, -1.0e9)
        p = tl.exp(qk - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None]) * SCALE
        dq += tl.dot(ds.to(tl.float16), k)

    tl.store(dQ + b * stride_qb + h * stride_qh
             + offs_m[:, None] * stride_qm + offs_dq[None, :] * stride_qd,
             dq.to(dQ.dtype.element_ty), mask=(offs_m[:, None] < S_Q))


@triton.jit
def _bwd_dkdv_kernel(
    Q, K, V, O, dO, LSE, dK, dV, PAD,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    stride_lb, stride_lh, stride_lm,
    stride_pb, stride_pm,
    S_Q, S_K, SEL_LEN, SCALE,
    H: tl.constexpr, CAUSAL: tl.constexpr, WINDOW: tl.constexpr,
    HAS_PAD: tl.constexpr, DQ: tl.constexpr, DV_REAL: tl.constexpr,
    DV_PAD: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    NUM_M: tl.constexpr,
):
    pid = tl.program_id(0)
    pid_n = pid % tl.cdiv(S_K, BLOCK_N)
    pid_bh = pid // tl.cdiv(S_K, BLOCK_N)
    b = pid_bh // H
    h = pid_bh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    j = offs_n - SEL_LEN
    is_cur = offs_n >= SEL_LEN
    offs_dq = tl.arange(0, DQ)
    offs_dv = tl.arange(0, DV_PAD)
    k = tl.load(K + b * stride_kb + h * stride_kh
                + offs_n[:, None] * stride_kn + offs_dq[None, :] * stride_kd,
                mask=(offs_n[:, None] < S_K), other=0.0).to(tl.float16)
    v = tl.load(V + b * stride_vb + h * stride_vh
                + offs_n[:, None] * stride_vn + offs_dv[None, :] * stride_vd,
                mask=(offs_n[:, None] < S_K) & (offs_dv[None, :] < DV_REAL), other=0.0).to(tl.float16)
    dk = tl.zeros([BLOCK_N, DQ], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, DV_PAD], dtype=tl.float32)

    m_start = 0
    m_end = NUM_M
    if CAUSAL and (pid_n * BLOCK_N) >= SEL_LEN:
        # fully current-chunk key block: only later query blocks can attend
        j0 = pid_n * BLOCK_N - SEL_LEN
        m_start = tl.maximum(m_start, j0 // BLOCK_M)
    if WINDOW > 0 and (pid_n * BLOCK_N) >= SEL_LEN:
        j_max = pid_n * BLOCK_N + BLOCK_N - 1 - SEL_LEN
        m_end = tl.minimum(m_end, (j_max + WINDOW - 1) // BLOCK_M + 1)

    for pid_m in range(m_start, m_end):
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        q = tl.load(Q + b * stride_qb + h * stride_qh
                    + offs_m[:, None] * stride_qm + offs_dq[None, :] * stride_qd,
                    mask=(offs_m[:, None] < S_Q), other=0.0).to(tl.float16)
        do = tl.load(dO + b * stride_ob + h * stride_oh
                     + offs_m[:, None] * stride_om + offs_dv[None, :] * stride_od,
                     mask=(offs_m[:, None] < S_Q) & (offs_dv[None, :] < DV_REAL), other=0.0).to(tl.float16)
        o = tl.load(O + b * stride_ob + h * stride_oh
                    + offs_m[:, None] * stride_om + offs_dv[None, :] * stride_od,
                    mask=(offs_m[:, None] < S_Q) & (offs_dv[None, :] < DV_REAL), other=0.0).to(tl.float32)
        delta = tl.sum(do.to(tl.float32) * o, 1)
        lse = tl.load(LSE + b * stride_lb + h * stride_lh + offs_m * stride_lm,
                      mask=(offs_m < S_Q), other=0.0)

        cur_ok = is_cur & (offs_n < S_K) & (j >= 0) & (j < S_Q)
        if CAUSAL:
            cur_ok = cur_ok & (j <= offs_m[:, None])
        if WINDOW > 0:
            cur_ok = cur_ok & (j >= offs_m[:, None] - WINDOW + 1)
        if HAS_PAD:
            j_safe = tl.minimum(tl.maximum(j, 0), S_Q - 1)
            pad = tl.load(PAD + b * stride_pb + j_safe * stride_pm,
                          mask=(j >= 0) & (j < S_Q) & is_cur, other=1)
            cur_ok = cur_ok & (pad[None, :] == 1)
        allowed = ((~is_cur) & (offs_n < SEL_LEN) & (offs_n < S_K)) | cur_ok

        qk = tl.where(allowed, tl.dot(q, tl.trans(k)) * SCALE, -1.0e9)
        p = tl.exp(qk - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None]) * SCALE
        dk += tl.dot(tl.trans(ds.to(tl.float16)), q)
        dv += tl.dot(tl.trans(p.to(tl.float16)), do)

    tl.store(dK + b * stride_kb + h * stride_kh
             + offs_n[:, None] * stride_kn + offs_dq[None, :] * stride_kd,
             dk.to(dK.dtype.element_ty), mask=(offs_n[:, None] < S_K))
    tl.store(dV + b * stride_vb + h * stride_vh
             + offs_n[:, None] * stride_vn + offs_dv[None, :] * stride_vd,
             dv.to(dV.dtype.element_ty),
             mask=(offs_n[:, None] < S_K) & (offs_dv[None, :] < DV_REAL))


def _sdpa_fallback(q, k, v, scale, sel_len, causal, window, padding_mask):
    """Exact v5 SDPA mask semantics (used when Triton is unavailable)."""
    bsz, num_heads, q_len, dq = q.shape
    device = q.device
    off = torch.arange(q_len, device=device).unsqueeze(1)
    j = torch.arange(q_len, device=device).unsqueeze(0)
    causal2d = j <= off
    pad4d = None
    if padding_mask is not None and padding_mask.dim() == 2:
        pad4d = causal2d & padding_mask.bool().unsqueeze(1)
        pad4d = pad4d.unsqueeze(1)  # [B, 1, S, S]

    if sel_len > 0:
        base = torch.cat([
            torch.ones(q_len, sel_len, device=device, dtype=torch.bool),
            causal2d,
        ], dim=-1).unsqueeze(0).unsqueeze(0)
        if pad4d is not None:
            extend = torch.ones((bsz, 1, q_len, sel_len), device=device, dtype=torch.bool)
            mask = base & torch.cat([extend, pad4d], dim=-1)
        else:
            mask = base
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)

    if window is not None and window < q_len:
        swa = (causal2d & ((off - j) < window)).unsqueeze(0).unsqueeze(0)
        mask = (swa & pad4d) if pad4d is not None else swa
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)

    if pad4d is not None:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=pad4d, scale=scale)
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)


# T4 (sm75) tuning from Turing FA2 studies: BLOCK_M=64, BLOCK_KV=32,
# num_warps=2, deep software pipeline (num_stages=7) keeps all tiles within
# the 64KB shared-memory cap while maximising resident warps/SM.
BLOCK_M = 64
BLOCK_N = 32
BWD_BLOCK_N = 32
NUM_WARPS = 2
NUM_STAGES = 7


def _triton_fwd(q, k, v, scale, sel_len, causal, window, padding_mask,
                block_m=None, block_n=None, num_warps=None, num_stages=None):
    block_m = block_m or BLOCK_M
    block_n = block_n or BLOCK_N
    num_warps = num_warps or NUM_WARPS
    num_stages = NUM_STAGES if num_stages is None else num_stages
    bsz, num_heads, q_len, dq = q.shape
    sk_len = k.shape[2]
    dv = v.shape[3]
    dv_pad = triton.next_power_of_2(max(dv, 16))
    o = torch.empty((bsz, num_heads, q_len, dv), dtype=q.dtype, device=q.device)
    lse = torch.empty((bsz, num_heads, q_len), dtype=torch.float32, device=q.device)
    has_pad = padding_mask is not None and padding_mask.dim() == 2
    # Cast to bool so the GPU kernel sees the exact same int1 pointer type as
    # the verified self-check (SFT DataLoader emits int64 masks).
    pad = padding_mask.bool() if has_pad else q
    num_m = triton.cdiv(q_len, block_m)
    grid = (num_m * bsz * num_heads,)
    _fwd_kernel[grid](
        q, k, v, o, lse, pad,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        lse.stride(0), lse.stride(1), lse.stride(2),
        pad.stride(0) if has_pad else 0, pad.stride(1) if has_pad else 0,
        q_len, sk_len, sel_len, scale,
        H=num_heads, CAUSAL=causal, WINDOW=(window or 0),
        HAS_PAD=has_pad, DQ=dq, DV_REAL=dv, DV_PAD=dv_pad,
        BLOCK_M=block_m, BLOCK_N=block_n, NUM_M=num_m,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return o, lse, pad, has_pad


class _CSA2AttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, scale, sel_len, causal, window, padding_mask):
        o, lse, pad, has_pad = _triton_fwd(
            q, k, v, scale, sel_len, causal, window, padding_mask,
            BLOCK_M, BLOCK_N, NUM_WARPS, NUM_STAGES,
        )
        ctx.save_for_backward(q, k, v, o, lse, pad)
        ctx.cfg = (BLOCK_M, BLOCK_N, NUM_WARPS, NUM_STAGES)
        ctx.scale = scale
        ctx.sel_len = sel_len
        ctx.causal = causal
        ctx.window = window or 0
        ctx.has_pad = has_pad
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse, pad = ctx.saved_tensors
        do = do.contiguous()
        bsz, num_heads, q_len, dq = q.shape
        sk_len = k.shape[2]
        dv = v.shape[3]
        dv_pad = triton.next_power_of_2(max(dv, 16))
        BM, BN, NW, NS = ctx.cfg
        num_m = triton.cdiv(q_len, BM)
        bwd_bn = min(BN, BWD_BLOCK_N)
        num_n = triton.cdiv(sk_len, bwd_bn)
        dq_out = torch.empty_like(q)
        dk_out = torch.empty_like(k)
        dv_out = torch.empty_like(v)
        common = (
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            o.stride(0), o.stride(1), o.stride(2), o.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            pad.stride(0) if ctx.has_pad else 0,
            pad.stride(1) if ctx.has_pad else 0,
            q_len, sk_len, ctx.sel_len, ctx.scale,
        )
        kw = dict(
            H=num_heads, CAUSAL=ctx.causal, WINDOW=ctx.window,
            HAS_PAD=ctx.has_pad, DQ=dq, DV_REAL=dv, DV_PAD=dv_pad,
            BLOCK_M=BM, BLOCK_N=BN, NUM_M=num_m,
            num_warps=NW,
            num_stages=NS,
        )
        _bwd_dq_kernel[(num_m * bsz * num_heads,)](
            q, k, v, o, do, lse, dq_out, pad, *common, **kw
        )
        _bwd_dkdv_kernel[(num_n * bsz * num_heads,)](
            q, k, v, o, do, lse, dk_out, dv_out, pad, *common,
            **dict(kw, BLOCK_N=bwd_bn, num_warps=min(NW, 4), num_stages=NS)
        )
        return dq_out, dk_out, dv_out, None, None, None, None, None


@torch.compiler.disable  # keep the fused Triton kernel eager (inductor mis-types SCALE)
def triton_sparse_attention(q, k, v, scale, sel_len=0, causal=True, window=None, padding_mask=None):
    """Fused flash-style attention with full autograd (or SDPA fallback)."""
    if not _TRITON_OK or not ENABLE_TRITON or q.device.type != "cuda":
        return _sdpa_fallback(q, k, v, scale, sel_len, causal, window, padding_mask)
    return _CSA2AttnFn.apply(q, k, v, scale, sel_len, causal, window, padding_mask)


def verify_triton_backend(device, dtype=torch.float16, with_padding=False, pad_batch=4):
    """One-time GPU self-check: Triton forward+gradients vs SDPA."""
    global ENABLE_TRITON
    device = torch.device(device)
    if not _TRITON_OK or device.type != "cuda":
        return False, "triton-unavailable"
    try:
        ok, msg = _verify_triton_backend_impl(device, dtype)
        if ok and with_padding:
            # Large padded SFT-like shape: guard against grid/padding edge bugs.
            b, h, s, dq, dv = int(pad_batch), 4, 2048, 64, 8
            q = torch.randn(b, h, s, dq, device=device, dtype=dtype, requires_grad=True)
            k = torch.randn(b, h, s + 512, dq, device=device, dtype=dtype, requires_grad=True)
            v = torch.randn(b, h, s + 512, dv, device=device, dtype=dtype, requires_grad=True)
            pm = torch.ones(b, s, device=device, dtype=torch.bool)
            pm[:, -512:] = False
            out = triton_sparse_attention(q, k, v, dq ** -0.5, 512, True, None, pm)
            if not torch.isfinite(out).all():
                ENABLE_TRITON = False
                return False, msg + " | padded large-shape fwd non-finite -> sdpa"
            out.sum().backward()
            if not all(torch.isfinite(p.grad).all() for p in (q, k, v) if p.grad is not None):
                ENABLE_TRITON = False
                return False, msg + " | padded large-shape bwd non-finite -> sdpa"
            msg += " | padded large-shape ok"
        return ok, msg
    except Exception as e:
        ENABLE_TRITON = False
        return False, f"error: {type(e).__name__}: {str(e)[:160]}"


def _verify_triton_backend_impl(device, dtype=torch.float16):
    for sel_len, window, use_pad in [(0, None, False), (0, 8, False),
                                     (4, None, False), (0, 8, True), (4, None, True)]:
        b, h, s, dq, dv = 1, 2, 32, 64, 8
        q = torch.randn(b, h, s, dq, device=device, dtype=dtype, requires_grad=True)
        sk = s + sel_len
        k = torch.randn(b, h, sk, dq, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(b, h, sk, dv, device=device, dtype=dtype, requires_grad=True)
        pmask = None
        if use_pad:
            pmask = torch.ones(b, s, device=device, dtype=torch.bool)
            pmask[:, -8:] = False
        got = triton_sparse_attention(q, k, v, dq ** -0.5, sel_len, True, window, pmask)
        ref = _sdpa_fallback(q, k, v, dq ** -0.5, sel_len, True, window, pmask)
        err = (got.float() - ref.float()).abs().max().item()
        if not torch.isfinite(got).all() or err > 0.05:
            ENABLE_TRITON = False
            return False, f"fwd mismatch sel={sel_len} win={window} err={err:.4f}"
        g = torch.randn_like(got)
        got.backward(g)
        gq, gk, gv = q.grad.clone(), k.grad.clone(), v.grad.clone()
        q.grad = k.grad = v.grad = None
        ref.backward(g)
        gerr = max(
            (gq - q.grad).float().abs().max().item(),
            (gk - k.grad).float().abs().max().item(),
            (gv - v.grad).float().abs().max().item(),
        )
        if not all(torch.isfinite(x).all() for x in (gq, gk, gv)) or gerr > 0.1:
            ENABLE_TRITON = False
            return False, f"bwd mismatch sel={sel_len} win={window} err={gerr:.4f}"

    # Speed arbitration + tile autotune on representative shapes. Only enable
    # our kernel if it is actually faster than mem-efficient SDPA on this GPU.
    import time
    global BLOCK_M, BLOCK_N, NUM_WARPS, NUM_STAGES
    b, h, s, dq, dv = 2, 4, 1024, 64, 8
    pmask = torch.ones(b, s, device=device, dtype=torch.bool)
    cases = [
        (0, 256, None),   # SWA window
        (256, None, pmask),  # sparse INT8 cache prefix + local chunk
    ]

    def _bench(fn):
        for sel_len, window, pm in cases:
            q = torch.randn(b, h, s, dq, device=device, dtype=dtype, requires_grad=True)
            k = torch.randn(b, h, s + sel_len, dq, device=device, dtype=dtype, requires_grad=True)
            v = torch.randn(b, h, s + sel_len, dv, device=device, dtype=dtype, requires_grad=True)
            g = torch.randn(b, h, s, dv, device=device, dtype=dtype)
            for _ in range(2):
                fn(q, k, v, sel_len, window, pm, g)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for sel_len, window, pm in cases:
            q = torch.randn(b, h, s, dq, device=device, dtype=dtype, requires_grad=True)
            k = torch.randn(b, h, s + sel_len, dq, device=device, dtype=dtype, requires_grad=True)
            v = torch.randn(b, h, s + sel_len, dv, device=device, dtype=dtype, requires_grad=True)
            g = torch.randn(b, h, s, dv, device=device, dtype=dtype)
            fn(q, k, v, sel_len, window, pm, g)
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    def _run_sdpa(q, k, v, sel_len, window, pm, g):
        out = _sdpa_fallback(q, k, v, dq ** -0.5, sel_len, True, window, pm)
        out.backward(g)

    def _run_triton(q, k, v, sel_len, window, pm, g):
        out = _CSA2AttnFn.apply(q, k, v, dq ** -0.5, sel_len, True, window, pm)
        out.backward(g)

    sdpa_s = _bench(_run_sdpa)
    best_s, best_cfg = 1e9, None
    for cfg in [(64, 32, 2, 7), (64, 32, 4, 4), (64, 64, 4, 2),
                (64, 64, 8, 2), (64, 128, 8, 1)]:
        BLOCK_M, BLOCK_N, NUM_WARPS, NUM_STAGES = cfg
        try:
            t = _bench(_run_triton)
        except Exception:
            continue
        if t < best_s:
            best_s, best_cfg = t, cfg
    if best_cfg is None:
        ENABLE_TRITON = False
        return False, f"all configs OOR; sdpa={sdpa_s*1e3:.0f}ms"
    BLOCK_M, BLOCK_N, NUM_WARPS, NUM_STAGES = best_cfg
    ENABLE_TRITON = best_s < sdpa_s * 0.98
    chosen = "triton" if ENABLE_TRITON else "sdpa"
    return ENABLE_TRITON, (
        f"ok(fwd+bwd); triton={triton.__version__}; "
        f"sdpa={sdpa_s*1e3:.0f}ms triton_ms={best_s*1e3:.0f}ms "
        f"cfg={best_cfg} -> {chosen}"
    )
