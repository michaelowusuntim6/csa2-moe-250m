# ==============================================================================
# CSA2 LAYERS — MLA + INT8 KV + Lightning Indexer + SWA + MoE
# ==============================================================================
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from sparse_attn_triton import triton_sparse_attention
from moe_grouped_gemm import is_available as _grouped_available, group_gemm_triton
import fused_ops

ENABLE_GROUPED = True  # runtime verification can disable on sm75 mismatch


class MLARMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        return fused_ops.fused_rmsnorm(hidden_states, self.weight, self.variance_epsilon)


class MLARotaryEmbedding(nn.Module):
    """Plain RoPE during training, YaRN when config.rope_parameters requests it.

    transformers v5 stores scaling under `config.rope_parameters` with the key
    `rope_type` (v4 used `rope_scaling` / `type`). Keeping this self-contained
    means no dependency on transformers' internal rope utilities.
    """
    def __init__(self, dim, max_position_embeddings=2048, base=10000.0, rope_parameters=None):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.rope_parameters = dict(rope_parameters) if rope_parameters else None

        freqs = self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim)
        inv_freq = 1.0 / freqs
        self.attention_factor = 1.0

        rp = self.rope_parameters or {}
        rope_type = rp.get("rope_type", rp.get("type", "default"))
        if rp and rope_type != "default" and float(rp.get("factor", 1.0)) > 1.0:
            if rope_type != "yarn":
                raise ValueError(f"MLARotaryEmbedding only implements 'yarn', got {rope_type!r}")
            factor = float(rp["factor"])
            original_max = int(rp.get("original_max_position_embeddings", max_position_embeddings))
            beta_fast = float(rp.get("beta_fast", 32.0))
            beta_slow = float(rp.get("beta_slow", 1.0))

            # YaRN attention factor (paper Eq. 21)
            self.attention_factor = 0.1 * math.log(factor) + 1.0

            def correction_dim(rotations):
                return (self.dim * math.log(original_max / (rotations * 2 * math.pi))) / (2 * math.log(self.base))

            low = max(correction_dim(beta_fast), 0.0)
            high = min(correction_dim(beta_slow), self.dim - 1)
            if low == high:
                high += 0.001
            ramp = torch.clamp(
                (torch.arange(self.dim // 2, dtype=torch.float32) - low) / (high - low), 0, 1
            )
            extrapolate = 1.0 - ramp
            inv_freq_interp = 1.0 / (factor * freqs)
            inv_freq = inv_freq_interp * (1.0 - extrapolate) + inv_freq * extrapolate

        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x, position_ids=None, seq_len=None):
        if position_ids is None:
            seq_len = seq_len or x.shape[1]
            position_ids = torch.arange(seq_len, device=x.device, dtype=torch.long).unsqueeze(0)
        inv_freq = self.inv_freq.to(device=x.device, dtype=torch.float32)
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        if self.attention_factor != 1.0:
            cos = cos * self.attention_factor
            sin = sin * self.attention_factor
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_mla(q, k, cos, sin):
    cos = cos.to(dtype=q.dtype)
    sin = sin.to(dtype=q.dtype)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class INT8KVCache:
    """Per-token INT8 quantization for K and V.

    Scales: [B, H, S, 1] for both K and V.
    Cache: [B, H, S, D] int8.
    """
    def __init__(self, dtype="int8", per_channel=False):
        self.dtype = dtype
        self.per_channel = per_channel
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.seq_len = 0
        self.last_topk = None

    def append(self, k, v):
        if self.dtype == "int8":
            k_scale = k.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            k_q = (k / k_scale).round().clamp(-127, 127).to(torch.int8)
            v_scale = v.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8) / 127.0
            v_q = (v / v_scale).round().clamp(-127, 127).to(torch.int8)
        else:
            k_q = k.to(torch.float16)
            v_q = v.to(torch.float16)
            k_scale = None
            v_scale = None

        if self.k_cache is None:
            self.k_cache = k_q
            self.v_cache = v_q
            self.k_scale = k_scale
            self.v_scale = v_scale
        else:
            self.k_cache = torch.cat([self.k_cache, k_q], dim=2)
            self.v_cache = torch.cat([self.v_cache, v_q], dim=2)
            if k_scale is not None:
                self.k_scale = torch.cat([self.k_scale, k_scale], dim=2)
                self.v_scale = torch.cat([self.v_scale, v_scale], dim=2)
        self.seq_len += k.shape[2]

    def read(self, indices=None, swa_start=None):
        """Gather cached K/V. `indices` is [B, k] (shared by all heads) or [B, H, k]."""
        if self.k_cache is None:
            return None, None
        if indices is not None:
            idx = indices
            if idx.dim() == 2:
                idx = idx.unsqueeze(1).expand(-1, self.k_cache.shape[1], -1)
            gather_k = idx.unsqueeze(-1).expand(-1, -1, -1, self.k_cache.shape[-1])
            gather_v = idx.unsqueeze(-1).expand(-1, -1, -1, self.v_cache.shape[-1])
            k_q = self.k_cache.gather(2, gather_k)
            v_q = self.v_cache.gather(2, gather_v)
            if self.dtype == "int8":
                k = k_q.to(torch.float32) * self.k_scale.gather(2, idx.unsqueeze(-1))
                v = v_q.to(torch.float32) * self.v_scale.gather(2, idx.unsqueeze(-1))
            else:
                k, v = k_q, v_q
            return k, v
        if swa_start is not None:
            k_q = self.k_cache[:, :, swa_start:, :]
            v_q = self.v_cache[:, :, swa_start:, :]
            if self.dtype == "int8":
                k = k_q.to(torch.float32) * self.k_scale[:, :, swa_start:, :]
                v = v_q.to(torch.float32) * self.v_scale[:, :, swa_start:, :]
            else:
                k, v = k_q, v_q
            return k, v
        return None, None

    def clear(self):
        self.k_cache = None
        self.v_cache = None
        self.k_scale = None
        self.v_scale = None
        self.seq_len = 0
        self.last_topk = None


class LightningIndexer(nn.Module):
    """Low-rank ReLU indexer for top-k sparse attention."""
    def __init__(self, hidden_size, num_heads, head_dim, topk=512):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.topk = topk
        self.wq = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.wk = nn.Linear(hidden_size, head_dim, bias=False)
        self.weights_proj = nn.Linear(hidden_size, num_heads, bias=False)
        self.k_norm = MLARMSNorm(head_dim)

    def forward(self, hidden_states, kv_cache=None):
        B, S, H = hidden_states.shape
        # Cache reads only use the last query position's top-k selection, so
        # scoring only that position cuts indexer FLOPs and score memory by Sx
        # (from [B, S, S] to [B, 1, S]) with identical cache_topk output.
        h_last = hidden_states[:, -1:, :]
        q = self.wq(h_last).view(B, 1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_norm(self.wk(hidden_states)).view(B, 1, S, self.head_dim)
        scores = F.relu(torch.matmul(q, k.transpose(-2, -1)))  # [B, H, 1, S]
        w = self.weights_proj(h_last).view(B, 1, self.num_heads, 1).transpose(1, 2)
        scores = (scores * w).sum(dim=1).squeeze(1)  # [B, S]
        topk = min(self.topk, S)
        topk_vals, topk_idx = torch.topk(scores, topk, dim=-1)
        return topk_idx.unsqueeze(1), topk_vals.unsqueeze(1), topk_idx


class MLAAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.kv_lora_rank = config.kv_lora_rank
        self.softmax_scale = self.qk_head_dim ** (-0.5)

        if getattr(config, "q_lora_rank", None):
            self.q_a_proj = nn.Linear(self.hidden_size, config.q_lora_rank, bias=False)
            self.q_a_layernorm = MLARMSNorm(config.q_lora_rank, config.rms_norm_eps)
            self.q_b_proj = nn.Linear(config.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)
        else:
            self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.qk_head_dim, bias=False)

        self.kv_a_proj_with_mqa = nn.Linear(self.hidden_size, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_a_layernorm = MLARMSNorm(self.kv_lora_rank, config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)
        self.rotary_emb = MLARotaryEmbedding(
            dim=self.qk_rope_head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=getattr(config, "rope_theta", 10000.0),
            rope_parameters=getattr(config, "rope_parameters", None),
        )

    def forward(self, hidden_states, attention_mask=None, position_ids=None, kv_cache=None,
                use_global=False, swa_window=512, sparse_cache=None, topk_indices=None,
                return_kv=False, padding_mask=None):
        bsz, q_len, _ = hidden_states.shape
        device = hidden_states.device

        if hasattr(self, "q_a_proj"):
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        else:
            q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
        c_kv, k_pe = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pe = k_pe.view(bsz, q_len, 1, self.qk_rope_head_dim).transpose(1, 2)

        kv = self.kv_b_proj(self.kv_a_layernorm(c_kv))
        kv = kv.view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim).transpose(1, 2)
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        cos, sin = self.rotary_emb(q_pe, position_ids=position_ids, seq_len=q_len)
        if cos.dim() == 3:
            cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
        elif cos.dim() == 2:
            cos, sin = cos.unsqueeze(0).unsqueeze(0), sin.unsqueeze(0).unsqueeze(0)
        q_pe, k_pe = apply_rotary_pos_emb_mla(q_pe, k_pe, cos, sin)

        q = torch.cat([q_nope, q_pe], dim=-1)
        k = torch.cat([k_nope, k_pe.expand(-1, self.num_heads, -1, -1)], dim=-1)

        # ---- CSA2 sparse path: INT8 cached K/V + lightning-indexer top-k ----
        if sparse_cache is not None and topk_indices is not None:
            k_sel, v_sel = sparse_cache.read(indices=topk_indices)
            if k_sel is not None and v_sel is not None:
                k_sel = k_sel.to(dtype=q.dtype)
                v_sel = v_sel.to(dtype=q.dtype)
                k_cat = torch.cat([k_sel, k], dim=2)
                v_cat = torch.cat([v_sel, v], dim=2)
                sel_len = k_sel.shape[2]
                attn_output = triton_sparse_attention(
                    q, k_cat, v_cat, self.softmax_scale,
                    sel_len=sel_len, causal=True, window=None,
                    padding_mask=padding_mask,
                )
                attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
                attn_output = self.o_proj(attn_output)
                return (attn_output, k, v) if return_kv else attn_output

        # Fused Triton kernel (or SDPA fallback) handles causal/SWA + padding
        # with online softmax; no O(S^2) attention matrix is materialised.
        attn_output = triton_sparse_attention(
            q, k, v, self.softmax_scale,
            sel_len=0, causal=True,
            window=(None if use_global or swa_window >= q_len else swa_window),
            padding_mask=padding_mask,
        )
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)

        if return_kv:
            return attn_output, k, v
        return attn_output


class SwiGLUExpert(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.w1 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w2 = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.w3 = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class MoEBlock(nn.Module):
    """Top-k MoE with a fused Triton grouped GEMM (sm75 MMA via triton-turing).

    Expert weights are stored as three stacked parameters [E, K, N] so there are
    3 tensors per layer instead of 180, and grouped_mm reads each expert's
    weights once per M-tile of sorted tokens rather than gathering weights per
    token (33.2 GB -> 0.97 GB HBM traffic per forward). All E groups participate
    in the kernel, so every expert weight receives a (possibly zero) gradient
    and DDP does not need find_unused_parameters=True.
    """
    CHUNK_TOKENS = 512

    def __init__(self, hidden_size, num_experts, num_experts_per_tok,
                 expert_intermediate, shared_intermediate, init_std=0.02):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.intermediate = expert_intermediate
        self.init_std = init_std
        self.router = nn.Linear(hidden_size, num_experts, bias=False)
        # [E, K, N] layout for grouped_mm (mat_b)
        self.w1 = nn.Parameter(torch.empty(num_experts, hidden_size, expert_intermediate))
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, expert_intermediate))
        self.w3 = nn.Parameter(torch.empty(num_experts, expert_intermediate, hidden_size))
        nn.init.normal_(self.w1, std=init_std)
        nn.init.normal_(self.w2, std=init_std)
        nn.init.normal_(self.w3, std=init_std)
        self.shared = SwiGLUExpert(hidden_size, shared_intermediate)
        self.aux_loss = 0.0

    def _forward_grouped(self, x_flat, flat_idx, flat_w, token_of):
        offs = torch.bincount(flat_idx, minlength=self.num_experts).cumsum(0).to(torch.int32)
        order = torch.argsort(flat_idx)
        x_sorted = x_flat[token_of[order]]
        h1 = group_gemm_triton(x_sorted, self.w1, offs)
        h2 = group_gemm_triton(x_sorted, self.w2, offs)
        h = F.silu(h1) * h2
        y_sorted = group_gemm_triton(h, self.w3, offs)
        inv = torch.argsort(order)
        y = y_sorted[inv] * flat_w.unsqueeze(1)
        return y

    def _forward_fallback(self, x_flat, flat_idx, flat_w, token_of):
        w1 = self.w1.transpose(1, 2)  # [E, I, H]
        w2 = self.w2.transpose(1, 2)
        w3 = self.w3.transpose(1, 2)  # [E, H, I]
        routed = torch.zeros_like(x_flat)
        for start in range(0, flat_idx.numel(), self.CHUNK_TOKENS):
            end = min(start + self.CHUNK_TOKENS, flat_idx.numel())
            idx = flat_idx[start:end]
            xc = x_flat[token_of[start:end]]
            a = torch.bmm(w1[idx], xc.unsqueeze(2)).squeeze(2)
            b = torch.bmm(w2[idx], xc.unsqueeze(2)).squeeze(2)
            y = torch.bmm(w3[idx], (F.silu(a) * b).unsqueeze(2)).squeeze(2)
            routed.index_add_(0, token_of[start:end], flat_w[start:end].unsqueeze(1) * y)
        return routed

    def forward(self, x, return_aux=False):
        B, T, C = x.shape
        x_flat = x.reshape(-1, C)
        n_tokens = x_flat.shape[0]
        shared_out = self.shared(x_flat)

        router_logits = self.router(x_flat)
        router_probs = F.softmax(router_logits, dim=-1)
        topk_probs, topk_indices = torch.topk(router_probs, self.num_experts_per_tok, dim=-1)
        topk_weights = (
            topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            if self.num_experts_per_tok > 1 else topk_probs
        )

        one_hot = F.one_hot(topk_indices, num_classes=self.num_experts).to(router_probs.dtype).sum(dim=1)
        f = one_hot.mean(dim=0)
        p = router_probs.mean(dim=0)
        self.aux_loss = self.num_experts * (f * p).sum()

        flat_idx = topk_indices.reshape(-1)
        flat_w = topk_weights.reshape(-1)
        token_of = torch.arange(n_tokens, device=x_flat.device).repeat_interleave(self.num_experts_per_tok)

        use_grouped = ENABLE_GROUPED and _grouped_available() and x_flat.is_cuda and getattr(self, "use_grouped_gemm", True)
        if use_grouped:
            try:
                routed = self._forward_grouped(x_flat, flat_idx, flat_w, token_of)
            except Exception:
                self.use_grouped_gemm = False
                routed = self._forward_fallback(x_flat, flat_idx, flat_w, token_of)
        else:
            routed = self._forward_fallback(x_flat, flat_idx, flat_w, token_of)

        output = (shared_out + routed).view(B, T, C)
        if return_aux:
            return output, self.aux_loss
        return output
