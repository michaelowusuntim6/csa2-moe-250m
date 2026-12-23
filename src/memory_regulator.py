# ==============================================================================
# MEMORY REGULATOR — recomputes batch size from exact formulas
# ==============================================================================
import math
import torch

def compute_safe_batch(
    raw_model,
    seq_len,
    desired_per_gpu_batch,
    desired_grad_accum,
    vram_target_fraction=0.80,
    cuda_graph_reserve_bytes=int(1.5 * 1024**3),
    max_per_gpu_batch=64,
    use_8bit_adam=True,
    use_grad_checkpoint=True,
    kv_cache_dtype="int8",
    mla_kv_lora_rank=128,
    mla_qk_rope_head_dim=32,
    mla_qk_nope_head_dim=32,
    mla_v_head_dim=64,
    mla_q_lora_rank=64,
    num_heads=4,
    num_layers=20,
    swa_window=512,
    indexer_topk=512,
    indexer_heads=4,
    indexer_head_dim=64,
    csa_modes=None,
    device=None,
):
    """
    Returns (per_gpu_batch, grad_accum, compile_mode, log_dict).
    """
    if csa_modes is None:
        csa_modes = ["swa", "swa"] + ["full"] + ["reuse"] * 4 + ["full"] + ["reuse"] * 4 + ["full"] + ["reuse"] * 4 + ["full"] + ["reuse"] * 2

    props = torch.cuda.get_device_properties(device)
    total_vram = props.total_memory
    P = sum(p.numel() for p in raw_model.parameters())

    # ---- Model + optimizer bytes ----
    # weights fp16/bf16: 2 bytes/param (autocast), but fp32 master copy for optimizer
    # With 8-bit AdamW: optimizer state = 2 bytes/param (m + v in int8)
    # Gradients: fp16 = 2 bytes/param
    # Without 8-bit: weights fp32 4 + grads fp32 4 + m+v fp32 8 = 16 bytes/param
    if use_8bit_adam:
        model_opt_bytes = int(P * (2 + 2 + 2))  # autocast weights + grads + 8bit opt
    else:
        model_opt_bytes = int(P * 16)

    # ---- MLA extra activation elements per token per layer ----
    qk_head_dim = mla_qk_nope_head_dim + mla_qk_rope_head_dim
    base_kv_proj_out = 2 * 2 * (256 // num_heads)  # GQA baseline fallback
    mla_extra_elems = int(max(
        0,
        (mla_q_lora_rank * 2 if mla_q_lora_rank else 0)
        + (num_heads * qk_head_dim - 256)
        + (mla_kv_lora_rank + mla_qk_rope_head_dim)
        + mla_kv_lora_rank
        + (num_heads * (mla_qk_nope_head_dim + mla_v_head_dim) - base_kv_proj_out)
        + num_heads * mla_qk_rope_head_dim,
    ))

    # ---- CSA2 sparsity: each CSA layer attends to at most SWA + topk ----
    # Approximate average attention width for CSA layers
    csa_layers = [m for m in csa_modes if m != "swa"]
    swa_layers = [m for m in csa_modes if m == "swa"]
    avg_attn_width = 0
    if csa_layers:
        avg_attn_width = min(seq_len, swa_window + indexer_topk)
    if swa_layers:
        avg_attn_width = max(avg_attn_width, min(seq_len, swa_window))

    # Activation bytes/token (fp16 autocast + SDPA + autograd safety 1.7)
    # With gradient checkpointing, activation memory drops ~50%
    ckpt_factor = 0.5 if use_grad_checkpoint else 1.0
    act_elems_per_token = int(
        math.ceil(
            1.7
            * num_layers
            * (13 * 256 + 6 * 264 + mla_extra_elems)
            * ckpt_factor
        )
    )

    # Logits bytes/token: 8 * V (fp16 logits + grad)
    V = int(getattr(raw_model.config, "vocab_size", 13053))
    logits_bytes_per_token = int(8 * V)

    # Attention score memory for sparse attention: approx B * S * avg_width * 2 bytes
    # This is per batch, not per token, so handle separately
    attn_score_bytes_per_batch = int(seq_len * avg_attn_width * 2)

    # KV cache during training: INT8KVCache stores the UP-PROJECTED per-head
    # K [H, qk_nope + qk_rope] and V [H, v_head], not the compressed latent.
    # = 4 * (64 + 64) = 512 B/token/layer INT8 -> 2048 B/token for 4 full layers
    # (plus ~128 B/token fp32 per-head scales). The lightning indexer scores only
    # the last query position and stores no separate K cache.
    full_layers = sum(1 for m in csa_modes if m == "full")
    elem_bytes = 1 if kv_cache_dtype == "int8" else 2
    kv_bytes_per_token = (
        full_layers * num_heads
        * (mla_qk_nope_head_dim + mla_qk_rope_head_dim + mla_v_head_dim)
        * elem_bytes
    )

    # Total per-token activation proxy
    act_bytes_per_token = act_elems_per_token + logits_bytes_per_token + kv_bytes_per_token

    budget = (
        int(total_vram * vram_target_fraction)
        - model_opt_bytes
        - int(cuda_graph_reserve_bytes)
    )
    budget = max(int(budget), int(seq_len * act_bytes_per_token + attn_score_bytes_per_batch))

    max_tokens = max(int(seq_len), int(budget // max(1, act_bytes_per_token)))
    capacity_b = max(1, int(max_tokens // seq_len))

    # Account for sparse attention score memory
    if capacity_b > 1:
        # attn_score_bytes_per_batch scales with batch
        max_b_by_attn = max(1, int((budget - model_opt_bytes) // max(1, attn_score_bytes_per_batch + seq_len * act_bytes_per_token)))
        capacity_b = min(capacity_b, max_b_by_attn)

    desired_b = int(desired_per_gpu_batch)
    auto_b = min(desired_b, capacity_b, int(max_per_gpu_batch))
    if auto_b >= 8:
        auto_b = int((auto_b // 8) * 8)
    auto_b = max(1, int(auto_b))

    grad_accum = int(max(1, math.ceil(desired_b / max(1, auto_b))))

    compile_mode = "default"
    if grad_accum == 1 and desired_grad_accum == 1:
        compile_mode = "reduce-overhead"

    log_dict = {
        "total_vram_gb": total_vram / 1e9,
        "model_opt_gb": model_opt_bytes / 1e9,
        "budget_gb": budget / 1e9,
        "act_bytes_per_token": act_bytes_per_token,
        "act_kb_per_token": act_bytes_per_token / 1024,
        "logits_kb_per_token": logits_bytes_per_token / 1024,
        "kv_bytes_per_token": kv_bytes_per_token,
        "avg_attn_width": avg_attn_width,
        "mla_extra_elems": mla_extra_elems,
        "capacity_b": capacity_b,
        "resolved_b": auto_b,
        "grad_accum": grad_accum,
        "compile_mode": compile_mode,
    }
    return auto_b, grad_accum, compile_mode, log_dict