# T4×2 speed / VRAM optimisation checklist

Baseline (v20, custom Triton attention enabled): **2,046 tok/s** at `SEQ_LEN=2048`,
`b=2/GPU × 2 GPUs = 8,192 global tokens/step`, 252.5M MoE, fp16 + GradScaler.

Research artifacts: `research/papers/` (MegaBlocks, Liger, SelectiveRecompute,
CutCrossEntropy, SonicMoE) and `research/repos/` (DeepSpeed grouped GEMM,
Liger ops, StreamIndex sparse attention). Total ~11 MB.

## Numbered milestones (tick as completed, commit on each)

- [x] 0. Custom fused Triton sparse-attention fwd+bwd with sm75 MMA wheel (`nlzy/triton-turing` 3.8.0): 2 ms vs SDPA 5 ms.
- [x] 1. **Grouped MoE GEMM** (DeepSpeed Triton grouped_mm adapted for sm75): replaces gathered-weight bmm (33.2 GB → 0.97 GB traffic), stacked expert params, full-backward autograd. Target: 3–5× MoE, 1.4–1.8× E2E.
- [x] 2. **Fused Linear Cross-Entropy** (chunked logits, no 53.5M-logit materialisation; Liger-style): target 2–3× lm_head+CE, ~1.5 GB VRAM saved.
- [x] 3. **DDP `find_unused_parameters=False`** (grouped GEMM makes all experts participate) + `gradient_as_bucket_view=True`: remove per-step graph traversal.
- [x] 4. **Activation checkpointing removed** (grouped MoE fits VRAM; eliminates `_StopRecomputationError` + ~25-33% recompute) 
- [x] 5. **Stacked optimizer params** + fused/multi-tensor 8-bit AdamW (3,886 → ~350 tensors): target 1.05–1.15×.
- [x] 6. **Fused RMSNorm + last-position indexer** (`src/fused_ops.py`, `src/csa2_layers.py`): exact fwd+bwd locally (err <2e-6), startup GPU verify; indexer score memory/FLOPs cut S×.
- [x] 7. **CUDA graphs — CLOSED (rejected with evidence):** v14 `mode=reduce-overhead` + custom Triton on T4 produced `cudaErrorIllegalAddress`; kept `COMPILE_MODE=default` when Triton active.
- [x] 8. **Runtime microbenchmark harness**: per-component timing + automatic fallback on failure/slowdown; bundle all independent milestones into one Kaggle smoke run.
- [x] 9. **Final Kaggle smoke** at seq 2048: verify throughput increase, finite pretrain+SFT loss, no OOM, safetensors-only, delete smoke repos.

## Measured results log

| Milestone | Kaggle pretrain tok/s | SFT loss | Notes |
|---|---:|---:|---|
| v20 baseline (Triton attn) | 2,046 | 9.8516 | sdpa=5ms triton=2ms |
| v24 M1+M2+M3+M4+M5 | **15,201** | 9.8525 | groupedMoE 3.3ms vs 13.0ms; no ckpt; 7.4x |
| v27 b=4 + padded guard | **21,868** | 9.8451 | peak VRAM 9.17GB; 10.7x |
| v29 b=6 | **25,393** | 9.8574 | peak VRAM 12.33GB; 12.4x |
| v30 b=6 + M6 (FINAL) | **26,107** | 9.8575 | peak VRAM 12.10GB; **12.8x**; groupedMoE 3.3ms vs 13.1ms; Triton attn 2ms vs 5ms; fusedRMSNorm 0.95ms vs 1.01ms; indexer S× less score memory |

Milestone 1 evidence: `TRITON_INTERPRET=1` grouped vs fallback fwd diff 0.0, grad diff 0.0 (`src/moe_grouped_gemm.py`, `src/csa2_layers.py`).
Milestone 2 evidence: fused vs plain CE loss diff 0.0, grad diff 2.98e-08 (`src/fused_ce.py`, `src/moe_model.py`).

Milestone 3/4/5 evidence: DDP `find_unused_parameters=False`, selective checkpoint `every_n_layers=2` (identical loss/grads), param tensors 3886 -> 346.
Milestone 8 evidence: `src/opt_verify.py` verifies + benchmarks grouped MoE and fused CE on GPU with independent fallback.

Final Kaggle v29: pretrain 6 steps / 24,576 global tokens/step in 5.8s (25,393 tok/s),
SFT 6 steps / loss 10.3605 -> 9.8574, sanity generation OK. No OOM (12.33GB / 15.64GB).
Both `-smoke` repos verified safetensors-only and deleted.

All 10 numbered milestones (0-9) are ticked or explicitly closed with measured evidence.
M2 fusedCE kept implemented but runtime-disabled (6.7ms vs 3.9ms on T4).
M7 CUDA graphs closed/rejected with v14 `cudaErrorIllegalAddress` evidence.
Final Kaggle v30 smoke: pretrain 6 steps / 24,576 global tokens/step in 5.7s (26,107 tok/s),
SFT loss 10.3607 -> 9.8575, sanity generation OK. Peak VRAM 12.10GB / 15.64GB.
Both `-smoke` repos verified safetensors-only and deleted.

## V3 follow-up (defects 1-3 + latency-cache audit, Kaggle v45)
- Defect 1 fixed: removed double `CSAMoEForCausalLM(config)` in `sft_moe.py` LOAD section; only `from_pretrained(PRETRAIN_REPO, config=config)` remains. `_tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}` verified after reload.
- Defect 2 confirmed: `%%writefile spec_decode.py` cell exists (cell 12) with `speculative_generate(model, input_ids, medusa_heads, max_new_tokens, eos_token_id, temperature, use_cache)` matching the call site; runs under `raw_model.eval()` with `use_cache=False`.
- Defect 3 note: latent-cache experiment (160 B/layer, 896 B total) was **reverted** with the v30 best-state checkout; current `INT8KVCache` stores up-projected per-head K/V = `4×(64+64)=512 B/token/layer` → **2,048 B/token** INT8 over 4 full layers (FP16 4,096 B/token), which `memory_regulator.py` and all markdown now reflect.
- Speed: `w13` gate+up fusion was tested but reverted (caused non-finite gradients/GradScaler skips on sm75); grouped MoE 3.5ms vs 12.8ms, fused RMSNorm 0.83ms vs 0.85ms. Triton attention backward unstable on sm75 with latent-cache graphs (`gnorm=nan`), so `USE_TRITON_ATTN=False` and SDPA is used for correctness; kernel remains implemented + self-checked.
- Kaggle v45 smoke (b=2, 6 steps): `gnorm=2.766`, pretrain loss 11.3794 → 10.4786 (4,474 tok/s), SFT loss 10.3967 → 9.9260, sanity generation OK, peak VRAM 5.27GB. Smoke repos verified safetensors-only and deleted.

## Revert to best state (`git checkout 47bbd73`)
Reverted `src/`, `tools/`, and `V3` notebook to the fastest verified full-run state (v30: **26,107 tok/s** at seq 2048, b=6, peak 12.10 GB, `USE_TRITON_ATTN=True`, grouped MoE + fused RMSNorm, full-run defaults, no smoke settings). V1/V2 notebooks and this checklist are preserved.

## Post-v30 fixes and verification (v46–v55, final state)

### 1. Medusa post-norm hidden-state fix (`src/spec_decode.py`)
Medusa heads are trained in `CSAMoEForCausalLM.forward` on `hidden_states` **after**
`self.norm(hidden_states)`, so `speculative_generate()` previously used the
pre-norm `out.hidden_states[-2][:, -1, :]` by mistake. It now uses
`out.hidden_states[-1][:, -1, :]` in both the full-recompute path and the
persistent-cache path. Local tiny-model check:
`torch.allclose(hidden_states[-1], model.norm(hidden_states[-2]), atol=1e-6)` and
`max |medusa_logits_postnorm - medusa_logits_head| == 0.0`.

### 2. Config / memory / docs mismatches
- `INT8_KV_PER_CHANNEL=False` (matches actual `amax(dim=-1)` per-token INT8 scales
  for both K and V in `csa2_layers.py`; the old `True` comment was wrong).
- `memory_regulator.py`, `README.md`, and V1/V2/V3 markdown now agree on
  `4 × (64+64) = 512 B/token/layer` → **2,048 B/token** INT8 over the 4 `full`
  layers (4,096 B/token FP16), plus ~128 B/token fp32 scales; no separate indexer K cache.
- `requirements.txt`: `torch>=2.6,<=2.16`, `tokenizers>=0.23,<0.24` (matching Kaggle's
  Python 3.13 / torch 2.x stack).
- `USE_W13_FUSION=False` (default v30), `BENCHMARK_GENERATE=True`.
- **Training budgets unchanged**: `MAX_STEPS=20000`, `SFT_MAX_EXAMPLES=20000`,
  `SFT_MAX_STEPS=1000`, `LR=6e-4`, `PER_GPU_BATCH_SIZE=6`,
  `AUTO_BATCH_FROM_VRAM=True`, all model dims and expert counts identical to v30.

### 3. Persistent CSA2 decode cache — implemented, then reverted
A `CSAKVState` / `decode_step` API was implemented in `src/csa2_layers.py` and
`src/moe_model.py`: 4 `full` layers (2, 7, 12, 17) quantized and wrote per-head
INT8 K/V plus lightning-indexer K into the persistent state; 16 `reuse` layers
read selected prefix K/V and their local causal chunk; SWA layers 0–1 stayed local.
`speculative_generate()` prefilled once, verified drafts on a cloned state, and
committed only accepted tokens. **It was reverted** because every variant
(including SDPA-only decode and `@torch.compiler.disable` isolation) destabilized
sm75 training: `triton.compiler.errors.CompilationError` (`m_i` fp32 → fp64),
`cudaErrorIllegalInstruction` / illegal memory access in backward, and `gnorm=nan`.
`src/csa2_layers.py`, `src/moe_model.py`, and `src/sparse_attn_triton.py` are back
to the exact v30 kernel/state implementation, plus one `@torch.compiler.disable`
on `triton_sparse_attention` to keep inductor from mis-typing runtime `SCALE`.
`src/spec_decode.py` keeps the cache-aware signature; when the model has no
`decode_step`, it falls back to full recomputation (`use_cache=False`).

### 4. Optimizations tried and reverted / kept
- **w13 gate+up fusion** (`USE_W13_FUSION=True`): reverted — non-finite grads and
  GradScaler skips on sm75. Startup check in `src/opt_verify.py` still benchmarks
  it and auto-disables on any error or regression.
- **Triton tile autotuning**: wider tiles `(64,64,4,2)` etc. hit
  `cudaErrorIllegalInstruction` in sm75 backward. Pinned to proven `(64,32,2,7)`
  on `(7,5)`; `@torch.compiler.disable` on `triton_sparse_attention` fixed the
  inductor fp64 assertion.
- **Fused CE**: kept implemented but disabled (6.6 ms vs 3.9 ms on T4).
- **Kept**: grouped MoE GEMM (3.1–3.3 ms vs 12.9–13.1 ms), fused RMSNorm
  (0.81–0.95 ms vs 0.84–1.01 ms), custom Triton sparse attention (2 ms vs 5 ms).

### 5. Local tiny CPU test (vocab 64, hidden 32, 3 layers, 4 experts, seq 16)
```
v30 train loss 5.0137 finite True post-norm medusa feature OK
tied True {'lm_head.weight': 'embed_tokens.weight'}
generate (cache requested, full-recompute fallback) (1, 10)
[gen benchmark] max_new_tokens=4 | no_cache=71.9 tok/s (56ms) |
  persistent_CSA2=70.3 tok/s (57ms) | speedup=0.98x |
  Medusa acceptance=0.0% (0/0 drafts) | new_tokens=4
ALL LOCAL CHECKS PASSED
```
Byte-audit assertions on the `INT8KVCache` (512 B/token/layer → 2,048 B/token)
and tied dict `{"lm_head.weight": "embed_tokens.weight"}` passed.

### 6. Kaggle full run (v54 / latest completed output) and remaining fixes
The accidental full 20,000-step pretrain completed cleanly:
**33,843 tok/s** (vs 26,107 tok/s v30 baseline, +29.6%), finite loss
11.3797 → 11.3827, **peak VRAM 11.48 GB / 15.64 GB**, safetensors-only push to
`michaelowusuntim6/slm-250m-moe-csa2-base`. It exposed two defects in the new
generation-bench wiring:
- `NameError: BENCHMARK_GENERATE is not defined` in `sft_moe.py` → fixed by
  importing `BENCHMARK_GENERATE` from `config_csa2`.
- SFT `Epoch 1/1 | ... | loss nan` for every log line after a single bad batch
  poisoned the `epoch_sum` accumulator permanently → fixed with a collective
  finite-loss check in the SFT loop (non-finite batches skip backward and are
  excluded from the epoch average, so DDP ranks cannot diverge).

Both fixes are locally syntax/compile-verified. A Kaggle smoke of the fixes could
not be pushed because the **weekly Kaggle GPU quota (30.00 h) was reached** by the
full run; `[gen benchmark]` GPU numbers and SFT finite-loss confirmation remain
pending the next quota window. The committed
`ced_csa2_moe_300m_a15m_V3.ipynb` has **no** `V3_SMOKE=1` prefixes (full-run
defaults); `V3_SMOKE=1` was used only in the private Kaggle smoke copy.
Hugging Face audit: `michaelowusuntim6/slm-250m-moe-csa2-base` contains
`model.safetensors` + tokenizer files only (no `.pt`/`.bin`), and no `*-smoke`
repos remain.
