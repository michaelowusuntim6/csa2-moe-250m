# CSA2-MoE-250M — Fast 2×T4 Mixture-of-Experts Language Model

A **252.5M-parameter MoE language model** (12.96M active/token) combining MLA,
CSA2 sparse attention with INT8 KV cache, SWA, a lightning indexer, 60 fine-grained
routed experts, Medusa speculative decoding, and custom Triton sm75 kernels.
Built to train end-to-end on **2× NVIDIA T4 (16 GB each)**. Verified v30 throughput
**26,107 tok/s** (12.10 GB peak VRAM/GPU); keeping the custom Triton attention kernel
eager (`@torch.compiler.disable`) further improved the measured full-run throughput to
**33,843 tok/s** at 11.48 GB peak VRAM/GPU with `SEQ_LEN=2048`, `b=6/GPU`.

## Highlights

- **MLA** (Multi-head Latent Attention): `q_lora=64`, `kv_lora=128`, `qk_rope=32`
- **CSA2 sparse attention**: 4 `full` layers write an INT8 KV cache + lightning-indexer
  top-k (`k=512`); 16 `reuse` layers read cached selected keys plus their local causal chunk
- **INT8 KV cache** (actual `INT8KVCache`): up-projected per-head K/V,
  `4 × (64+64) = 512 B/token/layer` → **2,048 B/token** over 4 full layers
  (FP16 4,096 B/token; plus ~128 B/token fp32 scales)
- **SWA-only** layers 0–1 with 512-token window
- **MoE**: 60 routed experts (top-1, intermediate 264) + 1 shared expert (96),
  fused Triton grouped GEMM (3.5 ms vs 13.1 ms for gathered-weight bmm)
- **Medusa heads** (4 heads) trained with an auxiliary next-k-token loss, used by
  `speculative_generate()` (draft + single-pass verification). Drafting uses the
  **post-norm** hidden state `out.hidden_states[-1][:, -1, :]`, matching the
  auxiliary loss in `CSAMoEForCausalLM.forward`; `src/benchmark_generate.py` measures
  generation tok/s and Medusa acceptance (`BENCHMARK_GENERATE=True` after SFT).
- **YaRN ×4** (`config.rope_parameters`, 2048 → 8192 inference context) applied in `MLARotaryEmbedding`
- **Tied embeddings** for transformers v5: `CSAMoEForCausalLM._tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}`
- **Standard safetensors only** — no `.pt` checkpoints are written or uploaded

## Parameter ledger

| Component | Parameters |
|---|---:|
| MLA attention × 20 | 3,772,160 |
| Embedding (tied, V=13,053) | 3,341,568 |
| Routed experts (60 × 20) | 243,302,400 |
| Router (20 × 256 × 60) | 307,200 |
| Shared expert (20 × 3×256×96) | 1,474,560 |
| Norms + Medusa heads | ~2,750,000 |
| **Total (with Medusa)** | **255,947,520 (~255.95M)** |
| **Active per token** | **~12.96M** |

## CSA2 layer plan (20 layers)

- Layers 0–1: `swa` (window 512)
- Layers 2, 7, 12, 17: `full` (INT8 KV cache write + lightning-indexer top-k)
- All remaining layers: `reuse` (INT8 cache read + local causal chunk)

## Measured performance (2×T4, `SEQ_LEN=2048`, `b=6/GPU`, 24,576 global tokens/step)

| Metric | Value |
|---|---:|
| v30 verified throughput | **26,107 tok/s** (12.8× over the 2,046 tok/s baseline), peak **12.10 GB / 15.64 GB** |
| Full-run pretrain (20,000 steps, v54, eager Triton) | **33,843 tok/s**, peak **11.48 GB / 15.64 GB**, finite loss 11.3797 → 11.3827 |
| Custom Triton sparse attention (fwd+bwd) | **2 ms vs 5 ms** mem-efficient SDPA |
| Grouped MoE GEMM (fwd+bwd) | **3.1–3.3 ms vs 12.9–13.1 ms** |
| Fused RMSNorm (fwd+bwd) | **0.81–0.95 ms vs 0.84–1.01 ms** |
| v30 full pretrain smoke | 6 steps in 5.7 s, loss 11.3748 → 10.6273 |
| v30 SFT smoke | 6 steps, loss 10.3607 → 9.8575, sanity generation OK |

Startup verification checks every custom kernel against exact PyTorch references
and falls back automatically on any mismatch or slowdown. CUDA graphs stay off
while the custom Triton backend is active on sm75.

## Repository structure

```text
.
├── README.md                                # overview, credentials setup, performance, license
├── LICENSE                                  # Apache License 2.0 (full text)
├── requirements.txt                         # Python dependencies for training
├── .gitignore                               # ignores data, checkpoints, tokens, caches
├── V3_CHECKLIST.md                          # numbered optimisation checklist + measured tok/s
├── ced_csa2_moe_300m_a15m_V3.ipynb          # CURRENT full-run notebook (start here)
├── ced_csa2_moe_300m_a15m_V2.ipynb          # earlier snapshot (Triton attention added)
├── ced_csa2_moe_300m_a15m_v1.ipynb          # original snapshot (baseline)
├── tools/
│   └── sync_notebook.py                     # copies src/*.py into V3 %%writefile cells
└── src/                                     # authoritative Python sources (mirrored into V3)
    ├── config_csa2.py                       # ALL settings + HF credentials (edit this cell)
    ├── memory_regulator.py                  # computes safe batch from VRAM & KV cache bytes
    ├── sparse_attn_triton.py                # custom fused Triton fwd+bwd sparse attention
    ├── moe_grouped_gemm.py                  # DeepSpeed-style Triton grouped GEMM for experts
    ├── fused_ce.py                          # chunked linear cross-entropy (opt-in/disabled on T4)
    ├── fused_ops.py                         # fused Triton RMSNorm fwd+bwd
    ├── csa2_layers.py                       # MLA, INT8KVCache, indexer, MoEBlock, RoPE/YaRN
    ├── moe_model.py                         # CSAMoEConfig / CSAMoEForCausalLM (tied weights, Medusa)
    ├── opt_verify.py                        # startup GPU correctness + timing checks & fallbacks
    ├── pretrain_moe.py                      # DDP pretraining + safetensors push
    ├── sft_moe.py                           # DDP SFT + speculative sanity generation + push
    ├── spec_decode.py                       # Medusa draft + single-pass verification
    └── benchmark_generate.py                # gen tok/s + Medusa acceptance benchmark
```

## Credentials: where to change them (applies to all notebook versions)

There are **two separate places to keep in mind**:

1. **Inside the notebook you are running** — edit the `%%writefile config_csa2.py` cell
   (cell 1 in **each** of V1, V2, and V3). Both the **pretrain launch cell** and the
   **SFT launch cell** in that notebook import `USERNAME`, `HF_TOKEN`, `TOKENIZER_REPO`,
   `PRETRAIN_REPO`, and `SFT_REPO` from this single cell, so you only edit it once
   per notebook run.
2. **Across notebook versions** — `V1`, `V2`, and `V3` each contain their **own copy**
   of the `config_csa2.py` cell. Settings do **not** carry over between notebooks,
   so if you switch from V3 to V2 or V1, set both placeholders again in that
   notebook's config cell.

Replace the two placeholders (no real credentials are stored in this repo):

```python
USERNAME = "YOUR_HF_USERNAME"   # your HF handle, e.g. "alice"
HF_TOKEN = "YOUR_HF_TOKEN"      # write-enabled token from https://huggingface.co/settings/tokens
TOKENIZER_REPO = f"{USERNAME}/minimind-3-english-vocab"  # or "michaelowusuntim6/minimind-3-english-vocab"
PRETRAIN_REPO = f"{USERNAME}/slm-250m-moe-csa2-base"
SFT_REPO = f"{USERNAME}/slm-250m-moe-csa2-instruct"
```

`HF_TOKEN` is used by both phases for `login()`, `HfApi(...)` and saving/pushing
`model.safetensors` + tokenizer to your HF repos; `USERNAME` derives all repo paths.

## Quick start

1. Open `ced_csa2_moe_300m_a15m_V3.ipynb` on a Kaggle 2×T4 notebook with internet enabled.
2. Set `USERNAME` and `HF_TOKEN` in the `config_csa2.py` cell of the V3 notebook — see **Credentials: where to change them** above (the same applies to V1/V2 if you run those versions).
3. Run all cells top-to-bottom:
   - pretraining (`MAX_STEPS=20000`, ~491M tokens) saves `model.safetensors` + tokenizer to HF
   - SFT (`SFT_MAX_EXAMPLES=20000`, `SFT_MAX_STEPS=1000`) loads via `from_pretrained`,
     trains with Medusa heads, runs a speculative sanity generation + generation benchmark,
     and pushes instruct weights
4. Optional local dependencies: `pip install -r requirements.txt`.

Key knobs in `config_csa2.py`: `MAX_STEPS`, `SEQ_LEN`, `PER_GPU_BATCH_SIZE`,
`USE_TRITON_ATTN`, `SPEC_DECODING_ENABLED`, `KV_CACHE_DTYPE`.

## License

Licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for the full text.
