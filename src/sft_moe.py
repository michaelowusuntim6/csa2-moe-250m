# ==============================================================================
# SFT — 252M MoE + CSA2 + MLA
# ==============================================================================
import bisect
import datetime
import functools
import gc
import json
import math
import os
import re
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from datasets import Dataset, load_dataset, load_from_disk
from huggingface_hub import HfApi, hf_hub_download, login, repo_exists
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from config_csa2 import (
    USERNAME, HF_TOKEN, TOKENIZER_REPO, PRETRAIN_REPO, SFT_REPO,
    SEQ_LEN, MAX_POSITION_EMBEDDINGS, ENABLE_INFERENCE_ROPE_SCALING,
    INFERENCE_ROPE_PARAMETERS, INFERENCE_MAX_POSITION_EMBEDDINGS,
    KV_CACHE_DTYPE, INT8_KV_PER_CHANNEL,
    USE_8BIT_ADAMW, USE_GRADIENT_CHECKPOINTING, CHECKPOINT_EVERY_N_LAYERS, GRAD_ACCUM, PER_GPU_BATCH_SIZE,
    LR, WEIGHT_DECAY, BETAS, GRAD_CLIP, AUTO_BATCH_FROM_VRAM,
    VRAM_TARGET_FRACTION, CUDA_GRAPH_RESERVE_BYTES, MAX_PER_GPU_BATCH_SIZE,
    PIN_MEMORY, USE_TORCH_COMPILE, COMPILE_MODE, COMPILE_WARMUP, LOG_EVERY,
    DATASET_REPO, SEED, KV_LORA_RANK, QK_ROPE_HEAD_DIM, QK_NOPE_HEAD_DIM,
    V_HEAD_DIM, Q_LORA_RANK, NUM_HIDDEN_LAYERS, NUM_ATTENTION_HEADS, HEAD_DIM,
    HIDDEN_SIZE, INTERMEDIATE_SIZE, SHARED_EXPERT_INTERMEDIATE,
    NUM_ROUTED_EXPERTS, NUM_EXPERTS_PER_TOK, SWA_WINDOW, INDEXER_TOPK, INDEXER_HEADS,
    INDEXER_HEAD_DIM, CSA_MODES, AUX_LOSS_ALPHA, ROPE_THETA, RMS_NORM_EPS,
    SFT_MAX_EXAMPLES, SFT_MAX_STEPS, BENCHMARK_GENERATE,
)
from memory_regulator import compute_safe_batch
from moe_model import CSAMoEConfig, CSAMoEForCausalLM
from spec_decode import speculative_generate
from benchmark_generate import benchmark_generate

# ---- SFT-specific settings (all editable here) ------------------------------
SFT_DATASET_FILES = ["sft_t2t_mini.jsonl", "dpo.jsonl"]
EPOCHS = 1
WARMUP_FRACTION = 0.05
MAP_NUM_PROC = 4
DATALOADER_NUM_WORKERS = 2
PERSISTENT_WORKERS = True
TRAIN_OPEN_THINKING = True
GEN_MAX_NEW_TOKENS = 512
GEN_TEMPERATURE = 0.6
GEN_TOP_P = 0.9
GEN_REPETITION_PENALTY = 1.15
GEN_OPEN_THINKING = True
TOKENIZER_LOCAL_DIR = "sft_tokenizer"
SFT_DATA_LOCAL_DIR = "sft_tokenized"

TEST_PROMPTS = [
    ("Reasoning", "Explain why water boils faster at high altitudes in two short sentences."),
    ("Python", "Write a Python function to check if a number is prime."),
]

# ==============================================================================
# DDP INIT
# ==============================================================================
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
device = f"cuda:{local_rank}"
dist.init_process_group(
    backend="nccl",
    timeout=datetime.timedelta(hours=4),
    device_id=torch.device("cuda", local_rank),
)
world_size = dist.get_world_size()
rank = dist.get_rank()
is_main = (rank == 0)


def log(msg):
    if is_main:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def clean_memory():
    gc.collect()
    torch.cuda.empty_cache()


def barrier():
    dist.barrier(device_ids=[local_rank])


torch.manual_seed(SEED + local_rank)
np.random.seed(SEED + local_rank)
torch.cuda.manual_seed_all(SEED + local_rank)

if is_main:
    login(token=HF_TOKEN)
barrier()

try:
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
except Exception:
    pass

# ==============================================================================
# TOKENIZER + SFT DATA
# ==============================================================================
if is_main:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.save_pretrained(TOKENIZER_LOCAL_DIR)

    if os.path.exists(SFT_DATA_LOCAL_DIR):
        shutil.rmtree(SFT_DATA_LOCAL_DIR)
    if not os.path.exists(SFT_DATA_LOCAL_DIR):
        # Build ONE uniform in-memory dataset. concatenate_datasets cannot align
        # sft_t2t_mini's Json feature with dpo.jsonl's struct feature, and a
        # single-process .map over 900k rows is far too slow; one Python pass is fast.
        all_rows = []
        limit = SFT_MAX_EXAMPLES
        for sft_file in SFT_DATASET_FILES:
            log(f"Loading {sft_file} ...")
            jsonl_path = hf_hub_download(repo_id=DATASET_REPO, filename=sft_file, repo_type="dataset")
            ds = load_dataset("json", data_files=jsonl_path, split="train")
            if "conversations" in ds.column_names:
                convs_col = "conversations"
            elif "chosen" in ds.column_names and "rejected" in ds.column_names:
                ds = ds.rename_column("chosen", "conversations")
                convs_col = "conversations"
            elif "messages" in ds.column_names:
                ds = ds.rename_column("messages", "conversations")
                convs_col = "conversations"
            else:
                continue
            if limit is not None:
                ds = ds.select(range(min(limit, len(ds))))
            for convs in ds[convs_col]:
                if isinstance(convs, str):
                    try:
                        convs = json.loads(convs)
                    except Exception:
                        convs = []
                if not isinstance(convs, list):
                    convs = []
                all_rows.append({"conversations": json.dumps(convs, ensure_ascii=False)})
            if limit is not None and len(all_rows) >= limit:
                all_rows = all_rows[:limit]
                break
        sft_ds = Dataset.from_list(all_rows).shuffle(seed=SEED)
        log(f"SFT rows prepared: {len(sft_ds):,}")

        ASSISTANT_SPAN_RE = re.compile(r"<\|im_start\|>assistant\r?\n(.*?)<\|im_end\|>", re.DOTALL)

        def sanitize(convs):
            cleaned = []
            for msg in convs:
                if not isinstance(msg, dict):
                    continue
                m = dict(msg)
                m["role"] = str(m.get("role", "user"))
                m["content"] = str(m.get("content", "") or "")
                tc = m.get("tool_calls", None)
                if tc is None:
                    m["tool_calls"] = []
                elif isinstance(tc, str):
                    try:
                        m["tool_calls"] = json.loads(tc)
                    except Exception:
                        m["tool_calls"] = []
                if "tools" in m and isinstance(m["tools"], str):
                    try:
                        m["tools"] = json.loads(m["tools"])
                    except Exception:
                        m["tools"] = []
                cleaned.append(m)
            return cleaned

        def format_and_mask(example):
            convs = example.get("conversations", [])
            if isinstance(convs, str):
                try:
                    convs = json.loads(convs)
                except Exception:
                    convs = []
            if not convs:
                return {"input_ids": [], "labels": [], "attention_mask": []}
            convs = sanitize(convs)
            try:
                text = tokenizer.apply_chat_template(
                    convs, tokenize=False, add_generation_prompt=False, open_thinking=TRAIN_OPEN_THINKING
                )
            except TypeError:
                text = tokenizer.apply_chat_template(
                    convs, tokenize=False, add_generation_prompt=False
                )
            except Exception:
                return {"input_ids": [], "labels": [], "attention_mask": []}

            enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            ids = list(enc["input_ids"])
            offsets = enc["offset_mapping"]
            labels = [-100] * len(ids)
            starts = [s for s, _ in offsets]
            for m in ASSISTANT_SPAN_RE.finditer(text):
                lo = bisect.bisect_left(starts, m.start(1))
                hi = bisect.bisect_left(starts, m.end(0))
                if hi > lo:
                    labels[lo:hi] = ids[lo:hi]
            ids = ids[:SEQ_LEN]
            labels = labels[:SEQ_LEN]
            attention_mask = [1] * len(ids)
            return {"input_ids": ids, "labels": labels, "attention_mask": attention_mask}

        tokenized = sft_ds.map(
            format_and_mask,
            remove_columns=sft_ds.column_names,
            num_proc=MAP_NUM_PROC,
        )
        tokenized = tokenized.filter(
            lambda x: any(l != -100 for l in x["labels"]),
            num_proc=MAP_NUM_PROC,
        )
        tmp = SFT_DATA_LOCAL_DIR + ".tmp"
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        tokenized.save_to_disk(tmp)
        os.rename(tmp, SFT_DATA_LOCAL_DIR)
        log(f"Saved tokenized SFT dataset: {len(tokenized):,} examples")
        del sft_ds, tokenized
        clean_memory()

barrier()

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_LOCAL_DIR, trust_remote_code=True)
tokenized_sft = load_from_disk(SFT_DATA_LOCAL_DIR)
tokenized_sft.set_format(type="torch", columns=["input_ids", "labels", "attention_mask"])
log(f"SFT dataset ready: {len(tokenized_sft):,} examples")

# ==============================================================================
# LOAD PRETRAINED MoE
# ==============================================================================
log(f"Loading MoE checkpoint from {PRETRAIN_REPO} ...")
config_path = hf_hub_download(repo_id=PRETRAIN_REPO, filename="config.json")
with open(config_path) as f:
    cfg_dict = json.load(f)

try:
    config = CSAMoEConfig.from_pretrained(PRETRAIN_REPO)
except Exception:
    known = {
        "vocab_size", "hidden_size", "intermediate_size",
        "shared_expert_intermediate_size", "num_hidden_layers",
        "num_attention_heads", "head_dim", "kv_lora_rank",
        "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim",
        "q_lora_rank", "num_routed_experts", "num_experts_per_tok", "swa_window",
        "indexer_topk", "indexer_heads", "indexer_head_dim", "csa_modes",
        "max_position_embeddings", "rope_theta", "rms_norm_eps",
        "tie_word_embeddings", "aux_loss_alpha", "initializer_range",
        "bos_token_id", "eos_token_id", "pad_token_id",
        "spec_decoding_enabled", "num_medusa_heads", "medusa_hidden",
        "medusa_loss_weight", "kv_cache_dtype", "use_w13_fusion",
    }
    cfg_kwargs = {k: v for k, v in cfg_dict.items() if k in known}
    config = CSAMoEConfig(**cfg_kwargs)

config.use_cache = False
# Train with plain RoPE at the native context; YaRN is only in the saved inference config.
config.rope_parameters = None
config.max_position_embeddings = MAX_POSITION_EMBEDDINGS
raw_model = CSAMoEForCausalLM(config)

# Load the standard safetensors checkpoint. `from_pretrained` knows about our
# tied-embedding mapping and restores lm_head.weight from embed_tokens.weight.
raw_model = CSAMoEForCausalLM.from_pretrained(PRETRAIN_REPO, config=config)
raw_model = raw_model.to(device)

if USE_GRADIENT_CHECKPOINTING:
    raw_model.gradient_checkpointing_enable(every_n_layers=CHECKPOINT_EVERY_N_LAYERS)
    raw_model.gradient_checkpointing = True
    log("Gradient checkpointing enabled")

# ==============================================================================
# AUTO BATCH
# ==============================================================================
if AUTO_BATCH_FROM_VRAM:
    auto_b, grad_accum, compile_mode, ld = compute_safe_batch(
        raw_model,
        seq_len=SEQ_LEN,
        desired_per_gpu_batch=PER_GPU_BATCH_SIZE,
        desired_grad_accum=GRAD_ACCUM,
        vram_target_fraction=VRAM_TARGET_FRACTION,
        cuda_graph_reserve_bytes=CUDA_GRAPH_RESERVE_BYTES,
        max_per_gpu_batch=MAX_PER_GPU_BATCH_SIZE,
        use_8bit_adam=USE_8BIT_ADAMW,
        use_grad_checkpoint=USE_GRADIENT_CHECKPOINTING,
        kv_cache_dtype=KV_CACHE_DTYPE,
        mla_kv_lora_rank=KV_LORA_RANK,
        mla_qk_rope_head_dim=QK_ROPE_HEAD_DIM,
        mla_qk_nope_head_dim=QK_NOPE_HEAD_DIM,
        mla_v_head_dim=V_HEAD_DIM,
        mla_q_lora_rank=Q_LORA_RANK,
        num_heads=NUM_ATTENTION_HEADS,
        num_layers=NUM_HIDDEN_LAYERS,
        swa_window=SWA_WINDOW,
        indexer_topk=INDEXER_TOPK,
        indexer_heads=INDEXER_HEADS,
        indexer_head_dim=INDEXER_HEAD_DIM,
        csa_modes=CSA_MODES,
        device=device,
    )
    PER_GPU_BATCH_SIZE = auto_b
    GRAD_ACCUM = grad_accum
    COMPILE_MODE = compile_mode
    log(f"Auto-batch: resolved_b={PER_GPU_BATCH_SIZE} | grad_accum={GRAD_ACCUM} | mode={COMPILE_MODE}")

major, _ = torch.cuda.get_device_capability(local_rank)
dtype = torch.bfloat16 if major >= 8 else torch.float16
# Verify + benchmark custom Triton sparse-attention kernels on this GPU.
# Correctness (fwd+bwd vs SDPA) and throughput are checked before compile.
import sparse_attn_triton
_triton_ok, _triton_msg = sparse_attn_triton.verify_triton_backend(device, dtype, with_padding=True, pad_batch=PER_GPU_BATCH_SIZE)
if is_main:
    log(f"Custom Triton sparse attention: enabled={_triton_ok} ({_triton_msg})")
if _triton_ok and COMPILE_MODE == "reduce-overhead":
    COMPILE_MODE = "default"   # avoid CUDA graphs with active Triton custom op
    if is_main:
        log("CUDA graphs disabled (custom Triton backend active)")
barrier()

# Verify + benchmark grouped MoE GEMM and fused CE on this GPU.
from opt_verify import verify_optimisations
_opt_msg = verify_optimisations(device, dtype)
if is_main:
    log(f"Optimisation checks: {_opt_msg}")
barrier()

ddp_model = DDP(
    raw_model,
    device_ids=[local_rank],
    output_device=local_rank,
    find_unused_parameters=False,   # grouped GEMM touches all experts -> no unused params
    gradient_as_bucket_view=True,
    bucket_cap_mb=50,
)
model = torch.compile(ddp_model, mode=COMPILE_MODE) if USE_TORCH_COMPILE else ddp_model


def collate_fn(batch, pad_id, seq_len):
    bsz = len(batch)
    input_ids = torch.full((bsz, seq_len), pad_id, dtype=torch.long)
    labels = torch.full((bsz, seq_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bsz, seq_len), dtype=torch.long)
    for i, ex in enumerate(batch):
        ids = ex["input_ids"]
        lbl = ex["labels"]
        n = min(ids.numel() if isinstance(ids, torch.Tensor) else len(ids), seq_len)
        if isinstance(ids, torch.Tensor):
            input_ids[i, :n] = ids[:n].to(torch.long)
            labels[i, :n] = lbl[:n].to(torch.long)
        else:
            input_ids[i, :n] = torch.tensor(ids[:n], dtype=torch.long)
            labels[i, :n] = torch.tensor(lbl[:n], dtype=torch.long)
        attention_mask[i, :n] = 1
    return {"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask}


sampler = DistributedSampler(
    tokenized_sft, num_replicas=world_size, rank=rank, shuffle=True, seed=SEED
)
loader = DataLoader(
    tokenized_sft,
    batch_size=PER_GPU_BATCH_SIZE,
    sampler=sampler,
    drop_last=True,
    num_workers=DATALOADER_NUM_WORKERS,
    pin_memory=PIN_MEMORY,
    persistent_workers=(PERSISTENT_WORKERS and DATALOADER_NUM_WORKERS > 0),
    collate_fn=functools.partial(collate_fn, pad_id=tokenizer.pad_token_id, seq_len=SEQ_LEN),
)

if USE_8BIT_ADAMW:
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY
        )
        log("Using 8-bit AdamW")
    except ImportError:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY
        )
else:
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY
    )

steps_per_epoch = max(1, min(len(loader) // GRAD_ACCUM, SFT_MAX_STEPS))
total_steps = steps_per_epoch * EPOCHS
warmup_steps = int(total_steps * WARMUP_FRACTION)
scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

major, _ = torch.cuda.get_device_capability(local_rank)
dtype = torch.bfloat16 if major >= 8 else torch.float16
scaler = torch.amp.GradScaler("cuda", init_scale=(2**12 if getattr(config, "use_w13_fusion", False) else 65536), enabled=(dtype == torch.float16))
log(f"dtype={dtype} | GradScaler enabled={dtype == torch.float16}")

# ==============================================================================
# WARM-UP
# ==============================================================================
model.train()
if COMPILE_WARMUP and USE_TORCH_COMPILE:
    sampler.set_epoch(0)
    dummy = next(iter(loader))
    dummy = {k: v.to(device, non_blocking=True) for k, v in dummy.items()}
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        out = model(**dummy)
    out.loss.backward()
    optimizer.zero_grad(set_to_none=True)
    barrier()
    log("Compile warm-up finished")
    del dummy, out
    clean_memory()

# ==============================================================================
# TRAINING LOOP
# ==============================================================================
start_time = time.time()
for epoch in range(EPOCHS):
    sampler.set_epoch(epoch)
    epoch_sum = torch.zeros((), device=device)
    epoch_count = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader):
        if step + 1 > SFT_MAX_STEPS:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        is_accum_boundary = ((step + 1) % GRAD_ACCUM == 0) or (step == len(loader) - 1)
        sync_ctx = model.no_sync() if not is_accum_boundary else torch.enable_grad()
        with sync_ctx:
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                outputs = model(**batch)
                loss = outputs.loss / GRAD_ACCUM
            # A single non-finite batch (e.g. all-masked CE or fp16 overflow)
            # must not poison gradients or the epoch loss accumulator. Decide
            # collectively so DDP ranks never diverge on a skipped backward.
            finite = torch.tensor(int(torch.isfinite(loss).item()), device=device)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if finite.item():
                scaler.scale(loss).backward()

        if torch.isfinite(outputs.loss.detach()):
            epoch_sum += outputs.loss.detach()
            epoch_count += 1

        if is_accum_boundary:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

        if (step + 1) % LOG_EVERY == 0 or step == len(loader) - 1:
            t = (epoch_sum / max(1, epoch_count)).clone()
            dist.all_reduce(t, op=dist.ReduceOp.AVG)
            log(
                f"Epoch {epoch+1}/{EPOCHS} | step {step+1}/{len(loader)} | "
                f"loss {t.item():.4f} | lr {scheduler.get_last_lr()[0]:.2e}"
            )

    avg = (epoch_sum / max(1, epoch_count)).clone()
    dist.all_reduce(avg, op=dist.ReduceOp.AVG)
    log(f"Epoch {epoch+1} DONE | Avg loss {avg.item():.4f} | elapsed {time.time()-start_time:.1f}s")

# ==============================================================================
# SANITY GENERATION (no KV cache: this architecture recomputes full attention)
# ==============================================================================
if is_main:
    raw_model.eval()
    raw_model.config.use_cache = False
    messages = [{"role": "user", "content": TEST_PROMPTS[0][1]}]
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            open_thinking=GEN_OPEN_THINKING,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    input_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    with torch.no_grad():
        if getattr(raw_model.config, "spec_decoding_enabled", False) and raw_model.medusa_heads is not None:
            generated = speculative_generate(
                raw_model, input_ids, raw_model.medusa_heads,
                max_new_tokens=2, eos_token_id=tokenizer.eos_token_id,
            )
        else:
            generated = raw_model.generate(
                input_ids=input_ids,
                max_new_tokens=2,
                do_sample=False,
                use_cache=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
    log(f"Sanity generation: {tokenizer.decode(generated[0], skip_special_tokens=True)[:200]!r}")
    if BENCHMARK_GENERATE:
        benchmark_generate(raw_model, tokenizer, TEST_PROMPTS[0][1], max_new_tokens=8)
    raw_model.train()

# ==============================================================================
# SAVE
# ==============================================================================
if is_main:
    raw_model.eval()
    raw_model.config.use_cache = False
    if ENABLE_INFERENCE_ROPE_SCALING:
        raw_model.config.rope_parameters = INFERENCE_ROPE_PARAMETERS
        raw_model.config.max_position_embeddings = INFERENCE_MAX_POSITION_EMBEDDINGS
    save_dir = "./slm-250m-moe-csa2-instruct"
    raw_model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=SFT_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=save_dir,
        repo_id=SFT_REPO,
        repo_type="model",
        commit_message=f"SFT checkpoint ({SFT_MAX_STEPS} steps)",
    )
    log(f"SFT complete: {SFT_REPO}")

barrier()
dist.destroy_process_group()