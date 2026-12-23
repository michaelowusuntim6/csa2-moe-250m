# ==============================================================================
# PRETRAINING — 252M MoE + CSA2 + MLA + INT8 KV CACHE
# ==============================================================================
import datetime
import gc
import json
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download, login, repo_exists
from transformers import AutoTokenizer

from config_csa2 import (
    USERNAME, HF_TOKEN, TOKENIZER_REPO, PRETRAIN_REPO,
    VOCAB_SIZE, HIDDEN_SIZE, INTERMEDIATE_SIZE, SHARED_EXPERT_INTERMEDIATE,
    NUM_HIDDEN_LAYERS, NUM_ATTENTION_HEADS, HEAD_DIM,
    KV_LORA_RANK, QK_ROPE_HEAD_DIM, QK_NOPE_HEAD_DIM, V_HEAD_DIM, Q_LORA_RANK,
    NUM_ROUTED_EXPERTS, NUM_EXPERTS_PER_TOK, AUX_LOSS_ALPHA,
    SPEC_DECODING_ENABLED, NUM_MEDUSA_HEADS, MEDUSA_HIDDEN, MEDUSA_LOSS_WEIGHT,
    SWA_WINDOW, INDEXER_TOPK, INDEXER_TOPK_MAX, INDEXER_HEADS, INDEXER_HEAD_DIM,
    CSA_MODES, SEQ_LEN, MAX_POSITION_EMBEDDINGS, ROPE_THETA, RMS_NORM_EPS,
    INITIALIZER_RANGE_BASE, ENABLE_INFERENCE_ROPE_SCALING, INFERENCE_ROPE_PARAMETERS,
    INFERENCE_MAX_POSITION_EMBEDDINGS, KV_CACHE_DTYPE, INT8_KV_PER_CHANNEL,
    USE_8BIT_ADAMW, USE_GRADIENT_CHECKPOINTING, CHECKPOINT_EVERY_N_LAYERS, GRAD_ACCUM, PER_GPU_BATCH_SIZE,
    USE_W13_FUSION,
    MAX_STEPS, LR, WARMUP_STEPS, MIN_LR, WEIGHT_DECAY, BETAS, GRAD_CLIP,
    AUTO_BATCH_FROM_VRAM, VRAM_TARGET_FRACTION, CUDA_GRAPH_RESERVE_BYTES,
    MAX_PER_GPU_BATCH_SIZE, PIN_MEMORY, USE_TORCH_COMPILE, COMPILE_MODE,
    COMPILE_WARMUP, LOG_EVERY,
    DATASET_REPO, PRETRAIN_FILE, FILTER_SHORT_TEXTS, MIN_TEXT_CHARS,
    FILTER_NUM_PROC, PACK_NUM_WORKERS, PACK_BATCH_SIZE, SEED,
)
from memory_regulator import compute_safe_batch
from moe_model import CSAMoEConfig, CSAMoEForCausalLM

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
# TOKENIZER + DATA
# ==============================================================================
if is_main:
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    VOCAB_SIZE = int(len(tokenizer))
    tokenizer.save_pretrained("moe_tokenizer")
    log(f"Tokenizer vocab size: {VOCAB_SIZE:,}")

    if not os.path.exists("train.bin"):
        log(f"Downloading {DATASET_REPO}/{PRETRAIN_FILE} ...")
        t0 = time.time()
        jsonl_path = hf_hub_download(repo_id=DATASET_REPO, filename=PRETRAIN_FILE, repo_type="dataset")
        log(f"  downloaded in {time.time()-t0:.1f}s")

        ds = load_dataset("json", data_files=jsonl_path, split="train")
        if FILTER_SHORT_TEXTS:
            ds = ds.filter(
                lambda x: isinstance(x.get("text"), str) and len(x["text"].strip()) >= MIN_TEXT_CHARS,
                num_proc=FILTER_NUM_PROC,
            )
        ds = ds.shuffle(seed=SEED)
        log("Packing train.bin ...")
        t0 = time.time()
        eos_id = tokenizer.eos_token_id
        tmp = "train.bin.tmp"
        total_tokens = 0
        with open(tmp, "wb") as f:
            for start in range(0, len(ds), 5000):
                texts = [t for t in ds[start:start + 5000]["text"] if t]
                if not texts:
                    continue
                enc = tokenizer(texts, add_special_tokens=False)["input_ids"]
                flat = []
                for ids in enc:
                    flat.extend(ids)
                    flat.append(eos_id)
                if flat:
                    np.asarray(flat, dtype=np.uint16).tofile(f)
                    total_tokens += len(flat)
        os.replace(tmp, "train.bin")
        log(f"train.bin ready: {total_tokens:,} tokens | {time.time()-t0:.1f}s")
        del ds
        clean_memory()

barrier()

tokenizer = AutoTokenizer.from_pretrained("moe_tokenizer", trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
VOCAB_SIZE = int(len(tokenizer))
eos_id = tokenizer.eos_token_id

# ==============================================================================
# MODEL
# ==============================================================================
initializer_range = INITIALIZER_RANGE_BASE / math.sqrt(2 * NUM_HIDDEN_LAYERS)

config = CSAMoEConfig(
    vocab_size=VOCAB_SIZE,
    hidden_size=HIDDEN_SIZE,
    intermediate_size=INTERMEDIATE_SIZE,
    shared_expert_intermediate_size=SHARED_EXPERT_INTERMEDIATE,
    num_hidden_layers=NUM_HIDDEN_LAYERS,
    num_attention_heads=NUM_ATTENTION_HEADS,
    head_dim=HEAD_DIM,
    kv_lora_rank=KV_LORA_RANK,
    qk_rope_head_dim=QK_ROPE_HEAD_DIM,
    qk_nope_head_dim=QK_NOPE_HEAD_DIM,
    v_head_dim=V_HEAD_DIM,
    q_lora_rank=Q_LORA_RANK,
    num_routed_experts=NUM_ROUTED_EXPERTS,
    num_experts_per_tok=NUM_EXPERTS_PER_TOK,
    swa_window=SWA_WINDOW,
    indexer_topk=INDEXER_TOPK,
    indexer_heads=INDEXER_HEADS,
    indexer_head_dim=INDEXER_HEAD_DIM,
    csa_modes=CSA_MODES,
    max_position_embeddings=MAX_POSITION_EMBEDDINGS,
    rope_theta=ROPE_THETA,
    rms_norm_eps=RMS_NORM_EPS,
    tie_word_embeddings=True,
    aux_loss_alpha=AUX_LOSS_ALPHA,
    spec_decoding_enabled=SPEC_DECODING_ENABLED,
    num_medusa_heads=NUM_MEDUSA_HEADS,
    medusa_hidden=MEDUSA_HIDDEN,
    medusa_loss_weight=MEDUSA_LOSS_WEIGHT,
    kv_cache_dtype=KV_CACHE_DTYPE,
    use_w13_fusion=USE_W13_FUSION,
    initializer_range=initializer_range,
    bos_token_id=tokenizer.bos_token_id or tokenizer.eos_token_id,
    eos_token_id=eos_id,
    pad_token_id=tokenizer.pad_token_id,
)
config.use_cache = False

raw_model = CSAMoEForCausalLM(config).to(device)
total_params = sum(p.numel() for p in raw_model.parameters())
log(f"Model Parameters: {total_params:,} (~{total_params/1e6:.2f}M)")

if USE_GRADIENT_CHECKPOINTING:
    raw_model.gradient_checkpointing_enable(every_n_layers=CHECKPOINT_EVERY_N_LAYERS)
    raw_model.gradient_checkpointing = True
    log("Gradient checkpointing enabled")

# ==============================================================================
# AUTO BATCH FROM VRAM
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
    log(f"Auto-batch resolved: resolved_b={PER_GPU_BATCH_SIZE} | grad_accum={GRAD_ACCUM} | mode={COMPILE_MODE}")
    log(
        f"  VRAM={ld['total_vram_gb']:.2f}GB | budget={ld['budget_gb']:.2f}GB | "
        f"act/tok={ld['act_kb_per_token']:.1f}KB | logits/tok={ld['logits_kb_per_token']:.1f}KB | "
        f"kv/tok={ld['kv_bytes_per_token']}B"
    )

major, _ = torch.cuda.get_device_capability(local_rank)
dtype = torch.bfloat16 if major >= 8 else torch.float16
# Verify + benchmark custom Triton sparse-attention kernels on this GPU.
# Correctness (fwd+bwd vs SDPA) and throughput are checked before compile.
import sparse_attn_triton
_triton_ok, _triton_msg = sparse_attn_triton.verify_triton_backend(device, dtype)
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

# ==============================================================================
# DDP + COMPILE
# ==============================================================================
ddp_model = DDP(
    raw_model,
    device_ids=[local_rank],
    output_device=local_rank,
    find_unused_parameters=False,   # grouped GEMM touches all experts -> no unused params
    gradient_as_bucket_view=True,
    bucket_cap_mb=50,
)
if USE_TORCH_COMPILE:
    model = torch.compile(ddp_model, mode=COMPILE_MODE)
    log(f"torch.compile enabled (mode={COMPILE_MODE})")
else:
    model = ddp_model

# ==============================================================================
# DTYPE + SCALER (dtype must come before scaler)
# ==============================================================================
major, _ = torch.cuda.get_device_capability(local_rank)
dtype = torch.bfloat16 if major >= 8 else torch.float16
scaler = torch.amp.GradScaler("cuda", init_scale=(2**12 if USE_W13_FUSION else 65536), enabled=(dtype == torch.float16))
log(f"dtype={dtype} | GradScaler enabled={dtype == torch.float16}")

# ==============================================================================
# OPTIMIZER
# ==============================================================================
if USE_8BIT_ADAMW:
    try:
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(
            model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY
        )
        log("Using 8-bit AdamW")
    except ImportError:
        log("bitsandbytes not installed; falling back to fp32 AdamW")
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
else:
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)

# ==============================================================================
# STREAMING DATA
# ==============================================================================
train_mm = np.memmap("train.bin", dtype=np.uint16, mode="r")
N_TOKENS = len(train_mm)
log(f"train.bin: {N_TOKENS:,} tokens on CPU memmap")

_cpu_offsets = np.arange(SEQ_LEN, dtype=np.int64)


def get_batch():
    ix = np.random.randint(0, N_TOKENS - SEQ_LEN - 1, size=(int(PER_GPU_BATCH_SIZE),))
    batch_np = train_mm[ix[:, None] + _cpu_offsets[None, :]]
    batch = torch.from_numpy(batch_np.astype(np.int64))
    if PIN_MEMORY and torch.cuda.is_available():
        batch = batch.pin_memory()
    return batch.to(device, non_blocking=True)


def get_lr(step):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * progress))


# ==============================================================================
# WARM-UP
# ==============================================================================
model.train()
if COMPILE_WARMUP and USE_TORCH_COMPILE:
    log("Compile warm-up ...")
    t0 = time.time()
    dummy = get_batch()
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", dtype=dtype):
        out = model(input_ids=dummy, labels=dummy)
    out.loss.backward()
    optimizer.zero_grad(set_to_none=True)
    barrier()
    log(f"Compile warm-up finished in {time.time()-t0:.1f}s.")
    del dummy, out
    clean_memory()

# ==============================================================================
# TRAINING LOOP
# ==============================================================================
tokens_per_step = int(PER_GPU_BATCH_SIZE * world_size * SEQ_LEN * GRAD_ACCUM)
log(f"Starting pretraining: {MAX_STEPS} steps | {tokens_per_step:,} global tokens/step")
start_time = time.time()
for step in range(MAX_STEPS):
    lr = get_lr(step)
    for pg in optimizer.param_groups:
        pg["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    loss_accum = torch.zeros((), device=device)

    for micro_step in range(GRAD_ACCUM):
        sync_ctx = model.no_sync() if (micro_step < GRAD_ACCUM - 1) else torch.enable_grad()
        with sync_ctx:
            batch = get_batch()
            with torch.amp.autocast(device_type="cuda", dtype=dtype):
                outputs = model(input_ids=batch, labels=batch)
            loss = outputs.loss / GRAD_ACCUM
            scaler.scale(loss).backward()
            loss_accum += loss.detach()

    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    scaler.step(optimizer)
    scaler.update()

    if (step + 1) % LOG_EVERY == 0 or step == 0:
        dist.all_reduce(loss_accum, op=dist.ReduceOp.AVG)
        elapsed = time.time() - start_time
        tok_sec = ((step + 1) * tokens_per_step) / max(elapsed, 1e-6)
        log(
            f"Step {step+1:4d}/{MAX_STEPS} | Loss: {loss_accum.item():.4f} | "
            f"LR: {lr:.2e} | Speed: {tok_sec:,.0f} tok/s"
        )

barrier()
log(f"Training finished in {time.time()-start_time:.1f}s. | Peak VRAM: {torch.cuda.max_memory_allocated(device)/1e9:.2f}GB")

# ==============================================================================
# SAVE
# ==============================================================================
if is_main:
    # The architecture has no incremental KV cache; be explicit about it.
    raw_model.config.use_cache = False
    if ENABLE_INFERENCE_ROPE_SCALING:
        raw_model.config.rope_parameters = INFERENCE_ROPE_PARAMETERS
        raw_model.config.max_position_embeddings = INFERENCE_MAX_POSITION_EMBEDDINGS
    save_dir = "./slm-250m-moe-csa2-base"
    raw_model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    # Only standard safetensors are uploaded; no .pt checkpoint is ever written.
    api = HfApi(token=HF_TOKEN)
    api.create_repo(repo_id=PRETRAIN_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=save_dir,
        repo_id=PRETRAIN_REPO,
        repo_type="model",
        commit_message=f"Pretrain checkpoint ({MAX_STEPS} steps)",
    )
    log(f"Pushed safetensors model + tokenizer to {PRETRAIN_REPO}")

barrier()
dist.destroy_process_group()