# ==============================================================================
# CONFIG — ALL SETTINGS AT TOP
# ==============================================================================

# ---- Hugging Face ------------------------------------------------------------
USERNAME = "YOUR_HF_USERNAME"
HF_TOKEN = "YOUR_HF_TOKEN"  # paste your HF write token from https://huggingface.co/settings/tokens
TOKENIZER_REPO = f"{USERNAME}/minimind-3-english-vocab"
PRETRAIN_REPO = f"{USERNAME}/slm-250m-moe-csa2-base"
SFT_REPO = f"{USERNAME}/slm-250m-moe-csa2-instruct"

# ---- Full-run budgets --------------------------------------------------------
# Real repos; no smoke suffix or caps.
MAX_STEPS = 20000                     # ~491M tokens at 24,576 global tokens/step
SFT_MAX_EXAMPLES = 20000              # rows read per SFT file
SFT_MAX_STEPS = 1000                  # SFT training steps

# ---- Model architecture ------------------------------------------------------
VOCAB_SIZE = 13053                    # runtime len(tokenizer)
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 264               # per routed expert
SHARED_EXPERT_INTERMEDIATE = 96
NUM_HIDDEN_LAYERS = 20
NUM_ATTENTION_HEADS = 4
HEAD_DIM = 64

# ---- MLA ---------------------------------------------------------------------
KV_LORA_RANK = 128
QK_ROPE_HEAD_DIM = 32
QK_NOPE_HEAD_DIM = 32
V_HEAD_DIM = 64
Q_LORA_RANK = 64

# ---- MoE ---------------------------------------------------------------------
NUM_ROUTED_EXPERTS = 60
NUM_EXPERTS_PER_TOK = 1 
AUX_LOSS_ALPHA = 0.01

# ---- CSA2 / SWA / Indexer ----------------------------------------------------
SWA_WINDOW = 512
INDEXER_TOPK = 512                    # default; max 1024
INDEXER_TOPK_MAX = 1024
INDEXER_HEADS = 4
INDEXER_HEAD_DIM = 64
CSA_MODES = [
    "swa", "swa",                     # 0-1: SWA-only
    "full", "reuse", "reuse", "reuse", "reuse",  # 2-6
    "full", "reuse", "reuse", "reuse", "reuse",  # 7-11
    "full", "reuse", "reuse", "reuse", "reuse",  # 12-16
    "full", "reuse", "reuse",                    # 17-19
]

# ---- Context / RoPE ----------------------------------------------------------
SEQ_LEN = 2048                        # validated on T4x2 (12.1GB peak at b=6)
MAX_POSITION_EMBEDDINGS = 2048
ROPE_THETA = 10000.0
RMS_NORM_EPS = 1e-5
INITIALIZER_RANGE_BASE = 0.02
ENABLE_INFERENCE_ROPE_SCALING = True
# transformers v5 canonical key is rope_parameters (and "rope_type", not v4 "type").
INFERENCE_ROPE_PARAMETERS = {
    "rope_type": "yarn",
    "factor": 4,
    "original_max_position_embeddings": 2048,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
}
INFERENCE_MAX_POSITION_EMBEDDINGS = 8192

# ---- KV cache precision ------------------------------------------------------
KV_CACHE_DTYPE = "int8"               # "int8" or "fp16"
INT8_KV_PER_CHANNEL = False           # actual: per-token scale (amax(dim=-1)) for K and V

# ---- Optimizer / memory ------------------------------------------------------
USE_8BIT_ADAMW = True
USE_GRADIENT_CHECKPOINTING = False            # grouped MoE fits T4 16GB without recompute
CHECKPOINT_EVERY_N_LAYERS = 1             # used only if checkpointing re-enabled
GRAD_ACCUM = 1                         # desired; auto-adjusted
PER_GPU_BATCH_SIZE = 6                 # desired; auto-adjusted (12.1GB peak at b=6)
LR = 6e-4
WARMUP_STEPS = 200                     # 1% of MAX_STEPS
MIN_LR = 1e-5
WEIGHT_DECAY = 0.05
BETAS = (0.9, 0.95)
GRAD_CLIP = 1.0

# ---- Auto memory regulator ---------------------------------------------------
AUTO_BATCH_FROM_VRAM = True
VRAM_TARGET_FRACTION = 0.80
CUDA_GRAPH_RESERVE_BYTES = int(1.5 * 1024**3)
MAX_PER_GPU_BATCH_SIZE = 64
PIN_MEMORY = True

# ---- Speculative decoding (next turn) ----------------------------------------
SPEC_DECODING_ENABLED = True           # Medusa heads + speculative decoding enabled
USE_W13_FUSION = False                  # opt-in: fused gate+up (startup-verified; default v30)
BENCHMARK_GENERATE = True               # measure gen tok/s + Medusa acceptance after SFT
# Startup benchmarks verify + time the custom Triton kernels (sparse attention,
# grouped MoE GEMM, fused RMSNorm) and fall back automatically on any regression.
USE_TRITON_ATTN = True
NUM_MEDUSA_HEADS = 4
MEDUSA_HIDDEN = 64
MEDUSA_LOSS_WEIGHT = 0.2

# ---- Performance -------------------------------------------------------------
USE_TORCH_COMPILE = True
COMPILE_MODE = "default"               # no CUDA graphs: safer with custom Triton kernels
COMPILE_WARMUP = True
LOG_EVERY = 50

# ---- Data --------------------------------------------------------------------
DATASET_REPO = "jingyaogong/minimind_dataset"
PRETRAIN_FILE = "pretrain_t2t_mini.jsonl"
FILTER_SHORT_TEXTS = True
MIN_TEXT_CHARS = 50
FILTER_NUM_PROC = 4
PACK_NUM_WORKERS = 4
PACK_BATCH_SIZE = 8000
SEED = 42