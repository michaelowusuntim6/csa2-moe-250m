# ==============================================================================
# MOE MODEL ASSEMBLY — CSAMoEForCausalLM (gradient-checkpoint compatible)
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as ckpt_checkpoint
from transformers import PreTrainedModel, PretrainedConfig, GenerationMixin
from transformers.modeling_outputs import CausalLMOutputWithPast

import fused_ce
from fused_ce import chunked_linear_ce
from csa2_layers import (
    MLARMSNorm,
    MLARotaryEmbedding,
    MLAAttention,
    LightningIndexer,
    INT8KVCache,
    MoEBlock,
)


class MedusaHeads(nn.Module):
    """Medusa draft heads: predict tokens t+1..t+K from one hidden state."""
    def __init__(self, hidden_size, vocab_size, num_heads=4, medusa_hidden=64):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, medusa_hidden, bias=False),
                nn.SiLU(),
                nn.Linear(medusa_hidden, vocab_size, bias=False),
            )
            for _ in range(num_heads)
        ])

    def forward(self, hidden_states):
        return [head(hidden_states) for head in self.heads]


class CSAMoEConfig(PretrainedConfig):
    model_type = "csa_moe"

    def __init__(
        self,
        vocab_size=13053,
        hidden_size=256,
        intermediate_size=264,
        shared_expert_intermediate_size=96,
        num_hidden_layers=20,
        num_attention_heads=4,
        head_dim=64,
        kv_lora_rank=128,
        qk_rope_head_dim=32,
        qk_nope_head_dim=32,
        v_head_dim=64,
        q_lora_rank=64,
        num_routed_experts=60,
        num_experts_per_tok=1,
        swa_window=512,
        indexer_topk=512,
        indexer_heads=4,
        indexer_head_dim=64,
        csa_modes=None,
        max_position_embeddings=2048,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        aux_loss_alpha=0.01,
        initializer_range=0.02,
        spec_decoding_enabled=False,
        num_medusa_heads=4,
        medusa_hidden=64,
        medusa_loss_weight=0.2,
        kv_cache_dtype="int8",
        use_fused_ce=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        **kwargs,
    ):
        # v5 validates rope_parameters inside PretrainedConfig.__init__, so these
        # two attributes must exist BEFORE that call returns.
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.kv_lora_rank = kv_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.num_routed_experts = num_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.swa_window = swa_window
        self.indexer_topk = indexer_topk
        self.indexer_heads = indexer_heads
        self.indexer_head_dim = indexer_head_dim
        self.csa_modes = csa_modes or (
            ["swa", "swa"]
            + ["full", "reuse", "reuse", "reuse", "reuse"]
            + ["full", "reuse", "reuse", "reuse", "reuse"]
            + ["full", "reuse", "reuse", "reuse", "reuse"]
            + ["full", "reuse", "reuse"]
        )
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.aux_loss_alpha = aux_loss_alpha
        self.initializer_range = initializer_range
        self.spec_decoding_enabled = spec_decoding_enabled
        self.num_medusa_heads = num_medusa_heads
        self.medusa_hidden = medusa_hidden
        self.medusa_loss_weight = medusa_loss_weight
        self.kv_cache_dtype = kv_cache_dtype
        self.use_fused_ce = use_fused_ce


class CSA2BlockV2(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.mode = config.csa_modes[layer_idx] if layer_idx < len(config.csa_modes) else "reuse"
        self.input_layernorm = MLARMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_attention_layernorm = MLARMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = MLAAttention(config, layer_idx)
        self.moe = MoEBlock(
            config.hidden_size,
            config.num_routed_experts,
            config.num_experts_per_tok,
            config.intermediate_size,
            config.shared_expert_intermediate_size,
            init_std=config.initializer_range,
        )
        self.indexer = (
            LightningIndexer(
                config.hidden_size,
                config.indexer_heads,
                config.indexer_head_dim,
                config.indexer_topk,
            )
            if self.mode in ("full", "reindex")
            else None
        )
        previous_full = [i for i, m in enumerate(config.csa_modes[:layer_idx]) if m == "full"]
        self.source_full = previous_full[-1] if previous_full else None

    def _cache_for(self, kv_cache, layer_idx):
        if kv_cache is None:
            return None
        cache = kv_cache.get(layer_idx)
        if cache is None:
            cache = INT8KVCache(
                dtype=getattr(self.config, "kv_cache_dtype", "int8"),
                per_channel=True,
            )
            kv_cache[layer_idx] = cache
        return cache

    def forward(
        self,
        hidden_states,
        kv_cache=None,
        position_ids=None,
        attention_mask=None,
        return_aux=False,
        padding_mask=None,
    ):
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)

        if self.mode == "swa":
            attn_out = self.attn(
                normed,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_global=False,
                swa_window=self.config.swa_window,
                padding_mask=padding_mask,
            )
            hidden_states = residual + attn_out
        elif self.mode == "full":
            attn_out, k_full, v_full = self.attn(
                normed,
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_global=True,
                swa_window=self.config.swa_window,
                return_kv=True,
                padding_mask=padding_mask,
            )
            hidden_states = residual + attn_out
            cache = self._cache_for(kv_cache, self.layer_idx)
            if cache is not None:
                cache.append(k_full, v_full)
                if self.indexer is not None:
                    _, _, cache.last_topk = self.indexer(normed)
        else:
            # reuse / reindex: read INT8 KV from the paired full layer and attend
            # only to its indexer-selected tokens plus the local causal chunk.
            src = self.source_full  # reindex re-runs the indexer on the same source cache
            cache = self._cache_for(kv_cache, src) if src is not None else None
            topk = None
            if self.mode == "reindex" and self.indexer is not None:
                _, _, topk = self.indexer(normed)
            elif cache is not None:
                topk = cache.last_topk
            if cache is not None and topk is not None and cache.k_cache is not None:
                attn_out = self.attn(
                    normed,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_global=False,
                    swa_window=self.config.swa_window,
                    sparse_cache=cache,
                    topk_indices=topk,
                    padding_mask=padding_mask,
                )
            else:
                attn_out = self.attn(
                    normed,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    use_global=True,
                    swa_window=self.config.swa_window,
                    padding_mask=padding_mask,
                )
            hidden_states = residual + attn_out

        residual = hidden_states
        normed = self.post_attention_layernorm(hidden_states)
        moe_out, aux_loss = self.moe(normed, return_aux=True)
        hidden_states = residual + moe_out

        if return_aux:
            return hidden_states, aux_loss
        return hidden_states


class CSAMoEForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = CSAMoEConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    # v5 wants a DICT {tied_key: source_key}. embed_tokens is a DIRECT attribute
    # of this top-level class (there is no self.model wrapper).
    _tied_weights_keys = {"lm_head.weight": "embed_tokens.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [CSA2BlockV2(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = MLARMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.medusa_heads = (
            MedusaHeads(
                config.hidden_size,
                config.vocab_size,
                getattr(config, "num_medusa_heads", 4),
                getattr(config, "medusa_hidden", 64),
            )
            if getattr(config, "spec_decoding_enabled", False)
            else None
        )

        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.gradient_checkpointing = False
        self.ckpt_every_n = 1
        self.post_init()

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None,
                                      every_n_layers=1, **kwargs):
        """Sm75 selective checkpointing: recompute only every n-th layer."""
        self.gradient_checkpointing = True
        self.ckpt_every_n = max(1, int(every_n_layers))
        self._gradient_checkpointing_func = ckpt_checkpoint

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        labels=None,
        use_cache=False,
        past_key_values=None,
        cache=None,
        output_hidden_states=False,
        logits_to_keep=None,
        return_dict=True,
        **kwargs,
    ):
        bsz, seq_len = input_ids.shape
        hidden_states = self.embed_tokens(input_ids)
        all_hidden_states = [hidden_states] if output_hidden_states else None

        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)


        # CSA2 caches are built inside this forward call: full layers quantise
        # their K/V to INT8, reuse/reindex layers read indexer-selected entries.
        # GenerationMixin caches are not used (generate() passes use_cache=False).
        layer_cache = {}

        use_ckpt = getattr(self, "gradient_checkpointing", False) and self.training
        ckpt_every_n = max(1, int(getattr(self, "ckpt_every_n", 1)))
        aux_loss_total = None

        for layer in self.layers:
            if use_ckpt and (layer.layer_idx % ckpt_every_n == 0):
                def _run_layer(h, pos, mask, _layer=layer):
                    return _layer(
                        h,
                        kv_cache=layer_cache,
                        position_ids=pos,
                        attention_mask=mask,
                        return_aux=True,
                        padding_mask=mask,
                    )
                hidden_states, aux = ckpt_checkpoint(
                    _run_layer,
                    hidden_states,
                    position_ids,
                    attention_mask,
                    use_reentrant=False,
                )
            else:
                hidden_states, aux = layer(
                    hidden_states,
                    kv_cache=layer_cache,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    return_aux=True,
                    padding_mask=attention_mask,
                )
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            if aux is not None:
                aux_loss_total = aux if aux_loss_total is None else (aux_loss_total + aux)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states.append(hidden_states)

        loss = None
        logits = None
        if labels is not None and fused_ce.ENABLED and getattr(self, "use_fused_ce", True):
            # Chunked linear CE: never materialises [B*S, V] logits.
            shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.size(-1))
            shift_labels = labels[:, 1:].reshape(-1)
            loss = chunked_linear_ce(shift_hidden, self.lm_head.weight, shift_labels, 2048)
            if aux_loss_total is not None and getattr(self.config, "aux_loss_alpha", 0.0) > 0:
                loss = loss + self.config.aux_loss_alpha * aux_loss_total / len(self.layers)
            if self.medusa_heads is not None:
                medusa_loss = 0.0
                used = 0
                for k, head in enumerate(self.medusa_heads.heads, start=1):
                    if k >= seq_len:
                        break
                    feat = head[:-1](hidden_states[:, :-k, :]).reshape(-1, head[-1].in_features)
                    target = labels[:, k:].reshape(-1)
                    medusa_loss = medusa_loss + chunked_linear_ce(feat, head[-1].weight, target, 2048)
                    used += 1
                if used:
                    loss = loss + getattr(self.config, "medusa_loss_weight", 0.2) * medusa_loss / used
        else:
            lm_input = hidden_states
            if logits_to_keep is not None and labels is None:
                lm_input = hidden_states[:, -int(logits_to_keep):, :]
            logits = self.lm_head(lm_input)
            if labels is not None:
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
                if aux_loss_total is not None and getattr(self.config, "aux_loss_alpha", 0.0) > 0:
                    loss = loss + self.config.aux_loss_alpha * aux_loss_total / len(self.layers)
                if self.medusa_heads is not None:
                    medusa_loss = 0.0
                    used = 0
                    for k, head in enumerate(self.medusa_heads.heads, start=1):
                        if k >= seq_len:
                            break
                        draft = head(hidden_states[:, :-k, :])
                        target = labels[:, k:]
                        medusa_loss = medusa_loss + F.cross_entropy(
                            draft.reshape(-1, draft.size(-1)), target.reshape(-1), ignore_index=-100,
                        )
                        used += 1
                    if used:
                        loss = loss + getattr(self.config, "medusa_loss_weight", 0.2) * medusa_loss / used

        if not return_dict:
            return (logits, loss) if loss is not None else (logits,)
        # "past_key_values" is accepted by both older v5 (native field) and newer
        # v5 (BC-renamed to `cache`), so keep the portable spelling.
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
        )
