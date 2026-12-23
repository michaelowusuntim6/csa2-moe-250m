# ==============================================================================
# SPECULATIVE DECODING — Medusa heads + verification (wired into SFT sanity gen)
# ==============================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F

from config_csa2 import (
    NUM_MEDUSA_HEADS, MEDUSA_HIDDEN, VOCAB_SIZE, HIDDEN_SIZE
)


class MedusaHeads(nn.Module):
    """Kept for callers that want a standalone head module.

    The model itself owns its heads (`model.medusa_heads`) so they are saved with
    the safetensors checkpoint.
    """
    def __init__(self, hidden_size=HIDDEN_SIZE, vocab_size=VOCAB_SIZE, num_heads=NUM_MEDUSA_HEADS, medusa_hidden=MEDUSA_HIDDEN):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size, medusa_hidden, bias=False),
                nn.SiLU(),
                nn.Linear(medusa_hidden, vocab_size, bias=False),
            )
            for _ in range(num_heads)
        ])

    def forward(self, last_hidden_state):
        return [head(last_hidden_state) for head in self.heads]


@torch.no_grad()
def speculative_generate(
    model, input_ids, medusa_heads=None, max_new_tokens=64, eos_token_id=None,
    temperature=0.0, use_cache=False,
):
    """Medusa-style drafting with single-pass verification.

    Draft K tokens from the last hidden state, verify all of them with one target
    forward, and accept the longest matching prefix. The model has no incremental
    KV cache, so every call is a full recomputation (use_cache=False).
    """
    heads = medusa_heads if medusa_heads is not None else getattr(model, "medusa_heads", None)
    if heads is None:
        return model.generate(
            input_ids=input_ids, max_new_tokens=max_new_tokens,
            do_sample=temperature > 0, temperature=max(temperature, 1e-6),
            use_cache=False, eos_token_id=eos_token_id,
        )

    generated = input_ids.clone()
    for _ in range(max_new_tokens):
        out = model(input_ids=generated, use_cache=False, output_hidden_states=True)
        # hidden_states includes embeddings + every layer + final norm. The heads
        # are trained on the last layer output (before the final norm).
        if out.hidden_states and len(out.hidden_states) >= 2:
            last_hidden = out.hidden_states[-2][:, -1, :]
        else:
            last_hidden = out.logits[:, -1, :]  # extremely small models only

        draft_logits_list = heads(last_hidden)
        draft_tokens = []
        for logits in draft_logits_list:
            if temperature > 0:
                probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
                tok = torch.multinomial(probs, num_samples=1)
            else:
                tok = logits.argmax(dim=-1, keepdim=True)
            draft_tokens.append(tok)

        draft_seq = torch.cat(draft_tokens, dim=1)
        candidate = torch.cat([generated, draft_seq], dim=1)
        verify_out = model(input_ids=candidate, use_cache=False)
        # logits at position L-1 predict the first drafted token, etc.
        verify_logits = verify_out.logits[:, generated.size(1) - 1:, :]

        accepted = []
        for k, tok in enumerate(draft_tokens):
            pred = verify_logits[:, k, :].argmax(dim=-1, keepdim=True)
            if (pred == tok).all():
                accepted.append(tok)
            else:
                accepted.append(pred)
                break

        generated = torch.cat([generated] + accepted, dim=1)
        if eos_token_id is not None and (generated[:, -1] == eos_token_id).all():
            break
    return generated
