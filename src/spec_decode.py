# ==============================================================================
# SPECULATIVE DECODING — Medusa heads + verification with persistent CSA2 cache
# ==============================================================================
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

from config_csa2 import (
    NUM_MEDUSA_HEADS, MEDUSA_HIDDEN, VOCAB_SIZE, HIDDEN_SIZE
)


class MedusaHeads(nn.Module):
    """Standalone head module; the model owns `model.medusa_heads` for checkpoints."""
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


def _draft(heads, hidden, temperature):
    draft = []
    for logits in heads(hidden):
        if temperature > 0:
            probs = F.softmax(logits / max(temperature, 1e-6), dim=-1)
            tok = torch.multinomial(probs, num_samples=1)
        else:
            tok = logits.argmax(dim=-1, keepdim=True)
        draft.append(tok)
    return draft


@torch.no_grad()
def speculative_generate(
    model, input_ids, medusa_heads=None, max_new_tokens=64, eos_token_id=None,
    temperature=0.0, use_cache=True, return_stats=False,
):
    """Medusa draft with single-pass verification and persistent CSA2 decode cache.

    Medusa heads are trained on POST-NORM hidden states (`self.norm(hidden_states)`
    in CSAMoEForCausalLM.forward); therefore the drafting feature is
    `out.hidden_states[-1][:, -1, :]` (the final normed state).

    With `use_cache=True`, the prompt is prefilled once into a `CSAKVState`, each
    round verifies all drafted tokens with one incremental forward on a cloned
    state, and only accepted tokens are committed to the cache.
    """
    heads = medusa_heads if medusa_heads is not None else getattr(model, "medusa_heads", None)
    if heads is None:
        out = model.generate(
            input_ids=input_ids, max_new_tokens=max_new_tokens,
            do_sample=temperature > 0, temperature=max(temperature, 1e-6),
            use_cache=False, eos_token_id=eos_token_id,
        )
        return (out, {"acceptance_rate": 0.0, "gen_tok_s": 0.0}) if return_stats else out

    if not use_cache or not hasattr(model, "decode_step"):
        # Full-recompute fallback (no persistent cache).
        t0 = time.perf_counter()
        generated = input_ids.clone()
        for _ in range(max_new_tokens):
            out = model(input_ids=generated, use_cache=False, output_hidden_states=True)
            last_hidden = out.hidden_states[-1][:, -1, :] if out.hidden_states else out.logits[:, -1, :]
            draft_tokens = _draft(heads, last_hidden, temperature)
            draft_seq = torch.cat(draft_tokens, dim=1)
            verify_out = model(input_ids=torch.cat([generated, draft_seq], dim=1), use_cache=False)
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
        elapsed = max(time.perf_counter() - t0, 1e-6)
        nt = generated.shape[1] - input_ids.shape[1]
        return (generated, {"acceptance_rate": 0.0, "gen_tok_s": nt / elapsed,
                            "elapsed_s": elapsed}) if return_stats else generated

    t0 = time.perf_counter()
    logits, state, hidden = model.decode_step(input_ids)  # prompt prefill
    generated = input_ids.clone()
    drafted = accepted_drafts = rounds = 0

    for _ in range(max_new_tokens):
        draft_tokens = _draft(heads, hidden, temperature)  # post-norm hidden
        K = len(draft_tokens)
        drafted += K
        draft_seq = torch.cat(draft_tokens, dim=1)

        # Verify all K drafts with ONE incremental forward on a cloned state.
        vstate = state.clone()
        vout = model(input_ids=draft_seq, use_cache=True, past_csakv=vstate,
                     output_hidden_states=True)
        # vout.logits[:, i, :] predicts the token after draft_i; `logits` (last
        # committed position) predicts draft_1.
        vlogits = torch.cat([logits.unsqueeze(1), vout.logits[:, :-1, :]], dim=1)
        preds = [vlogits[:, i, :].argmax(dim=-1, keepdim=True) for i in range(K)]

        accepted = []
        for k in range(K):
            if (preds[k] == draft_tokens[k]).all():
                accepted.append(draft_tokens[k])
                accepted_drafts += 1
            else:
                accepted.append(preds[k])  # corrected target token
                break

        acc_tokens = torch.cat(accepted, dim=1)
        # Commit ONLY accepted tokens to a fresh clone of the pre-round state.
        state = state.clone()
        cout = model(input_ids=acc_tokens, use_cache=True, past_csakv=state,
                     output_hidden_states=True)
        logits = cout.logits[:, -1, :]
        hidden = cout.hidden_states[-1][:, -1, :]  # post-norm state for next drafting
        generated = torch.cat([generated, acc_tokens], dim=1)
        rounds += 1
        if eos_token_id is not None and (generated[:, -1] == eos_token_id).all():
            break

    elapsed = max(time.perf_counter() - t0, 1e-6)
    new_tokens = generated.shape[1] - input_ids.shape[1]
    stats = {
        "acceptance_rate": accepted_drafts / max(1, drafted),
        "drafted": drafted,
        "accepted": accepted_drafts,
        "rounds": rounds,
        "generated_tokens": new_tokens,
        "gen_tok_s": new_tokens / elapsed,
        "elapsed_s": elapsed,
    }
    return (generated, stats) if return_stats else generated
