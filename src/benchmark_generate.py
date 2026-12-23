# ==============================================================================
# GENERATION BENCHMARK — full recompute vs persistent CSA2 decode cache
# ==============================================================================
# Measurement only (no training change). Compares speculative_generate with
# use_cache=False (two full forwards per round) against use_cache=True
# (persistent CSAKVState, incremental decode) and reports Medusa acceptance rate.
import torch

from spec_decode import speculative_generate


@torch.no_grad()
def benchmark_generate(model, tokenizer, prompt_text, max_new_tokens=8):
    model.eval()
    enc = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt")
    ids = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
    device = next(model.parameters()).device
    ids = ids.to(device)
    prompt_len = ids.shape[1]
    eos = getattr(tokenizer, "eos_token_id", None)

    out_no, s_no = speculative_generate(
        model, ids, max_new_tokens=max_new_tokens,
        eos_token_id=eos, use_cache=False, return_stats=True,
    )
    out_yes, s_yes = speculative_generate(
        model, ids.clone(), max_new_tokens=max_new_tokens,
        eos_token_id=eos, use_cache=True, return_stats=True,
    )
    print(
        f"[gen benchmark] max_new_tokens={max_new_tokens} | "
        f"no_cache={s_no['gen_tok_s']:.1f} tok/s ({s_no['elapsed_s']*1e3:.0f}ms) | "
        f"persistent_CSA2={s_yes['gen_tok_s']:.1f} tok/s ({s_yes['elapsed_s']*1e3:.0f}ms) | "
        f"speedup={s_yes['gen_tok_s']/max(s_no['gen_tok_s'],1e-6):.2f}x | "
        f"Medusa acceptance={s_yes['acceptance_rate']*100:.1f}% "
        f"({s_yes.get('accepted', 0)}/{s_yes.get('drafted', 0)} drafts) | "
        f"new_tokens={out_yes.shape[1]-prompt_len}",
        flush=True,
    )
    return {"no_cache": s_no, "persistent": s_yes}
