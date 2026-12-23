# ==============================================================================
# FUSED / CHUNKED LINEAR CROSS-ENTROPY (VRAM + speed optimisation)
# ==============================================================================
# Avoids materialising the full [B*S, V] logits tensor (53.5M elems = 107MB
# fp16 + 214MB fp32 softmax + grads). Computes matmul + softmax + dLogits +
# dHidden + dWeight in fixed-size token chunks, accumulating dWeight in fp32.
import torch
import torch.nn.functional as F

ENABLED = True  # runtime verification can disable on mismatch


class ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_tokens=512):
        # hidden [N, H], weight [V, H], labels [N] (-100 ignored)
        ctx.chunk_tokens = int(chunk_tokens)
        ctx.save_for_backward(hidden, weight, labels)
        labels_flat = labels.reshape(-1)
        valid = labels_flat != -100
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return hidden.sum() * 0.0
        w = weight.to(hidden.dtype)
        total = 0.0
        for start in range(0, hidden.shape[0], ctx.chunk_tokens):
            end = min(start + ctx.chunk_tokens, hidden.shape[0])
            logits = F.linear(hidden[start:end], w).float()
            loss = F.cross_entropy(logits, labels_flat[start:end], reduction="sum", ignore_index=-100)
            total = total + loss
        return total / float(n_valid)

    @staticmethod
    def backward(ctx, grad_loss):
        hidden, weight, labels = ctx.saved_tensors
        labels_flat = labels.reshape(-1)
        valid = labels_flat != -100
        n_valid = int(valid.sum().item())
        if n_valid == 0:
            return torch.zeros_like(hidden), torch.zeros_like(weight), None, None
        scale = float(grad_loss.detach().item()) / float(n_valid)
        dh = torch.empty_like(hidden)
        dw = torch.zeros(weight.shape, dtype=torch.float32, device=weight.device)
        w = weight.to(hidden.dtype)
        for start in range(0, hidden.shape[0], ctx.chunk_tokens):
            end = min(start + ctx.chunk_tokens, hidden.shape[0])
            hc = hidden[start:end]
            lc = labels_flat[start:end]
            logits = F.linear(hc, w).float()
            probs = F.softmax(logits, dim=-1)
            dlogits = probs
            mask = lc != -100
            dlogits[~mask] = 0.0
            if mask.any():
                rows = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                dlogits[rows, lc[rows]] -= 1.0
            dlogits = dlogits * scale
            dh[start:end] = dlogits.to(hc.dtype) @ w
            dw += dlogits.t() @ hc.float()
        return dh, dw.to(weight.dtype), None, None


def chunked_linear_ce(hidden, weight, labels, chunk_tokens=2048):
    """Mean cross-entropy of `hidden @ weight.T` against `labels`, chunked."""
    return ChunkedLinearCE.apply(hidden, weight, labels, chunk_tokens)
