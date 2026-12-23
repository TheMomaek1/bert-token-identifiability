"""Measure how much text a probe gets back."""

import math

import numpy as np
import torch

from .hidden_states import TokenStates
from .training import passage_batch


@torch.no_grad()
def predict(probe, data: TokenStates, batch_tokens: int = 8192, device: str = "cpu") -> np.ndarray:
    """Predicted token id for every position."""
    torch.set_float32_matmul_precision("highest")
    probe.to(device).eval()
    out = np.empty(len(data), dtype=np.int64)
    if probe.uses_context:
        per_batch = max(1, round(batch_tokens / (len(data) / data.n_passages)))
        for start in range(0, data.n_passages, per_batch):
            index = np.arange(start, min(start + per_batch, data.n_passages))
            h, mask, _ = passage_batch(data, index, device)
            out[data.offsets[index[0]]:data.offsets[index[-1] + 1]] = probe(h, mask).argmax(-1).cpu().numpy()
    else:
        for start in range(0, len(data), batch_tokens):
            h = torch.from_numpy(np.asarray(data.states[start:start + batch_tokens], dtype=np.float32))
            out[start:start + batch_tokens] = probe(h.to(device)).argmax(-1).cpu().numpy()
    return out


def wilson(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. Treats tokens as independent, so it is a little narrow."""
    if total == 0:
        return float("nan"), float("nan")
    p = correct / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    return (centre - spread) / (1 + z * z / total), (centre + spread) / (1 + z * z / total)


def score(predicted: np.ndarray, data: TokenStates, train_ids: np.ndarray,
          special_ids: tuple[int, ...] = (101, 102)) -> dict:
    """Accuracy over all tokens, over content tokens, and over tokens absent from training.

    The notebook counted [CLS] and [SEP]. They sit at fixed places in every passage,
    so the main number here, "accuracy", leaves them out.
    """
    hit = predicted == data.ids
    content = ~np.isin(data.ids, special_ids)
    unseen = content & ~np.isin(data.ids, np.unique(train_ids))
    passage_ok = np.logical_and.reduceat(hit, data.offsets[:-1])
    low, high = wilson(int(hit[content].sum()), int(content.sum()))
    return {
        "accuracy": float(hit[content].mean()),
        "accuracy_low": low,
        "accuracy_high": high,
        "errors": int((~hit[content]).sum()),
        "tokens": int(content.sum()),
        "accuracy_with_special": float(hit.mean()),
        "unseen_accuracy": float(hit[unseen].mean()) if unseen.any() else None,
        "unseen_tokens": int(unseen.sum()),
        "exact_passages": float(passage_ok.mean()),
        "passages": int(data.n_passages),
    }
