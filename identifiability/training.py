"""Train a probe on cached hidden states."""

import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .hidden_states import TokenStates


def passage_batch(data: TokenStates, index: np.ndarray, device: str):
    """Pad a set of passages. Returns states, mask and the unpadded token ids in order."""
    spans = [(data.offsets[i], data.offsets[i + 1]) for i in index]
    width = max(end - start for start, end in spans)
    h = torch.zeros(len(spans), width, data.states.shape[1])
    mask = torch.zeros(len(spans), width, dtype=torch.bool)
    for row, (start, end) in enumerate(spans):
        h[row, :end - start] = torch.from_numpy(np.asarray(data.states[start:end], dtype=np.float32))
        mask[row, :end - start] = True
    ids = np.concatenate([data.ids[start:end] for start, end in spans])
    return h.to(device), mask.to(device), torch.from_numpy(ids).to(device)


def plan_steps(data: TokenStates, uses_context: bool, batch_tokens: int, rng) -> list[np.ndarray]:
    """Shuffle once and cut into optimizer steps.

    A step is a set of passages for context probes, and otherwise a set of single
    tokens drawn from all passages.
    """
    if uses_context:
        size = max(1, round(batch_tokens * data.n_passages / len(data)))
        order = rng.permutation(data.n_passages)
    else:
        size = batch_tokens
        order = rng.permutation(len(data))
    return [np.sort(order[start:start + size]) for start in range(0, len(order), size)]


def load_batches(data: TokenStates, step: np.ndarray, uses_context: bool, device: str,
                 micro_tokens: int = 4096):
    """Yield (inputs, ids) pieces of one step, small enough for a 12 GB GPU to spare some memory."""
    size = max(1, micro_tokens * data.n_passages // len(data)) if uses_context else micro_tokens
    for start in range(0, len(step), size):
        index = step[start:start + size]
        if uses_context:
            h, mask, ids = passage_batch(data, index, device)
            yield (h, mask), ids
        else:
            h = torch.from_numpy(np.asarray(data.states[index], dtype=np.float32))
            yield (h.to(device),), torch.from_numpy(data.ids[index]).to(device)


def save_checkpoint(path: Path, state: dict) -> None:
    partial = path.with_suffix(".part")
    torch.save(state, partial)
    os.replace(partial, path)  # a crash while saving leaves the previous checkpoint intact


def train_probe(probe, data: TokenStates, epochs: int, lr: float, weight_decay: float = 0.01,
                batch_tokens: int = 4096, cosine: bool = False, device: str = "cpu",
                seed: int = 42, checkpoint: Path | None = None, log=print) -> list[dict]:
    """Train in place. With a checkpoint path, save after every epoch and continue from there."""
    rng = np.random.default_rng(seed)
    probe.to(device).train()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * len(plan_steps(data, probe.uses_context, batch_tokens, np.random.default_rng(0)))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 0.5 * (1 + math.cos(math.pi * step / total_steps)) if cosine else 1.0)
    lengths = np.diff(data.offsets)

    settings = {"epochs": epochs, "lr": lr, "weight_decay": weight_decay, "batch_tokens": batch_tokens,
                "cosine": cosine, "seed": seed, "tokens": len(data)}
    history, state = [], None
    if checkpoint and checkpoint.exists():
        # Written by this function, so it is safe to unpickle the generator state.
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["settings"] != settings:
            log("ignoring a checkpoint made with other settings")
            state = None
    if state:
        probe.load_state_dict(state["probe"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        history = state["history"]
        log(f"continuing after epoch {len(history)}")

    for epoch in range(len(history), epochs):
        started, loss_sum, correct, seen = time.time(), 0.0, 0, 0
        for step in plan_steps(data, probe.uses_context, batch_tokens, rng):
            step_tokens = int(lengths[step].sum()) if probe.uses_context else len(step)
            optimizer.zero_grad(set_to_none=True)
            for inputs, ids in load_batches(data, step, probe.uses_context, device):
                logits = probe(*inputs)
                loss = F.cross_entropy(logits, ids, reduction="sum")
                (loss / step_tokens).backward()  # gradients add up to those of the whole step
                loss_sum += loss.item()
                correct += (logits.argmax(-1) == ids).sum().item()
            seen += step_tokens
            torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        history.append({"epoch": epoch + 1, "loss": loss_sum / seen, "accuracy": correct / seen,
                        "seconds": round(time.time() - started, 1)})
        log(history[-1])
        if checkpoint:
            save_checkpoint(checkpoint, {
                "settings": settings,
                "probe": probe.state_dict(), "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(), "history": history,
                "numpy_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None,
            })
    return history
