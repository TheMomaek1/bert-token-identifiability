"""Run the frozen encoder once and cache the hidden states of chosen layers.

States are stored without padding as one float16 array per layer, with an offsets
array that marks where each passage starts. Layer k is the output of the k-th
transformer block, so layer 12 is BERT's final hidden state.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


@dataclass
class TokenStates:
    """Hidden states of one layer for one split."""

    states: np.ndarray  # [tokens, hidden], float16
    ids: np.ndarray  # [tokens]
    offsets: np.ndarray  # [passages + 1]

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def n_passages(self) -> int:
        return len(self.offsets) - 1

    def head(self, max_tokens: int) -> "TokenStates":
        """Keep whole passages until about max_tokens tokens."""
        n = int(np.searchsorted(self.offsets, max_tokens, side="right")) - 1
        n = max(1, min(n, self.n_passages))
        end = self.offsets[n]
        return TokenStates(self.states[:end], self.ids[:end], self.offsets[:n + 1])


@torch.no_grad()
def cache_split(encoder, passages: list[np.ndarray], layers: list[int], out: Path,
                batch_tokens: int = 8192, device: str = "cpu") -> None:
    out.mkdir(parents=True, exist_ok=True)
    ids = np.concatenate(passages)
    offsets = np.concatenate([[0], np.cumsum([len(p) for p in passages])])
    arrays = {
        k: np.lib.format.open_memmap(out / f"layer{k}.npy", mode="w+", dtype=np.float16,
                                     shape=(len(ids), encoder.config.hidden_size))
        for k in layers
    }
    encoder.eval().to(device)

    # Passages of similar length share a batch, which keeps padding low.
    order = np.argsort([len(p) for p in passages])[::-1]
    batches, start = [], 0
    while start < len(order):
        size = max(1, batch_tokens // len(passages[order[start]]))
        batches.append(order[start:start + size])
        start += size

    for batch in tqdm(batches, desc=out.name, mininterval=30):
        width = len(passages[batch[0]])
        input_ids = torch.zeros(len(batch), width, dtype=torch.long)
        mask = torch.zeros(len(batch), width, dtype=torch.long)
        for row, i in enumerate(batch):
            input_ids[row, :len(passages[i])] = torch.from_numpy(passages[i])
            mask[row, :len(passages[i])] = 1
        output = encoder(input_ids=input_ids.to(device), attention_mask=mask.to(device),
                         output_hidden_states=True)
        for k in layers:
            states = output.hidden_states[k].to(torch.float16).cpu().numpy()
            for row, i in enumerate(batch):
                arrays[k][offsets[i]:offsets[i + 1]] = states[row, :len(passages[i])]

    for array in arrays.values():
        array.flush()
    np.save(out / "ids.npy", ids)
    np.save(out / "offsets.npy", offsets)


def load_split(cache: Path, split: str, layer: int) -> TokenStates:
    folder = cache / split
    return TokenStates(
        np.load(folder / f"layer{layer}.npy", mmap_mode="r"),
        np.load(folder / "ids.npy"),
        np.load(folder / "offsets.npy"),
    )
