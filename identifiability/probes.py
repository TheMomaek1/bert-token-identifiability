"""Probes that read a token id back out of a hidden state.

The first three are the probes from the original notebook. Each learns its own
output row for every one of the 30,522 vocabulary entries, so a word that never
appears in the training text can never be predicted.

EmbeddingProbe learns only how to map a hidden state back into BERT's input
embedding space, then compares the result with BERT's own embedding matrix. That
matrix is public and covers the whole vocabulary.
"""

import torch
from torch import nn
from torch.nn import functional as F


class LinearProbe(nn.Module):
    uses_context = False

    def __init__(self, hidden_dim: int, vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, vocab_size)

    def forward(self, h):
        return self.linear(h)


class MLPProbe(nn.Module):
    uses_context = False

    def __init__(self, hidden_dim: int, vocab_size: int, width: int = 1000):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(hidden_dim, width), nn.ReLU(), nn.Linear(width, vocab_size))

    def forward(self, h):
        return self.mlp(h)


class TransformerProbe(nn.Module):
    uses_context = True

    def __init__(self, hidden_dim: int, vocab_size: int, num_heads: int = 4, num_layers: int = 2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(hidden_dim, num_heads, hidden_dim * 4, dropout=0.1,
                                           activation="gelu", batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.transformer = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.classifier = nn.Linear(hidden_dim, vocab_size)

    def forward(self, h, mask):
        """h: [batch, length, hidden]. Returns logits for the unpadded positions only."""
        h = self.transformer(self.layer_norm(h), src_key_padding_mask=~mask)
        return self.classifier(h[mask])


class EmbeddingProbe(nn.Module):
    """Map a hidden state to the input embedding space and score it against every token.

    out = h W + b + correction(h)
    logits = scale * cos(out, E)

    The correction is optional: a small MLP on the same position ("mlp"), or a
    two-layer transformer that also sees the rest of the passage ("context").
    free_rows adds a learned output row per token on top of the MLP features, so
    common tokens can be told apart more finely than the embeddings allow.
    """

    def __init__(self, embeddings: torch.Tensor, correction: str | None = None, width: int = 2048,
                 free_rows: bool = False):
        super().__init__()
        dim = embeddings.shape[1]
        self.uses_context = correction == "context"
        self.register_buffer("embeddings", F.normalize(embeddings.float(), dim=-1), persistent=False)
        self.linear = nn.Linear(dim, dim)
        self.log_scale = nn.Parameter(torch.tensor(3.0))
        self.norm = self.body = self.head = None
        if correction == "mlp":
            self.norm = nn.LayerNorm(dim)
            self.body = nn.Sequential(nn.Linear(dim, width), nn.GELU())
            self.head = nn.Linear(width, dim)
        elif correction == "context":
            layer = nn.TransformerEncoderLayer(dim, 4, dim * 4, dropout=0.1, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.norm = nn.LayerNorm(dim)
            self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            self.head = nn.Linear(dim, dim)
        self.free_rows = nn.Linear(width, len(embeddings), bias=False) if free_rows else None
        if free_rows:
            nn.init.zeros_(self.free_rows.weight)
        if self.head is not None:  # start as the purely linear probe
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

    @torch.no_grad()
    def fit_least_squares(self, h: torch.Tensor, ids: torch.Tensor, ridge: float = 1e-3) -> None:
        """Closed-form start: ridge regression from hidden states to unit input embeddings."""
        target = self.embeddings[ids]
        h_mean, t_mean = h.mean(0), target.mean(0)
        x = (h - h_mean).double()
        cov = x.T @ x
        cov.diagonal().add_(ridge * cov.diagonal().mean())
        weight = torch.linalg.solve(cov, x.T @ (target - t_mean).double()).float()
        self.linear.weight.copy_(weight.T)
        self.linear.bias.copy_(t_mean - h_mean @ weight)

    def forward(self, h, mask=None):
        """With context, h is [batch, length, hidden] and only unpadded positions are scored."""
        extra = 0
        if self.uses_context:
            hidden = self.body(self.norm(h), src_key_padding_mask=~mask)[mask]
            out = self.linear(h[mask]) + self.head(hidden)
        elif self.head is not None:
            hidden = self.body(self.norm(h))
            out = self.linear(h) + self.head(hidden)
            if self.free_rows is not None:
                extra = self.free_rows(hidden)
        else:
            out = self.linear(h)
        return self.log_scale.exp() * F.linear(F.normalize(out, dim=-1), self.embeddings) + extra


def build_probe(name: str, embeddings: torch.Tensor) -> nn.Module:
    vocab_size, hidden_dim = embeddings.shape
    if name == "linear":
        return LinearProbe(hidden_dim, vocab_size)
    if name == "mlp":
        return MLPProbe(hidden_dim, vocab_size)
    if name == "transformer":
        return TransformerProbe(hidden_dim, vocab_size)
    if name == "embedding":
        return EmbeddingProbe(embeddings)
    if name == "embedding_mlp":
        return EmbeddingProbe(embeddings, "mlp")
    if name == "embedding_context":
        return EmbeddingProbe(embeddings, "context")
    if name == "embedding_hybrid":
        return EmbeddingProbe(embeddings, "mlp", free_rows=True)
    raise ValueError(f"unknown probe: {name}")
