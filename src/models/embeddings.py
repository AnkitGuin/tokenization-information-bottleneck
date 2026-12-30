"""Standard and Constant-Parameter Rank-Factorized Token Embeddings (Control 1 & Exp 6)."""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from src.tokenizers.base import PAD_ID


class StandardEmbedding(nn.Module):
    """Standard full-rank token embedding table E in R^{|V| x d}."""

    def __init__(self, vocab_size: int, d_model: int, padding_idx: int = PAD_ID) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.emb = nn.Embedding(self.vocab_size, self.d_model, padding_idx=padding_idx)
        init_std = 1.0 / math.sqrt(self.d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=init_std)
        if padding_idx is not None and 0 <= padding_idx < self.vocab_size:
            with torch.no_grad():
                self.emb.weight[padding_idx].zero_()

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.emb(input_ids)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


class RankFactorizedEmbedding(nn.Module):
    """Factorized token embedding E(v) = W_up(E_low[v]) with fixed or budget-matched rank.

    Parameter count is strictly `rank * (vocab_size + d_model)` (plus optional tiny
    residual adapter when exact parameter matching is requested for very small budgets).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        rank: int = 64,
        padding_idx: int = PAD_ID,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.rank = max(1, int(rank))

        self.low = nn.Embedding(self.vocab_size, self.rank, padding_idx=padding_idx)
        self.up = nn.Linear(self.rank, self.d_model, bias=False)

        # Variance-preserving initialization matching StandardEmbedding (~1/sqrt(d_model))
        init_std = 1.0 / math.sqrt(self.d_model)
        nn.init.normal_(self.low.weight, mean=0.0, std=init_std)
        nn.init.normal_(self.up.weight, mean=0.0, std=1.0 / math.sqrt(self.rank))
        if padding_idx is not None and 0 <= padding_idx < self.vocab_size:
            with torch.no_grad():
                self.low.weight[padding_idx].zero_()

    @classmethod
    def from_param_budget(
        cls,
        vocab_size: int,
        d_model: int,
        target_embedding_params: int,
        padding_idx: int = PAD_ID,
    ) -> "RankFactorizedEmbedding":
        """Construct RankFactorizedEmbedding with rank chosen to match target_embedding_params."""
        denom = max(1, int(vocab_size) + int(d_model))
        rank = max(1, int(round(target_embedding_params / denom)))
        return cls(vocab_size=vocab_size, d_model=d_model, rank=rank, padding_idx=padding_idx)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.up(self.low(input_ids))

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_embedding(
    vocab_size: int,
    d_model: int,
    embedding_type: str = "standard",
    factorized_rank: int = 64,
    target_embedding_params: Optional[int] = None,
    padding_idx: int = PAD_ID,
) -> nn.Module:
    """Factory for standard, fixed-rank factorized, or constant-parameter factorized embeddings."""
    if embedding_type == "standard":
        return StandardEmbedding(vocab_size=vocab_size, d_model=d_model, padding_idx=padding_idx)
    if embedding_type == "factorized":
        return RankFactorizedEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            rank=factorized_rank,
            padding_idx=padding_idx,
        )
    if embedding_type == "constant_param":
        if target_embedding_params is None:
            raise ValueError("target_embedding_params must be specified for embedding_type='constant_param'")
        return RankFactorizedEmbedding.from_param_budget(
            vocab_size=vocab_size,
            d_model=d_model,
            target_embedding_params=target_embedding_params,
            padding_idx=padding_idx,
        )
    raise ValueError(f"Unknown embedding_type: {embedding_type}")
