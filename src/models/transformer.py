"""Pre-LN RoPE SwiGLU Transformer supporting Classification (Attentive Pooling) & Causal LM."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.embeddings import build_embedding
from src.tokenizers.base import PAD_ID


def _round_to_32(x: float) -> int:
    return max(32, int(round(x / 32.0)) * 32)


class RMSNorm(nn.Module):
    """Pre-LN RMSNorm (clean, stable, zero-bias)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * norm * self.weight


class RotaryEmbedding(nn.Module):
    """Rotary Positional Embeddings (RoPE) supporting arbitrary dynamic sequence lengths."""

    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, f"RoPE requires even head_dim, got {head_dim}"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._cached_len = 0
        self._cos_cache: Optional[torch.Tensor] = None
        self._sin_cache: Optional[torch.Tensor] = None

    def _build_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        t = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)  # (seq_len, head_dim)
        self._cos_cache = emb.cos().to(dtype)[None, None, :, :]
        self._sin_cache = emb.sin().to(dtype)[None, None, :, :]
        self._cached_len = seq_len

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cos_cache is None
            or seq_len > self._cached_len
            or self._cos_cache.device != device
            or self._cos_cache.dtype != dtype
        ):
            self._build_cache(max(seq_len, 64), device, dtype)
        assert self._cos_cache is not None and self._sin_cache is not None
        return self._cos_cache[:, :, :seq_len, :], self._sin_cache[:, :, :seq_len, :]


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos) + (rotated * sin)


class MultiHeadRoPEAttention(nn.Module):
    """Multi-head attention with RoPE and PyTorch scaled_dot_product_attention."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.rope = RotaryEmbedding(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.qkv(x).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = self.rope(seq_len, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Build additive float mask combining padding mask and optional causality
        attn_mask: Optional[torch.Tensor] = None
        if is_causal:
            causal = torch.triu(
                torch.full((seq_len, seq_len), float("-inf"), device=x.device, dtype=q.dtype),
                diagonal=1,
            )[None, None, :, :]
            if attention_mask is not None:
                key_pad = (~attention_mask).to(q.dtype) * (-1e9)
                attn_mask = causal + key_pad[:, None, None, :]
            else:
                attn_mask = causal
        elif attention_mask is not None:
            # Boolean mask (B, 1, 1, T): True = attend, False = mask out
            attn_mask = attention_mask[:, None, None, :]

        drop_p = self.dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=drop_p,
            is_causal=False,  # explicit mask handles causal + padding safely
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model)
        return self.out_proj(out)


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward network with hidden dim ~ (8/3)*d_model rounded to multiple of 32."""

    def __init__(self, d_model: int, dropout: float = 0.1) -> None:
        super().__init__()
        hidden_dim = _round_to_32((8.0 / 3.0) * d_model)
        self.w_gate_up = nn.Linear(d_model, 2 * hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(gate) * up))


class TransformerBlock(nn.Module):
    """Pre-LN Transformer block with RoPE Attention + SwiGLU MLP."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = MultiHeadRoPEAttention(d_model, n_heads, dropout=dropout)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLUMLP(d_model, dropout=dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        x = x + self.drop1(self.attn(self.norm1(x), attention_mask=attention_mask, is_causal=is_causal))
        x = x + self.drop2(self.mlp(self.norm2(x)))
        return x


class AttentivePooler(nn.Module):
    """Length-invariant attentive pooling strictly masking <PAD> positions with -1e9."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.query = nn.Linear(d_model, 1, bias=False)

    def forward(self, h: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # h: (B, T, D), attention_mask: (B, T) bool where True = valid token
        scores = self.query(h).squeeze(-1)  # (B, T)
        scores = scores.masked_fill(~attention_mask, -1e9)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, T, 1)
        # Extra zeroing for complete numerical safety on all-pad edge case
        weights = weights * attention_mask.unsqueeze(-1).to(weights.dtype)
        return torch.sum(h * weights, dim=1)


def compute_backbone_param_count(
    n_layers: int,
    d_model: int,
    n_heads: int,
    num_classes: int,
    dropout: float = 0.1,
) -> int:
    """Compute exact non-embedding parameter count of TIBTransformer (classification mode)."""
    dummy = TIBTransformer(
        vocab_size=261,
        num_classes=num_classes,
        n_layers=n_layers,
        d_model=d_model,
        n_heads=n_heads,
        dropout=dropout,
        embedding_type="standard",
        include_lm_head=False,
    )
    return dummy.param_counts()["non_embedding_params"]


class TIBTransformer(nn.Module):
    """Parameter-controlled Pre-LN RoPE SwiGLU Transformer for Classification & Causal LM."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 2,
        n_layers: int = 4,
        d_model: int = 192,
        n_heads: int = 6,
        dropout: float = 0.1,
        embedding_type: str = "standard",
        factorized_rank: int = 64,
        target_total_params: Optional[int] = None,
        include_lm_head: bool = False,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.num_classes = int(num_classes)
        self.n_layers = int(n_layers)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.embedding_type = embedding_type
        self.include_lm_head = bool(include_lm_head)

        # Build backbone first so we know exact non-embedding parameter count if constant_param is used
        self.emb_drop = nn.Dropout(dropout)
        self.layers = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.pooler = AttentivePooler(d_model)
        self.cls_head = nn.Linear(d_model, num_classes)

        self.lm_head: Optional[nn.Linear] = (
            nn.Linear(d_model, self.vocab_size, bias=False) if include_lm_head else None
        )

        # Compute target embedding budget for constant-parameter mode
        target_emb_params: Optional[int] = None
        if embedding_type == "constant_param":
            backbone_params = sum(p.numel() for p in self.parameters())
            if target_total_params is None:
                # Default: ~300k embedding budget on top of backbone
                target_emb_params = max(64_000, int(0.18 * backbone_params))
            else:
                target_emb_params = max(20_000, int(target_total_params) - backbone_params)

        self.embedding = build_embedding(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            embedding_type=embedding_type,
            factorized_rank=factorized_rank,
            target_embedding_params=target_emb_params,
            padding_idx=PAD_ID,
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for name, mod in self.named_modules():
            if name.startswith("embedding"):
                continue
            if isinstance(mod, nn.Linear):
                # Dimension-aware initialization scaling cleanly across smoke (d=64), small (d=192), medium (d=384)
                std = min(0.08, 1.0 / math.sqrt(max(1, mod.in_features)))
                nn.init.normal_(mod.weight, mean=0.0, std=std)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def param_counts(self) -> Dict[str, int]:
        """Transparently report embedding, non-embedding, and total parameter counts."""
        emb_params = sum(p.numel() for p in self.embedding.parameters())
        if self.lm_head is not None:
            emb_params += sum(p.numel() for p in self.lm_head.parameters())
        total_params = sum(p.numel() for p in self.parameters())
        non_emb_params = total_params - emb_params
        return {
            "embedding_params": int(emb_params),
            "non_embedding_params": int(non_emb_params),
            "total_params": int(total_params),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        task_mode: str = "cls",
        return_hidden_states: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, List[torch.Tensor]]]:
        if attention_mask is None:
            attention_mask = input_ids.ne(PAD_ID)
        else:
            attention_mask = attention_mask.bool()

        is_causal = task_mode == "lm"
        h = self.emb_drop(self.embedding(input_ids))
        # Explicitly zero out padded token embeddings
        h = h * attention_mask.unsqueeze(-1).to(h.dtype)

        hidden_states: List[torch.Tensor] = [h] if return_hidden_states else []

        for layer in self.layers:
            h = layer(h, attention_mask=attention_mask, is_causal=is_causal)
            h = h * attention_mask.unsqueeze(-1).to(h.dtype)
            if return_hidden_states:
                hidden_states.append(h)

        h = self.final_norm(h)
        if return_hidden_states:
            hidden_states[-1] = h

        if task_mode == "lm":
            if self.lm_head is None:
                raise RuntimeError("Model initialized with include_lm_head=False cannot run task_mode='lm'.")
            logits = self.lm_head(h)
        elif task_mode == "cls":
            pooled = self.pooler(h, attention_mask)
            logits = self.cls_head(pooled)
        else:
            raise ValueError(f"Unknown task_mode: {task_mode}")

        if return_hidden_states:
            return logits, hidden_states
        return logits
