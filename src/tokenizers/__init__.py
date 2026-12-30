"""Unified tokenizer registry and factory for all 9 span-aligned tokenizers."""

from __future__ import annotations

from typing import Dict, Type

from src.tokenizers.adversarial_tokenizers import (
    CognettaDuplicateBPE,
    CognettaRandomDropBPE,
    CrossBoundaryOpaqueBPE,
)
from src.tokenizers.base import (
    BOS_ID,
    BaseTokenizer,
    EOS_ID,
    MASK_ID,
    PAD_ID,
    SPECIAL_OFFSET,
    SPECIAL_TOKENS,
    TokenSpan,
    TokenizerOutput,
    UNK_ID,
    verify_contiguous_spans,
)
from src.tokenizers.bpe_standard import StandardBPETokenizer
from src.tokenizers.byte_tokenizer import ByteTokenizer
from src.tokenizers.ib_bpe_tokenizer import CharacterBranchingEntropyModel, IBRegularizedBPETokenizer
from src.tokenizers.lossy_tokenizer import LossyNormalizedBPE
from src.tokenizers.oracle_tokenizer import OracleMorphemeTokenizer
from src.tokenizers.unigram_lm_tokenizer import UnigramLMTokenizer
from src.tokenizers.wordpiece_tokenizer import WordPieceTokenizer


TOKENIZER_REGISTRY: Dict[str, Type[BaseTokenizer]] = {
    "byte": ByteTokenizer,
    "oracle": OracleMorphemeTokenizer,
    "bpe": StandardBPETokenizer,
    "wordpiece": WordPieceTokenizer,
    "unigram": UnigramLMTokenizer,
    "opaque_bpe": CrossBoundaryOpaqueBPE,
    "cognetta_dup": CognettaDuplicateBPE,
    "cognetta_drop": CognettaRandomDropBPE,
    "lossy_bpe": LossyNormalizedBPE,
    "ib_bpe": IBRegularizedBPETokenizer,
}

ALL_TOKENIZER_NAMES = tuple(TOKENIZER_REGISTRY.keys())
LOSSLESS_TOKENIZER_NAMES = tuple(
    name for name, cls in TOKENIZER_REGISTRY.items() if cls.is_lossless
)


def build_tokenizer(name: str, vocab_size: int = 1024, **kwargs) -> BaseTokenizer:
    """Instantiate any tokenizer by canonical registry name."""
    if name not in TOKENIZER_REGISTRY:
        raise ValueError(f"Unknown tokenizer '{name}'. Available: {ALL_TOKENIZER_NAMES}")
    cls = TOKENIZER_REGISTRY[name]
    if name == "byte":
        return ByteTokenizer(vocab_size=261)
    return cls(vocab_size=vocab_size, **kwargs)


__all__ = [
    "PAD_ID",
    "BOS_ID",
    "EOS_ID",
    "UNK_ID",
    "MASK_ID",
    "SPECIAL_OFFSET",
    "SPECIAL_TOKENS",
    "TokenSpan",
    "TokenizerOutput",
    "BaseTokenizer",
    "verify_contiguous_spans",
    "ByteTokenizer",
    "OracleMorphemeTokenizer",
    "StandardBPETokenizer",
    "WordPieceTokenizer",
    "UnigramLMTokenizer",
    "CrossBoundaryOpaqueBPE",
    "CognettaDuplicateBPE",
    "CognettaRandomDropBPE",
    "LossyNormalizedBPE",
    "IBRegularizedBPETokenizer",
    "CharacterBranchingEntropyModel",
    "TOKENIZER_REGISTRY",
    "ALL_TOKENIZER_NAMES",
    "LOSSLESS_TOKENIZER_NAMES",
    "build_tokenizer",
]
