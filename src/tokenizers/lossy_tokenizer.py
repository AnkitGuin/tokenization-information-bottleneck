"""Controlled LossyNormalizedBPE tokenizer isolating irreversible Shannon collision loss (Delta_coll > 0)."""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Optional, Sequence, Set

from src.tokenizers.base import (
    BaseTokenizer,
    SPECIAL_OFFSET,
    TokenSpan,
    TokenizerOutput,
    UNK_ID,
)
from src.tokenizers.bpe_standard import StandardBPETokenizer


class LossyNormalizedBPE(BaseTokenizer):
    """Non-injective pre-normalizer + tail-<UNK> BPE producing measurable Delta_coll > 0."""

    name = "lossy_bpe"
    is_lossless = False

    def __init__(
        self,
        vocab_size: int = 1024,
        gamma: float = 0.50,
        unk_tail_frac: float = 0.05,
    ) -> None:
        super().__init__(vocab_size=vocab_size)
        self.gamma = float(gamma)
        self.unk_tail_frac = float(unk_tail_frac)
        self.inner_bpe = StandardBPETokenizer(vocab_size=vocab_size)
        self.unk_dropped_ids: Set[int] = set()

    def normalize(self, text: str) -> str:
        """Controlled non-injective pre-normalization nu_gamma(x)."""
        # Case fold + strip Unicode diacritics
        decomposed = unicodedata.normalize("NFKD", text.lower())
        stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        if self.gamma >= 0.50:
            # Collapse all vowels -> 'a' and merge voiced/unvoiced consonant pairs for strong Delta_coll
            table = str.maketrans(
                {
                    "e": "a",
                    "i": "a",
                    "o": "a",
                    "u": "a",
                    "p": "b",
                    "t": "d",
                    "k": "g",
                    "f": "v",
                    "s": "z",
                }
            )
            return stripped.translate(table)
        if self.gamma >= 0.25:
            table = str.maketrans({"e": "a", "u": "o", "i": "a"})
            return stripped.translate(table)
        return stripped

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "LossyNormalizedBPE":
        norm_texts = [self.normalize(t) for t in texts]
        self.inner_bpe.fit(norm_texts)
        self.id_to_bytes = dict(self.inner_bpe.id_to_bytes)
        self.unk_dropped_ids = set()

        # Identify bottom unk_tail_frac of used merged tokens to collapse into literal <UNK>
        if self.unk_tail_frac > 0.0:
            counts: Counter[int] = Counter()
            for nt in norm_texts[:6000]:
                counts.update(self.inner_bpe.encode(nt))
            merged_used = [tid for tid in counts if tid >= SPECIAL_OFFSET + 256]
            if merged_used:
                merged_used.sort(key=lambda t: (counts[t], t))
                n_unk = max(1, int(round(len(merged_used) * self.unk_tail_frac)))
                self.unk_dropped_ids = set(merged_used[:n_unk])

        return self

    def encode_with_spans(
        self,
        text: str,
        gold_boundaries: Optional[Sequence[int]] = None,
    ) -> TokenizerOutput:
        norm = self.normalize(text)
        out = self.inner_bpe.encode_with_spans(norm)
        if not self.unk_dropped_ids:
            return out

        input_ids = []
        spans = []
        for sp in out.spans:
            if sp.token_id in self.unk_dropped_ids:
                input_ids.append(UNK_ID)
                spans.append(
                    TokenSpan(
                        token_id=UNK_ID,
                        token_str="<UNK>",
                        start_char=sp.start_char,
                        end_char=sp.end_char,
                    )
                )
            else:
                input_ids.append(sp.token_id)
                spans.append(sp)
        return TokenizerOutput(input_ids=input_ids, spans=spans, normalized_text=norm)
