"""Raw UTF-8 Byte tokenizer (|V| = 5 specials + 256 bytes = 261)."""

from __future__ import annotations

from typing import Optional, Sequence

from src.tokenizers.base import (
    BaseTokenizer,
    SPECIAL_OFFSET,
    TokenSpan,
    TokenizerOutput,
    bytes_to_display_str,
    text_to_byte_char_spans,
)


class ByteTokenizer(BaseTokenizer):
    """Lossless raw UTF-8 byte-level tokenizer with fixed vocabulary size 261."""

    name = "byte"
    is_lossless = True

    def __init__(self, vocab_size: int = 261) -> None:
        super().__init__(vocab_size=261)

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "ByteTokenizer":
        return self

    def encode_with_spans(
        self,
        text: str,
        gold_boundaries: Optional[Sequence[int]] = None,
    ) -> TokenizerOutput:
        norm = self.normalize(text)
        raw_bytes, byte_spans = text_to_byte_char_spans(norm)
        input_ids = []
        spans = []
        for b, (s_char, e_char) in zip(raw_bytes, byte_spans):
            tid = SPECIAL_OFFSET + b
            input_ids.append(tid)
            spans.append(
                TokenSpan(
                    token_id=tid,
                    token_str=bytes_to_display_str(bytes([b])),
                    start_char=s_char,
                    end_char=e_char,
                )
            )
        return TokenizerOutput(input_ids=input_ids, spans=spans, normalized_text=norm)
