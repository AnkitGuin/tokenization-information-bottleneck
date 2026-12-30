"""Oracle Morpheme-Aligned Tokenizer (OMR == 0.0, CSE == 0.0, 100% lossless)."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from src.tokenizers.base import (
    BaseTokenizer,
    SPECIAL_OFFSET,
    TokenSpan,
    TokenizerOutput,
    bytes_to_display_str,
    text_to_byte_char_spans,
)


class OracleMorphemeTokenizer(BaseTokenizer):
    """Morpheme-aligned oracle tokenizer with byte fallback for out-of-budget morphemes.

    Uses gold morpheme boundaries (when supplied at fit/encode time) or a learned
    gold morpheme lexicon (longest-match within words separated by spaces).
    Always keeps spaces separate from morphemes so identical stems receive identical IDs
    at sentence-start and sentence-middle (CSE == 0.0) and never merges across gold
    boundaries (OMR == 0.0).
    """

    name = "oracle"
    is_lossless = True

    def __init__(self, vocab_size: int = 4096) -> None:
        super().__init__(vocab_size=vocab_size)
        self.bytes_to_id: Dict[bytes, int] = {
            bytes([b]): SPECIAL_OFFSET + b for b in range(256)
        }
        self._max_morpheme_len: int = 1
        self._morpheme_strs: set[str] = set()

    def _split_by_boundaries(self, text: str, boundaries: Sequence[int]) -> List[Tuple[int, int]]:
        """Partition text into contiguous spans respecting spaces and gold boundaries."""
        if not text:
            return []
        cuts = {0, len(text)}
        for b in boundaries:
            if 0 < b < len(text):
                cuts.add(b)
        # Also separate whitespace characters cleanly so stems are never glued to spaces
        for i, ch in enumerate(text):
            if ch.isspace():
                cuts.add(i)
                cuts.add(i + 1)
        sorted_cuts = sorted(cuts)
        return [(sorted_cuts[i], sorted_cuts[i + 1]) for i in range(len(sorted_cuts) - 1)]

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "OracleMorphemeTokenizer":
        self._init_base_byte_vocab()
        self.bytes_to_id = {bytes([b]): SPECIAL_OFFSET + b for b in range(256)}
        self._morpheme_strs = set()

        counts: Counter[bytes] = Counter()
        if morphemes_list is not None:
            for morphs in morphemes_list:
                for m in morphs:
                    if m:
                        mb = m.encode("utf-8")
                        if len(mb) > 1:
                            counts[mb] += 1
        if gold_boundaries_list is not None:
            for text, bnds in zip(texts, gold_boundaries_list):
                norm = self.normalize(text)
                for s, e in self._split_by_boundaries(norm, bnds):
                    piece = norm[s:e]
                    pb = piece.encode("utf-8")
                    if len(pb) > 1:
                        counts[pb] += 1
        if not counts:
            # Fallback if no gold annotations passed: whitespace words
            for text in texts:
                for w in self.normalize(text).split():
                    wb = w.encode("utf-8")
                    if len(wb) > 1:
                        counts[wb] += 1

        budget = max(0, self.target_vocab_size - (SPECIAL_OFFSET + 256))
        next_id = SPECIAL_OFFSET + 256
        for mb, _ in counts.most_common(budget):
            if mb not in self.bytes_to_id:
                self.bytes_to_id[mb] = next_id
                self.id_to_bytes[next_id] = mb
                next_id += 1
                try:
                    s_dec = mb.decode("utf-8")
                    self._morpheme_strs.add(s_dec)
                    if len(s_dec) > self._max_morpheme_len:
                        self._max_morpheme_len = len(s_dec)
                except UnicodeDecodeError:
                    pass
        return self

    def _emit_piece(
        self,
        piece: str,
        char_offset: int,
        input_ids: List[int],
        spans: List[TokenSpan],
    ) -> None:
        pb = piece.encode("utf-8")
        tid = self.bytes_to_id.get(pb)
        if tid is not None:
            input_ids.append(tid)
            spans.append(
                TokenSpan(
                    token_id=tid,
                    token_str=piece,
                    start_char=char_offset,
                    end_char=char_offset + len(piece),
                )
            )
            return

        # Lossless byte fallback with exact contiguous char spans
        raw_bytes, local_spans = text_to_byte_char_spans(piece)
        for b, (ls, le) in zip(raw_bytes, local_spans):
            btid = SPECIAL_OFFSET + b
            input_ids.append(btid)
            spans.append(
                TokenSpan(
                    token_id=btid,
                    token_str=bytes_to_display_str(bytes([b])),
                    start_char=char_offset + ls,
                    end_char=char_offset + le,
                )
            )

    def _segment_word_from_lexicon(self, word: str) -> List[Tuple[int, int]]:
        """Exact DP segmentation of a word into learned gold morphemes (maximizing morpheme cover)."""
        n = len(word)
        if n == 0:
            return []
        # dp[i] = (min_tokens, prev_idx) preferring known morphemes over raw chars
        # Cost: 1 for a known morpheme, 100 for single unknown char fallback
        inf = 10**9
        dp = [inf] * (n + 1)
        back = [-1] * (n + 1)
        dp[0] = 0
        max_len = min(self._max_morpheme_len, n)
        for i in range(n):
            if dp[i] >= inf:
                continue
            # Single-character fallback transition
            if dp[i] + 100 < dp[i + 1]:
                dp[i + 1] = dp[i] + 100
                back[i + 1] = i
            # Known morpheme transitions
            upper = min(n, i + max_len)
            for j in range(i + 1, upper + 1):
                sub = word[i:j]
                if sub in self._morpheme_strs:
                    if dp[i] + 1 < dp[j]:
                        dp[j] = dp[i] + 1
                        back[j] = i

        segs: List[Tuple[int, int]] = []
        cur = n
        while cur > 0:
            prev = back[cur]
            segs.append((prev, cur))
            cur = prev
        segs.reverse()
        return segs

    def encode_with_spans(
        self,
        text: str,
        gold_boundaries: Optional[Sequence[int]] = None,
    ) -> TokenizerOutput:
        norm = self.normalize(text)
        input_ids: List[int] = []
        spans: List[TokenSpan] = []

        if not norm:
            return TokenizerOutput(input_ids=input_ids, spans=spans, normalized_text=norm)

        if gold_boundaries is not None:
            for s, e in self._split_by_boundaries(norm, gold_boundaries):
                self._emit_piece(norm[s:e], s, input_ids, spans)
            return TokenizerOutput(input_ids=input_ids, spans=spans, normalized_text=norm)

        # No explicit gold_boundaries passed at inference time: segment each non-space run via learned morpheme DP
        i = 0
        n = len(norm)
        while i < n:
            if norm[i].isspace():
                self._emit_piece(norm[i], i, input_ids, spans)
                i += 1
            else:
                j = i
                while j < n and not norm[j].isspace():
                    j += 1
                word = norm[i:j]
                for ls, le in self._segment_word_from_lexicon(word):
                    self._emit_piece(word[ls:le], i + ls, input_ids, spans)
                i = j

        return TokenizerOutput(input_ids=input_ids, spans=spans, normalized_text=norm)
