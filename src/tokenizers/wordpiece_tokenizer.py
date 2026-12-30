"""Likelihood-ratio WordPiece tokenizer with lossless byte-level fallback."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

from src.tokenizers.base import (
    BaseTokenizer,
    SPECIAL_OFFSET,
    TokenSpan,
    TokenizerOutput,
    bytes_to_display_str,
    text_to_byte_char_spans,
)
from src.tokenizers.bpe_standard import pretokenize_with_offsets


class WordPieceTokenizer(BaseTokenizer):
    """Lossless byte-fallback WordPiece trained via likelihood-ratio merge scoring.

    Score_WP(u, v) = count(u, v) / (count(u) * count(v)) among pairs with count(u, v) >= 2.
    Encodes via longest-prefix greedy matching over UTF-8 bytes with exact char spans.
    """

    name = "wordpiece"
    is_lossless = True

    def __init__(self, vocab_size: int = 1024, min_pair_freq: int = 2) -> None:
        super().__init__(vocab_size=vocab_size)
        self.min_pair_freq = int(min_pair_freq)
        self.bytes_to_id: Dict[bytes, int] = {
            bytes([b]): SPECIAL_OFFSET + b for b in range(256)
        }
        self._max_token_bytes: int = 1
        self._encode_cache: Dict[str, Tuple[Tuple[int, int, int], ...]] = {}

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "WordPieceTokenizer":
        self._init_base_byte_vocab()
        self.bytes_to_id = {bytes([b]): SPECIAL_OFFSET + b for b in range(256)}
        self._max_token_bytes = 1
        self._encode_cache = {}

        word_counts: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            norm = self.normalize(text)
            for piece, _ in pretokenize_with_offsets(norm, allow_cross_word_merges=False):
                seq = tuple(SPECIAL_OFFSET + b for b in piece.encode("utf-8"))
                if len(seq) >= 2:
                    word_counts[seq] += 1

        num_merges = max(0, self.target_vocab_size - (SPECIAL_OFFSET + 256))
        if num_merges == 0 or not word_counts:
            return self

        words: List[List[int]] = [list(seq) for seq in word_counts.keys()]
        counts: List[int] = list(word_counts.values())

        token_freq: Dict[int, int] = defaultdict(int)
        pair_freq: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

        for wid, seq in enumerate(words):
            c = counts[wid]
            for tok in seq:
                token_freq[tok] += c
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_freq[p] += c
                pair_to_words[p].add(wid)

        active_pairs: Set[Tuple[int, int]] = {
            p for p, f in pair_freq.items() if f >= self.min_pair_freq
        }

        next_id = SPECIAL_OFFSET + 256
        for _ in range(num_merges):
            if not active_pairs:
                break

            best_pair: Optional[Tuple[int, int]] = None
            best_score = -1.0
            stale: List[Tuple[int, int]] = []
            for p in active_pairs:
                pf = pair_freq.get(p, 0)
                if pf < self.min_pair_freq:
                    stale.append(p)
                    continue
                cu = token_freq.get(p[0], 1)
                cv = token_freq.get(p[1], 1)
                denom = max(1, cu * cv)
                score = pf / denom
                if score > best_score or (score == best_score and (best_pair is None or p < best_pair)):
                    best_score = score
                    best_pair = p

            for p in stale:
                active_pairs.discard(p)

            if best_pair is None:
                break

            left_id, right_id = best_pair
            new_bytes = self.id_to_bytes[left_id] + self.id_to_bytes[right_id]
            new_id = next_id
            next_id += 1
            self.id_to_bytes[new_id] = new_bytes
            self.bytes_to_id[new_bytes] = new_id
            if len(new_bytes) > self._max_token_bytes:
                self._max_token_bytes = len(new_bytes)

            affected_wids = list(pair_to_words.pop(best_pair, set()))
            active_pairs.discard(best_pair)
            pair_freq[best_pair] = 0

            for wid in affected_wids:
                seq = words[wid]
                if len(seq) < 2:
                    continue
                c = counts[wid]
                for tok in seq:
                    token_freq[tok] -= c
                for i in range(len(seq) - 1):
                    p = (seq[i], seq[i + 1])
                    pair_freq[p] -= c

                new_seq: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == left_id and seq[i + 1] == right_id:
                        new_seq.append(new_id)
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        i += 1
                words[wid] = new_seq

                for tok in new_seq:
                    token_freq[tok] += c
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_freq[p] += c
                    pair_to_words[p].add(wid)
                    if pair_freq[p] >= self.min_pair_freq:
                        active_pairs.add(p)

        return self

    def _encode_piece_cached(self, piece: str) -> Tuple[Tuple[int, int, int], ...]:
        cached = self._encode_cache.get(piece)
        if cached is not None:
            return cached

        raw_bytes, byte_spans = text_to_byte_char_spans(piece)
        n = len(raw_bytes)
        out: List[Tuple[int, int, int]] = []
        i = 0
        max_len = self._max_token_bytes
        b2i = self.bytes_to_id
        while i < n:
            upper = min(n, i + max_len)
            matched_j = i + 1
            matched_id = SPECIAL_OFFSET + raw_bytes[i]
            for j in range(upper, i + 1, -1):
                sub = raw_bytes[i:j]
                tid = b2i.get(sub)
                if tid is not None:
                    matched_j = j
                    matched_id = tid
                    break
            out.append((matched_id, byte_spans[i][0], byte_spans[matched_j - 1][1]))
            i = matched_j

        result = tuple(out)
        if len(self._encode_cache) < 50_000:
            self._encode_cache[piece] = result
        return result

    def encode_with_spans(
        self,
        text: str,
        gold_boundaries: Optional[Sequence[int]] = None,
    ) -> TokenizerOutput:
        norm = self.normalize(text)
        input_ids: List[int] = []
        spans: List[TokenSpan] = []

        for piece, offset in pretokenize_with_offsets(norm, allow_cross_word_merges=False):
            for tid, ls, le in self._encode_piece_cached(piece):
                input_ids.append(tid)
                spans.append(
                    TokenSpan(
                        token_id=tid,
                        token_str=bytes_to_display_str(self.id_to_bytes[tid]),
                        start_char=offset + ls,
                        end_char=offset + le,
                    )
                )
        return TokenizerOutput(input_ids=input_ids, spans=spans, normalized_text=norm)
