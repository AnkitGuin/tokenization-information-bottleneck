"""Deterministic Byte-Level BPE tokenizer with exact contiguous character-span tracking."""

from __future__ import annotations

import heapq
import re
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

# GPT-2 style pre-tokenization: attaches single leading space to word while preserving
# every whitespace character contiguously (lossless partition of any Unicode string).
GPT2_PRETOKEN_RE = re.compile(r" ?[^\s]+|\s")


def pretokenize_with_offsets(
    text: str, allow_cross_word_merges: bool = False
) -> List[Tuple[str, int]]:
    """Return list of (piece, start_char) forming an exact contiguous partition of text."""
    if not text:
        return []
    if allow_cross_word_merges:
        return [(text, 0)]
    return [(m.group(0), m.start()) for m in GPT2_PRETOKEN_RE.finditer(text)]


class StandardBPETokenizer(BaseTokenizer):
    """Lossless deterministic Byte-Level BPE with priority merge table and span merging."""

    name = "bpe"
    is_lossless = True

    def __init__(
        self,
        vocab_size: int = 1024,
        allow_cross_word_merges: bool = False,
        min_pair_freq: int = 2,
    ) -> None:
        super().__init__(vocab_size=vocab_size)
        self.allow_cross_word_merges = bool(allow_cross_word_merges)
        self.min_pair_freq = int(min_pair_freq)
        # merges: list of (left_id, right_id, new_id) in priority order
        self.merges: List[Tuple[int, int, int]] = []
        self.merge_ranks: Dict[Tuple[int, int], Tuple[int, int]] = {}  # (l, r) -> (rank, new_id)
        self._encode_cache: Dict[str, Tuple[Tuple[int, int, int], ...]] = {}

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "StandardBPETokenizer":
        self._init_base_byte_vocab()
        self.merges = []
        self.merge_ranks = {}
        self._encode_cache = {}

        # Count pre-token byte sequences
        word_counts: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            norm = self.normalize(text)
            for piece, _ in pretokenize_with_offsets(norm, self.allow_cross_word_merges):
                seq = tuple(SPECIAL_OFFSET + b for b in piece.encode("utf-8"))
                if len(seq) >= 2:
                    word_counts[seq] += 1

        num_merges = max(0, self.target_vocab_size - (SPECIAL_OFFSET + 256))
        if num_merges == 0 or not word_counts:
            return self

        words: List[List[int]] = [list(seq) for seq in word_counts.keys()]
        counts: List[int] = list(word_counts.values())

        pair_freq: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

        for wid, seq in enumerate(words):
            c = counts[wid]
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_freq[p] += c
                pair_to_words[p].add(wid)

        # Max-heap via (-freq, pair) for deterministic tie-breaking
        heap: List[Tuple[int, Tuple[int, int]]] = [
            (-f, p) for p, f in pair_freq.items() if f >= self.min_pair_freq
        ]
        heapq.heapify(heap)

        next_id = SPECIAL_OFFSET + 256
        for rank in range(num_merges):
            best_pair: Optional[Tuple[int, int]] = None
            while heap:
                neg_f, cand = heapq.heappop(heap)
                cur_f = pair_freq.get(cand, 0)
                if cur_f < self.min_pair_freq:
                    continue
                if -neg_f != cur_f:
                    # Stale heap entry; push refreshed count
                    heapq.heappush(heap, (-cur_f, cand))
                    continue
                best_pair = cand
                break

            if best_pair is None:
                break

            left_id, right_id = best_pair
            new_id = next_id
            next_id += 1
            self.merges.append((left_id, right_id, new_id))
            self.merge_ranks[best_pair] = (rank, new_id)
            self.id_to_bytes[new_id] = self.id_to_bytes[left_id] + self.id_to_bytes[right_id]

            affected_wids = list(pair_to_words.pop(best_pair, set()))
            dirty_pairs: Set[Tuple[int, int]] = set()

            for wid in affected_wids:
                seq = words[wid]
                if len(seq) < 2:
                    continue
                c = counts[wid]
                # Remove old pair contributions for this word
                for i in range(len(seq) - 1):
                    p = (seq[i], seq[i + 1])
                    pair_freq[p] -= c
                    dirty_pairs.add(p)

                # Merge occurrences left-to-right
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

                # Add new pair contributions
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_freq[p] += c
                    pair_to_words[p].add(wid)
                    dirty_pairs.add(p)

            pair_freq[best_pair] = 0
            for p in dirty_pairs:
                f = pair_freq.get(p, 0)
                if f >= self.min_pair_freq:
                    heapq.heappush(heap, (-f, p))

        return self

    def _encode_piece_cached(self, piece: str) -> Tuple[Tuple[int, int, int], ...]:
        """Encode a single pre-token into tuples of (token_id, local_start, local_end)."""
        cached = self._encode_cache.get(piece)
        if cached is not None:
            return cached

        raw_bytes, byte_spans = text_to_byte_char_spans(piece)
        # Each item: [token_id, start_char, end_char]
        items: List[List[int]] = [
            [SPECIAL_OFFSET + b, s, e] for b, (s, e) in zip(raw_bytes, byte_spans)
        ]

        merge_ranks = self.merge_ranks
        if len(items) >= 2 and merge_ranks:
            while len(items) >= 2:
                best_rank = 10**12
                best_pair: Optional[Tuple[int, int]] = None
                best_new_id = -1
                for i in range(len(items) - 1):
                    pair = (items[i][0], items[i + 1][0])
                    info = merge_ranks.get(pair)
                    if info is not None and info[0] < best_rank:
                        best_rank = info[0]
                        best_pair = pair
                        best_new_id = info[1]
                if best_pair is None:
                    break
                # Merge all non-overlapping occurrences of best_pair left-to-right
                l_id, r_id = best_pair
                merged: List[List[int]] = []
                i = 0
                n = len(items)
                while i < n:
                    if i + 1 < n and items[i][0] == l_id and items[i + 1][0] == r_id:
                        merged.append([best_new_id, items[i][1], items[i + 1][2]])
                        i += 2
                    else:
                        merged.append(items[i])
                        i += 1
                items = merged

        result = tuple((it[0], it[1], it[2]) for it in items)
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

        for piece, offset in pretokenize_with_offsets(norm, self.allow_cross_word_merges):
            encoded_piece = self._encode_piece_cached(piece)
            for tid, ls, le in encoded_piece:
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
