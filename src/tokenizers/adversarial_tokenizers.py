"""Adversarial lossless tokenizers testing Theorem 1 and Cognetta et al. (2024).

1. CrossBoundaryOpaqueBPE : 100% lossless BPE prioritizing merges that straddle
   structural/morpheme boundaries (maximizes OMR at identical |V| and Shannon MI).
2. CognettaDuplicateBPE   : 100% lossless BPE splitting frequent tokens into d synonym
   token IDs deterministically by context hash -> boosts Renyi Efficiency E_2.5 while
   destroying contextual consistency (CSE) and cutting sample counts (ESC_N).
3. CognettaRandomDropBPE  : 100% lossless BPE trained to 1.4*|V| then dropping 0.4*|V|
   intermediate high-frequency tokens -> reshapes Renyi Efficiency while fracturing stems.
"""

from __future__ import annotations

import zlib
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.tokenizers.base import (
    BaseTokenizer,
    SPECIAL_OFFSET,
    TokenSpan,
    TokenizerOutput,
    bytes_to_display_str,
    text_to_byte_char_spans,
)
from src.tokenizers.bpe_standard import StandardBPETokenizer, pretokenize_with_offsets
from src.tokenizers.ib_bpe_tokenizer import CharacterBranchingEntropyModel


class CrossBoundaryOpaqueBPE(BaseTokenizer):
    """Lossless adversarial BPE maximizing Cross-Boundary Opaque Merges (OMR)."""

    name = "opaque_bpe"
    is_lossless = True

    def __init__(
        self,
        vocab_size: int = 1024,
        allow_cross_word_merges: bool = True,
        boundary_boost: float = 100.0,
        min_pair_freq: int = 2,
    ) -> None:
        super().__init__(vocab_size=vocab_size)
        self.allow_cross_word_merges = bool(allow_cross_word_merges)
        self.boundary_boost = float(boundary_boost)
        self.min_pair_freq = int(min_pair_freq)
        self.merges: List[Tuple[int, int, int]] = []
        self.merge_ranks: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._encode_cache: Dict[str, Tuple[Tuple[int, int, int], ...]] = {}

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "CrossBoundaryOpaqueBPE":
        self._init_base_byte_vocab()
        self.merges = []
        self.merge_ranks = {}
        self._encode_cache = {}

        # Detect structural boundaries (use gold when available, else unsupervised branching entropy)
        ent_model: Optional[CharacterBranchingEntropyModel] = None
        if gold_boundaries_list is None:
            ent_model = CharacterBranchingEntropyModel(order=5, spike_percentile=70.0)
            ent_model.fit(texts)

        # Build sequence table with exact byte boundary marker sets
        seq_counts: Counter[Tuple[bytes, Tuple[int, ...]]] = Counter()
        for idx, text in enumerate(texts):
            norm = self.normalize(text)
            if not norm:
                continue
            if gold_boundaries_list is not None:
                bset = set(gold_boundaries_list[idx])
            else:
                assert ent_model is not None
                bset = set(ent_model.detect_text_boundaries(norm))

            for piece, offset in pretokenize_with_offsets(norm, self.allow_cross_word_merges):
                raw_b, byte_spans = text_to_byte_char_spans(piece)
                if len(raw_b) < 2:
                    continue
                b_marks = tuple(
                    bp
                    for bp in range(1, len(raw_b))
                    if (offset + byte_spans[bp - 1][1]) in bset
                    and byte_spans[bp][0] == byte_spans[bp - 1][1]
                )
                seq_counts[(raw_b, b_marks)] += 1

        num_merges = max(0, self.target_vocab_size - (SPECIAL_OFFSET + 256))
        if num_merges == 0 or not seq_counts:
            return self

        # Keep top sequences for fast training
        top_seqs = seq_counts.most_common(12_000)
        words: List[List[int]] = []
        word_ends: List[List[int]] = []
        word_marks: List[Set[int]] = []
        counts: List[int] = []

        for (raw_b, b_marks), c in top_seqs:
            words.append([SPECIAL_OFFSET + b for b in raw_b])
            word_ends.append(list(range(1, len(raw_b) + 1)))
            word_marks.append(set(b_marks))
            counts.append(c)

        pair_freq: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_cross_freq: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[int, int], Set[int]] = defaultdict(set)
        # Track whether a token ALREADY contains an internal boundary so merging it propagates opacity
        token_is_opaque: Dict[int, bool] = {SPECIAL_OFFSET + b: False for b in range(256)}

        for wid, seq in enumerate(words):
            c = counts[wid]
            ends = word_ends[wid]
            marks = word_marks[wid]
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_freq[p] += c
                if ends[i] in marks:
                    pair_cross_freq[p] += c
                pair_to_words[p].add(wid)

        active_pairs: Set[Tuple[int, int]] = {
            p for p, f in pair_freq.items() if f >= self.min_pair_freq
        }

        next_id = SPECIAL_OFFSET + 256
        for rank in range(num_merges):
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
                cross_f = pair_cross_freq.get(p, 0)
                # Strongly prioritize merges that cross a boundary or grow an opaque cross-boundary token
                if cross_f > 0:
                    score = float(pf) * (1.0 + self.boundary_boost * (cross_f / pf))
                elif token_is_opaque.get(p[0], False) or token_is_opaque.get(p[1], False):
                    score = float(pf) * 10.0
                else:
                    score = float(pf)
                if score > best_score or (score == best_score and (best_pair is None or p < best_pair)):
                    best_score = score
                    best_pair = p

            for p in stale:
                active_pairs.discard(p)
            if best_pair is None:
                break

            left_id, right_id = best_pair
            new_id = next_id
            next_id += 1
            self.merges.append((left_id, right_id, new_id))
            self.merge_ranks[best_pair] = (rank, new_id)
            self.id_to_bytes[new_id] = self.id_to_bytes[left_id] + self.id_to_bytes[right_id]
            token_is_opaque[new_id] = (
                pair_cross_freq.get(best_pair, 0) > 0
                or token_is_opaque.get(left_id, False)
                or token_is_opaque.get(right_id, False)
            )

            affected_wids = list(pair_to_words.pop(best_pair, set()))
            active_pairs.discard(best_pair)
            pair_freq[best_pair] = 0
            pair_cross_freq[best_pair] = 0

            for wid in affected_wids:
                seq = words[wid]
                if len(seq) < 2:
                    continue
                ends = word_ends[wid]
                marks = word_marks[wid]
                c = counts[wid]

                for i in range(len(seq) - 1):
                    p = (seq[i], seq[i + 1])
                    pair_freq[p] -= c
                    if ends[i] in marks:
                        pair_cross_freq[p] -= c

                new_seq: List[int] = []
                new_ends: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i + 1 < n and seq[i] == left_id and seq[i + 1] == right_id:
                        new_seq.append(new_id)
                        new_ends.append(ends[i + 1])
                        i += 2
                    else:
                        new_seq.append(seq[i])
                        new_ends.append(ends[i])
                        i += 1
                words[wid] = new_seq
                word_ends[wid] = new_ends

                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_freq[p] += c
                    if new_ends[i] in marks:
                        pair_cross_freq[p] += c
                    pair_to_words[p].add(wid)
                    if pair_freq[p] >= self.min_pair_freq:
                        active_pairs.add(p)

        return self

    def _encode_piece_cached(self, piece: str) -> Tuple[Tuple[int, int, int], ...]:
        cached = self._encode_cache.get(piece)
        if cached is not None:
            return cached

        raw_bytes, byte_spans = text_to_byte_char_spans(piece)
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


class CognettaDuplicateBPE(BaseTokenizer):
    """Cognetta et al. (LREC-COLING 2024) Duplicate-BPE counterexample.

    Trains StandardBPE to ~0.6*|V|, then allocates the remaining ~0.4*|V| vocabulary slots
    as exact byte-synonym duplicates of the highest-frequency tokens, routed deterministically
    by local character context hash. Flattens the unigram distribution (boosting Renyi E_2.5)
    while shattering contextual consistency (CSE) and reducing effective coverage (ESC_N).
    """

    name = "cognetta_dup"
    is_lossless = True

    def __init__(self, vocab_size: int = 1024, base_ratio: float = 0.6) -> None:
        super().__init__(vocab_size=vocab_size)
        self.base_ratio = float(base_ratio)
        base_v = max(SPECIAL_OFFSET + 256 + 16, int(round(vocab_size * self.base_ratio)))
        base_v = min(base_v, vocab_size)
        self.base_bpe = StandardBPETokenizer(vocab_size=base_v)
        # base_tid -> list of synonym IDs [base_tid, dup_1, dup_2, ...]
        self.synonym_map: Dict[int, List[int]] = {}

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "CognettaDuplicateBPE":
        self.base_bpe.fit(texts)
        self.id_to_bytes = dict(self.base_bpe.id_to_bytes)
        self.synonym_map = {}

        # Count base token frequencies on training texts (subset up to 8000 for speed)
        tok_counts: Counter[int] = Counter()
        for text in texts[:8000]:
            out = self.base_bpe.encode_with_spans(text)
            tok_counts.update(out.input_ids)

        extra_slots = max(0, self.target_vocab_size - self.vocab_size)
        if extra_slots == 0 or not tok_counts:
            return self

        # Greedily allocate each extra duplicate slot to the token with the highest current
        # per-synonym frequency (count / num_synonyms) -> maximizes Renyi entropy flattening!
        syn_counts: Dict[int, int] = {tid: 1 for tid in tok_counts}
        # Only duplicate tokens that actually occurred >= 4 times
        candidates = [tid for tid, c in tok_counts.items() if c >= 4]
        if not candidates:
            return self

        next_id = max(self.id_to_bytes.keys()) + 1
        for _ in range(extra_slots):
            # Pick token with highest current frequency per synonym
            best_tid = max(candidates, key=lambda t: (tok_counts[t] / syn_counts[t], -t))
            syn_counts[best_tid] += 1
            if best_tid not in self.synonym_map:
                self.synonym_map[best_tid] = [best_tid]
            self.synonym_map[best_tid].append(next_id)
            self.id_to_bytes[next_id] = self.id_to_bytes[best_tid]
            next_id += 1

        return self

    def encode_with_spans(
        self,
        text: str,
        gold_boundaries: Optional[Sequence[int]] = None,
    ) -> TokenizerOutput:
        base_out = self.base_bpe.encode_with_spans(text)
        norm = base_out.normalized_text
        n_chars = len(norm)
        input_ids: List[int] = []
        spans: List[TokenSpan] = []

        for idx, sp in enumerate(base_out.spans):
            syns = self.synonym_map.get(sp.token_id)
            if syns is not None and len(syns) > 1:
                left_ctx = norm[max(0, sp.start_char - 3) : sp.start_char]
                right_ctx = norm[sp.end_char : min(n_chars, sp.end_char + 3)]
                ctx_key = f"{left_ctx}|{right_ctx}|{idx % len(syns)}".encode("utf-8")
                choice = zlib.crc32(ctx_key) % len(syns)
                tid = syns[choice]
                input_ids.append(tid)
                spans.append(
                    TokenSpan(
                        token_id=tid,
                        token_str=sp.token_str,
                        start_char=sp.start_char,
                        end_char=sp.end_char,
                    )
                )
            else:
                input_ids.append(sp.token_id)
                spans.append(sp)

        return TokenizerOutput(input_ids=input_ids, spans=spans, normalized_text=norm)


class CognettaRandomDropBPE(BaseTokenizer):
    """Cognetta et al. (LREC-COLING 2024) Random-Drop-BPE counterexample.

    Trains StandardBPE to 1.4*|V|, drops 0.4*|V| intermediate high-frequency merged tokens,
    and encodes via longest-match over the surviving vocabulary + 256 base bytes (100% lossless).
    """

    name = "cognetta_drop"
    is_lossless = True

    def __init__(self, vocab_size: int = 1024, oversample_ratio: float = 1.4, seed: int = 42) -> None:
        super().__init__(vocab_size=vocab_size)
        self.oversample_ratio = float(oversample_ratio)
        self.seed = int(seed)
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
    ) -> "CognettaRandomDropBPE":
        self._init_base_byte_vocab()
        self.bytes_to_id = {bytes([b]): SPECIAL_OFFSET + b for b in range(256)}
        self._encode_cache = {}

        base_count = SPECIAL_OFFSET + 256
        target_merged = max(0, self.target_vocab_size - base_count)
        expanded_v = base_count + int(round(target_merged * self.oversample_ratio))
        big_bpe = StandardBPETokenizer(vocab_size=expanded_v)
        big_bpe.fit(texts)

        merged_ids = [tid for tid in big_bpe.id_to_bytes.keys() if tid >= base_count]
        if len(merged_ids) > target_merged:
            # Drop from the upper-frequency half (early/intermediate merges) with deterministic RNG
            rng = np.random.default_rng(self.seed)
            n_drop = len(merged_ids) - target_merged
            # Focus drops on intermediate high-frequency merges (indices 0 .. 70%)
            pool_end = max(n_drop, int(len(merged_ids) * 0.75))
            drop_pool = merged_ids[:pool_end]
            dropped = set(int(x) for x in rng.choice(drop_pool, size=n_drop, replace=False))
            kept_ids = [tid for tid in merged_ids if tid not in dropped]
        else:
            kept_ids = merged_ids

        next_id = base_count
        self._max_token_bytes = 1
        for old_tid in kept_ids:
            b = big_bpe.id_to_bytes[old_tid]
            if b not in self.bytes_to_id:
                self.bytes_to_id[b] = next_id
                self.id_to_bytes[next_id] = b
                if len(b) > self._max_token_bytes:
                    self._max_token_bytes = len(b)
                next_id += 1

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
