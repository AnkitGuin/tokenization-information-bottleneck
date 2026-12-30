"""Novel IB-BPE (Information-Bottleneck Regularized BPE) & Unsupervised Branching Entropy Detector.

Implements Section 3.6 verbatim:
1. Forward & backward character 5-gram Witten-Bell smoothed language model on raw training strings.
2. Symmetric branching-entropy increase Delta_h(x, t) flagging intra-word structural spikes B_H(x)
   above the 75th percentile threshold delta_H.
3. IB-penalized BPE merge score:
     Score_IB(u, v) = log freq(u, v) - lambda_omr * SpikeRate(u|v) - lambda_cse * Delta_CSE(u, v)
   with hard finite-sample coverage stopping constraint tau_min(N).
"""

from __future__ import annotations

import math
import re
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

# Split words cleanly from whitespace so identical stems do NOT fracture into "stem" vs " stem"
IB_PRETOKEN_RE = re.compile(r"[^\s]+|\s")


def _pretokenize_clean(text: str) -> List[Tuple[str, int]]:
    if not text:
        return []
    return [(m.group(0), m.start()) for m in IB_PRETOKEN_RE.finditer(text)]


class CharacterBranchingEntropyModel:
    """Forward & backward character 5-gram Witten-Bell branching entropy boundary detector."""

    def __init__(self, order: int = 5, spike_percentile: float = 75.0) -> None:
        self.order = int(order)
        self.spike_percentile = float(spike_percentile)
        # context -> Counter(next_char)
        self.fwd_counts: Dict[str, Counter[str]] = defaultdict(Counter)
        self.bwd_counts: Dict[str, Counter[str]] = defaultdict(Counter)
        self._fwd_h_cache: Dict[str, float] = {}
        self._bwd_h_cache: Dict[str, float] = {}
        self.delta_h_threshold: float = 0.25

    def _context_entropy(
        self,
        ctx: str,
        table: Dict[str, Counter[str]],
        cache: Dict[str, float],
    ) -> float:
        """Witten-Bell smoothed branching entropy H(P(. | ctx)) in bits."""
        cached = cache.get(ctx)
        if cached is not None:
            return cached

        # Back off to longest observed context (Witten-Bell interpolation / backoff)
        counts = table.get(ctx)
        if not counts:
            if len(ctx) > 1:
                val = self._context_entropy(ctx[1:], table, cache)
            else:
                counts0 = table.get("", Counter())
                val = self._witten_bell_entropy(counts0, fallback_h=4.7)
            cache[ctx] = val
            return val

        total = sum(counts.values())
        n_unique = len(counts)
        if total == 0:
            val = 4.7
        else:
            # Witten-Bell discount mass T / (N + T) backed off to shorter context
            backoff_weight = n_unique / (total + n_unique)
            if len(ctx) > 0:
                lower_h = self._context_entropy(ctx[1:], table, cache)
            else:
                lower_h = 4.7
            emp_h = 0.0
            for c in counts.values():
                p = c / total
                emp_h -= p * math.log2(p)
            val = (1.0 - backoff_weight) * emp_h + backoff_weight * lower_h
        cache[ctx] = val
        return val

    @staticmethod
    def _witten_bell_entropy(counts: Counter[str], fallback_h: float = 4.7) -> float:
        total = sum(counts.values())
        if total == 0:
            return fallback_h
        h = 0.0
        for c in counts.values():
            p = c / total
            h -= p * math.log2(p)
        return h

    def fit(self, texts: Sequence[str], max_words: int = 40_000) -> "CharacterBranchingEntropyModel":
        self.fwd_counts = defaultdict(Counter)
        self.bwd_counts = defaultdict(Counter)
        self._fwd_h_cache = {}
        self._bwd_h_cache = {}

        words: List[str] = []
        for text in texts:
            for w in text.split():
                if w:
                    words.append(w)
                    if len(words) >= max_words:
                        break
            if len(words) >= max_words:
                break

        bos = "^"
        eos = "$"
        max_ctx = self.order - 1

        for w in words:
            padded_f = bos + w + eos
            for i in range(1, len(padded_f)):
                ch = padded_f[i]
                for k in range(0, min(max_ctx, i) + 1):
                    ctx = padded_f[i - k : i]
                    self.fwd_counts[ctx][ch] += 1

            rev = w[::-1]
            padded_b = bos + rev + eos
            for i in range(1, len(padded_b)):
                ch = padded_b[i]
                for k in range(0, min(max_ctx, i) + 1):
                    ctx = padded_b[i - k : i]
                    self.bwd_counts[ctx][ch] += 1

        # Calibrate delta_H as the 75th percentile of positive intra-word spikes
        unique_words = list(dict.fromkeys(words))[:4000]
        pos_deltas: List[float] = []
        for w in unique_words:
            if len(w) < 3:
                continue
            deltas = self.word_boundary_scores(w)
            for d in deltas.values():
                if d > 1e-6:
                    pos_deltas.append(d)

        if pos_deltas:
            self.delta_h_threshold = float(np.percentile(pos_deltas, self.spike_percentile))
        else:
            self.delta_h_threshold = 0.25
        return self

    def word_boundary_scores(self, word: str) -> Dict[int, float]:
        """Compute symmetric branching-entropy increase Delta_h(word, t) for t in 1..len(word)-1."""
        n = len(word)
        if n < 2:
            return {}
        max_ctx = self.order - 1
        padded_f = "^" + word
        h_fwd = [0.0] * (n + 1)
        for t in range(0, n + 1):
            start = max(0, t + 1 - max_ctx)
            ctx = padded_f[start : t + 1]
            h_fwd[t] = self._context_entropy(ctx, self.fwd_counts, self._fwd_h_cache)

        rev = word[::-1]
        padded_b = "^" + rev
        h_bwd = [0.0] * (n + 1)
        for t in range(1, n):
            # Right context of boundary t in original word is word[t:], which reversed is rev[:n-t]
            r_pos = n - t
            start = max(0, r_pos + 1 - max_ctx)
            ctx = padded_b[start : r_pos + 1]
            h_bwd[t] = self._context_entropy(ctx, self.bwd_counts, self._bwd_h_cache)
        # Edge positions for t+1 reference
        h_bwd[n] = self._context_entropy("^", self.bwd_counts, self._bwd_h_cache)
        h_bwd[0] = self._context_entropy(padded_b[max(0, n + 1 - max_ctx) : n + 1], self.bwd_counts, self._bwd_h_cache)

        scores: Dict[int, float] = {}
        for t in range(1, n):
            inc_f = max(0.0, h_fwd[t] - h_fwd[t - 1])
            inc_b = max(0.0, h_bwd[t] - h_bwd[t + 1])
            scores[t] = 0.5 * (inc_f + inc_b)
        return scores

    def detect_word_spikes(self, word: str) -> Set[int]:
        """Return unsupervised intra-word structural spike char indices B_H(word)."""
        scores = self.word_boundary_scores(word)
        return {t for t, sc in scores.items() if sc > self.delta_h_threshold}

    def detect_text_boundaries(self, text: str) -> List[int]:
        """Return unsupervised structural boundaries (word-ends + intra-word spikes) for a full text."""
        boundaries: Set[int] = set()
        n = len(text)
        i = 0
        while i < n:
            if text[i].isspace():
                i += 1
                continue
            j = i
            while j < n and not text[j].isspace():
                j += 1
            word = text[i:j]
            for t in self.detect_word_spikes(word):
                boundaries.add(i + t)
            if j < n:
                boundaries.add(j)
            i = j
        return sorted(boundaries)


class IBRegularizedBPETokenizer(BaseTokenizer):
    """Information-Bottleneck Regularized BPE (IB-BPE) from Section 3.6.

    Penalizes merges across unsupervised character branching-entropy spikes (suppressing OMR),
    penalizes asymmetric context-specific merges (suppressing CSE), and enforces a hard
    finite-sample coverage stopping constraint tau_min(N) (protecting ESC_N).
    """

    name = "ib_bpe"
    is_lossless = True

    def __init__(
        self,
        vocab_size: int = 1024,
        lambda_omr: float = 2.5,
        lambda_cse: float = 1.0,
        tau_min: Optional[int] = None,
        spike_percentile: float = 75.0,
    ) -> None:
        super().__init__(vocab_size=vocab_size)
        self.lambda_omr = float(lambda_omr)
        self.lambda_cse = float(lambda_cse)
        self.tau_min_override = tau_min
        self.spike_percentile = float(spike_percentile)
        self.effective_tau_min: int = 10
        self.entropy_model = CharacterBranchingEntropyModel(
            order=5, spike_percentile=spike_percentile
        )
        self.merges: List[Tuple[int, int, int]] = []
        self.merge_ranks: Dict[Tuple[int, int], Tuple[int, int]] = {}
        self._encode_cache: Dict[str, Tuple[Tuple[int, int, int], ...]] = {}

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "IBRegularizedBPETokenizer":
        self._init_base_byte_vocab()
        self.merges = []
        self.merge_ranks = {}
        self._encode_cache = {}

        # Step 1: Unsupervised character branching entropy boundary detector
        self.entropy_model = CharacterBranchingEntropyModel(
            order=5, spike_percentile=self.spike_percentile
        )
        self.entropy_model.fit(texts)

        # Count clean non-whitespace words & total characters for finite-sample gate tau_min(N)
        word_str_counts: Counter[str] = Counter()
        total_chars = 0
        for text in texts:
            norm = self.normalize(text)
            total_chars += len(norm)
            for piece, _ in _pretokenize_clean(norm):
                if not piece.isspace():
                    word_str_counts[piece] += 1

        if self.tau_min_override is not None:
            tau_min = max(2, int(self.tau_min_override))
        else:
            tau_min = max(10, int(math.floor(0.0002 * total_chars)))
        self.effective_tau_min = tau_min

        num_merges = max(0, self.target_vocab_size - (SPECIAL_OFFSET + 256))
        if num_merges == 0 or not word_str_counts:
            return self

        # Build byte-level representation + byte-index spike sets for each unique word
        words: List[List[int]] = []
        # Track byte end-positions of each token in each word so we know exact junction byte offset
        word_ends: List[List[int]] = []
        word_spikes_bytes: List[Set[int]] = []
        counts: List[int] = []

        for w_str, c in word_str_counts.items():
            raw_b, byte_spans = text_to_byte_char_spans(w_str)
            if len(raw_b) < 2:
                continue
            char_spikes = self.entropy_model.detect_word_spikes(w_str)
            # Map char boundary t -> byte boundary b_pos where byte_spans[b_pos - 1][1] == t
            b_spikes: Set[int] = set()
            for b_pos in range(1, len(raw_b)):
                if byte_spans[b_pos - 1][1] in char_spikes and byte_spans[b_pos][0] == byte_spans[b_pos - 1][1]:
                    b_spikes.add(b_pos)
            words.append([SPECIAL_OFFSET + b for b in raw_b])
            word_ends.append(list(range(1, len(raw_b) + 1)))
            word_spikes_bytes.append(b_spikes)
            counts.append(c)

        token_freq: Dict[int, int] = defaultdict(int)
        pair_freq: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_spike_freq: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

        for wid, seq in enumerate(words):
            c = counts[wid]
            ends = word_ends[wid]
            spikes = word_spikes_bytes[wid]
            for tok in seq:
                token_freq[tok] += c
            for i in range(len(seq) - 1):
                p = (seq[i], seq[i + 1])
                pair_freq[p] += c
                if ends[i] in spikes:
                    pair_spike_freq[p] += c
                pair_to_words[p].add(wid)

        active_pairs: Set[Tuple[int, int]] = {p for p, f in pair_freq.items() if f >= tau_min}
        base_limit = SPECIAL_OFFSET + 256
        next_id = base_limit
        half_tau = tau_min / 2.0

        for rank in range(num_merges):
            if not active_pairs:
                break

            best_pair: Optional[Tuple[int, int]] = None
            best_score = -math.inf
            stale: List[Tuple[int, int]] = []

            for p in active_pairs:
                pf = pair_freq.get(p, 0)
                if pf < tau_min:
                    stale.append(p)
                    continue

                u, v = p
                fu = token_freq.get(u, pf)
                fv = token_freq.get(v, pf)

                # Hard finite-sample coverage guard on residual counts of non-base tokens
                res_u = fu - pf
                res_v = fv - pf
                if u >= base_limit and 0 < res_u < half_tau:
                    continue
                if v >= base_limit and 0 < res_v < half_tau:
                    continue

                spike_rate = pair_spike_freq.get(p, 0) / max(1, pf)
                delta_cse = 1.0 - (2.0 * pf) / max(1.0, float(fu + fv))
                delta_cse = min(max(delta_cse, 0.0), 1.0)

                score = math.log(pf) - self.lambda_omr * spike_rate - self.lambda_cse * delta_cse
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

            affected_wids = list(pair_to_words.pop(best_pair, set()))
            active_pairs.discard(best_pair)
            pair_freq[best_pair] = 0
            pair_spike_freq[best_pair] = 0

            for wid in affected_wids:
                seq = words[wid]
                if len(seq) < 2:
                    continue
                ends = word_ends[wid]
                spikes = word_spikes_bytes[wid]
                c = counts[wid]

                for tok in seq:
                    token_freq[tok] -= c
                for i in range(len(seq) - 1):
                    p = (seq[i], seq[i + 1])
                    pair_freq[p] -= c
                    if ends[i] in spikes:
                        pair_spike_freq[p] -= c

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

                for tok in new_seq:
                    token_freq[tok] += c
                for i in range(len(new_seq) - 1):
                    p = (new_seq[i], new_seq[i + 1])
                    pair_freq[p] += c
                    if new_ends[i] in spikes:
                        pair_spike_freq[p] += c
                    pair_to_words[p].add(wid)
                    if pair_freq[p] >= tau_min:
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

        for piece, offset in _pretokenize_clean(norm):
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
