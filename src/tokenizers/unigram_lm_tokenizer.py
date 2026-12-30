"""Unigram LM tokenizer (Kudo 2018) with EM + Viterbi forward-backward pruning."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from src.tokenizers.base import (
    BaseTokenizer,
    SPECIAL_OFFSET,
    TokenSpan,
    TokenizerOutput,
    bytes_to_display_str,
    text_to_byte_char_spans,
)
from src.tokenizers.bpe_standard import pretokenize_with_offsets


def _logsumexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a > b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


class UnigramLMTokenizer(BaseTokenizer):
    """Lossless byte-fallback Unigram LM tokenizer (EM + Viterbi pruning + Viterbi decoding)."""

    name = "unigram"
    is_lossless = True

    def __init__(
        self,
        vocab_size: int = 1024,
        max_piece_bytes: int = 12,
        n_em_rounds: int = 4,
        prune_ratio: float = 0.20,
    ) -> None:
        super().__init__(vocab_size=vocab_size)
        self.max_piece_bytes = int(max_piece_bytes)
        self.n_em_rounds = int(n_em_rounds)
        self.prune_ratio = float(prune_ratio)
        self.token_log_probs: Dict[bytes, float] = {
            bytes([b]): -math.log(256.0) for b in range(256)
        }
        self.bytes_to_id: Dict[bytes, int] = {
            bytes([b]): SPECIAL_OFFSET + b for b in range(256)
        }
        self._max_token_bytes: int = 1
        self._encode_cache: Dict[str, Tuple[Tuple[int, int, int], ...]] = {}

    def _forward_backward_word(
        self,
        word: bytes,
        log_probs: Dict[bytes, float],
        max_len: int,
    ) -> Tuple[float, Dict[bytes, float]]:
        """Exact log-space forward-backward marginal counts for a single byte sequence."""
        n = len(word)
        neg_inf = -math.inf
        alpha = [neg_inf] * (n + 1)
        alpha[0] = 0.0
        # Pre-collect valid transitions to avoid repeated dict lookups
        edges: List[List[Tuple[int, bytes, float]]] = [[] for _ in range(n)]
        for i in range(n):
            upper = min(n, i + max_len)
            row = edges[i]
            for j in range(i + 1, upper + 1):
                sub = word[i:j]
                lp = log_probs.get(sub)
                if lp is not None:
                    row.append((j, sub, lp))
                    if alpha[i] > neg_inf:
                        alpha[j] = _logsumexp(alpha[j], alpha[i] + lp)

        total_ll = alpha[n]
        beta = [neg_inf] * (n + 1)
        beta[n] = 0.0
        for i in range(n - 1, -1, -1):
            acc = neg_inf
            for j, _, lp in edges[i]:
                if beta[j] > neg_inf:
                    acc = _logsumexp(acc, lp + beta[j])
            beta[i] = acc

        expected: Dict[bytes, float] = defaultdict(float)
        if total_ll > neg_inf:
            for i in range(n):
                ai = alpha[i]
                if ai == neg_inf:
                    continue
                for j, sub, lp in edges[i]:
                    bj = beta[j]
                    if bj == neg_inf:
                        continue
                    post = math.exp(ai + lp + bj - total_ll)
                    expected[sub] += post
        return total_ll, expected

    def _viterbi_segment_bytes(
        self, word: bytes, log_probs: Dict[bytes, float], max_len: int
    ) -> List[Tuple[int, int, bytes]]:
        n = len(word)
        neg_inf = -math.inf
        dp = [neg_inf] * (n + 1)
        back = [-1] * (n + 1)
        dp[0] = 0.0
        for i in range(n):
            di = dp[i]
            if di == neg_inf:
                continue
            upper = min(n, i + max_len)
            for j in range(i + 1, upper + 1):
                sub = word[i:j]
                lp = log_probs.get(sub)
                if lp is not None:
                    cand = di + lp
                    if cand > dp[j]:
                        dp[j] = cand
                        back[j] = i

        segs: List[Tuple[int, int, bytes]] = []
        cur = n
        while cur > 0:
            prev = back[cur]
            if prev < 0:
                prev = cur - 1
            segs.append((prev, cur, word[prev:cur]))
            cur = prev
        segs.reverse()
        return segs

    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "UnigramLMTokenizer":
        self._init_base_byte_vocab()
        self.bytes_to_id = {bytes([b]): SPECIAL_OFFSET + b for b in range(256)}
        self._encode_cache = {}

        # Count pre-tokens
        word_counts: Counter[bytes] = Counter()
        for text in texts:
            norm = self.normalize(text)
            for piece, _ in pretokenize_with_offsets(norm, allow_cross_word_merges=False):
                pb = piece.encode("utf-8")
                if pb:
                    word_counts[pb] += 1

        target_non_bytes = max(0, self.target_vocab_size - (SPECIAL_OFFSET + 256))
        if target_non_bytes == 0 or not word_counts:
            self.token_log_probs = {bytes([b]): -math.log(256.0) for b in range(256)}
            self._max_token_bytes = 1
            return self

        # 1. Seed vocabulary: top frequent substrings (len 2..max_piece_bytes) + all 256 single bytes
        sub_counts: Counter[bytes] = Counter()
        for w, c in word_counts.items():
            nw = len(w)
            for i in range(nw):
                upper = min(nw, i + self.max_piece_bytes)
                for j in range(i + 2, upper + 1):
                    sub_counts[w[i:j]] += c

        seed_non_byte_cap = min(max(4 * target_non_bytes, target_non_bytes + 256), 16_000)
        seed_tokens: List[Tuple[bytes, int]] = [
            (tok, cnt) for tok, cnt in sub_counts.most_common(seed_non_byte_cap) if cnt >= 2
        ]

        # Initialize log probabilities proportional to counts
        raw_probs: Dict[bytes, float] = {bytes([b]): 1.0 for b in range(256)}
        for w, c in word_counts.items():
            for b in w:
                raw_probs[bytes([b])] += float(c)
        for tok, cnt in seed_tokens:
            raw_probs[tok] = float(cnt)

        total_mass = sum(raw_probs.values())
        log_probs: Dict[bytes, float] = {
            tok: math.log(max(val / total_mass, 1e-12)) for tok, val in raw_probs.items()
        }

        # Cap unique words used in EM for speed while preserving high-frequency coverage
        top_words = word_counts.most_common(8000)
        base_bytes = {bytes([b]) for b in range(256)}

        # 2. Iterative EM + Viterbi likelihood-loss pruning
        max_rounds = max(self.n_em_rounds, 1)
        round_idx = 0
        while True:
            cur_max_len = max((len(t) for t in log_probs), default=1)
            # E-step via exact forward-backward
            exp_counts: Dict[bytes, float] = defaultdict(lambda: 1e-6)
            for b in base_bytes:
                exp_counts[b] = 1e-3
            for w, c in top_words:
                _, word_exp = self._forward_backward_word(w, log_probs, cur_max_len)
                for tok, ec in word_exp.items():
                    exp_counts[tok] += ec * c

            # M-step
            z = sum(exp_counts.values())
            log_probs = {tok: math.log(max(exp_counts[tok] / z, 1e-12)) for tok in log_probs}

            non_byte_tokens = [tok for tok in log_probs if tok not in base_bytes]
            if len(non_byte_tokens) <= target_non_bytes:
                break

            # Compute approximate single-token likelihood loss via Viterbi usage & sub-segmentation
            viterbi_counts: Dict[bytes, float] = defaultdict(float)
            for w, c in top_words:
                for _, _, tok in self._viterbi_segment_bytes(w, log_probs, cur_max_len):
                    viterbi_counts[tok] += c

            losses: List[Tuple[float, bytes]] = []
            for tok in non_byte_tokens:
                vc = viterbi_counts.get(tok, 0.0)
                if vc <= 0.0:
                    losses.append((0.0, tok))
                    continue
                # Score alternative segmentation of tok excluding tok itself
                saved_lp = log_probs.pop(tok)
                alt_segs = self._viterbi_segment_bytes(tok, log_probs, min(cur_max_len, len(tok) - 1))
                alt_lp = sum(log_probs[s] for _, _, s in alt_segs)
                log_probs[tok] = saved_lp
                delta_loss = vc * max(0.0, saved_lp - alt_lp)
                losses.append((delta_loss, tok))

            losses.sort(key=lambda x: (x[0], x[1]))
            excess = len(non_byte_tokens) - target_non_bytes
            n_prune = max(1, int(len(non_byte_tokens) * self.prune_ratio))
            if round_idx >= max_rounds - 1:
                n_prune = excess
            else:
                n_prune = min(n_prune, excess)

            for _, tok in losses[:n_prune]:
                log_probs.pop(tok, None)

            round_idx += 1

        # Finalize vocabulary IDs
        self.token_log_probs = log_probs
        next_id = SPECIAL_OFFSET + 256
        # Sort deterministically by descending probability then bytes
        final_non_bytes = sorted(
            [t for t in log_probs if t not in base_bytes],
            key=lambda t: (-log_probs[t], t),
        )[:target_non_bytes]
        kept_log_probs = {b: log_probs[b] for b in base_bytes}
        for tok in final_non_bytes:
            self.bytes_to_id[tok] = next_id
            self.id_to_bytes[next_id] = tok
            kept_log_probs[tok] = log_probs[tok]
            next_id += 1

        self.token_log_probs = kept_log_probs
        self._max_token_bytes = max((len(t) for t in kept_log_probs), default=1)
        return self

    def _encode_piece_cached(self, piece: str) -> Tuple[Tuple[int, int, int], ...]:
        cached = self._encode_cache.get(piece)
        if cached is not None:
            return cached

        raw_bytes, byte_spans = text_to_byte_char_spans(piece)
        segs = self._viterbi_segment_bytes(raw_bytes, self.token_log_probs, self._max_token_bytes)
        out = tuple(
            (self.bytes_to_id[tok], byte_spans[bs][0], byte_spans[be - 1][1])
            for bs, be, tok in segs
        )
        if len(self._encode_cache) < 50_000:
            self._encode_cache[piece] = out
        return out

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
