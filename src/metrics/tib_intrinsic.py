"""Tokenization Information Bottleneck (TIB) intrinsic diagnostics: OMR, SSR, CSE, ESC_N, CLP, TAUE."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from src.data.schema import DataExample, MorphemeSpan
from src.tokenizers.base import BaseTokenizer, TokenizerOutput, UNK_ID
from src.tokenizers.ib_bpe_tokenizer import CharacterBranchingEntropyModel


DEFAULT_TIB_WEIGHTS: Dict[str, float] = {
    "coll": 2.0,
    "omr": 1.5,
    "cse": 1.0,
    "ssr": 0.5,
    "stat": 1.0,
}


def _span_overlaps(s_j: int, e_j: int, a_u: int, b_u: int) -> bool:
    """Return True if token span [s_j, e_j) overlaps constituent [a_u, b_u).

    Handles zero-width multi-byte continuation spans (s_j == e_j) belonging to char s_j.
    """
    if s_j == e_j:
        return a_u <= s_j < b_u
    return max(s_j, a_u) < min(e_j, b_u)


def _unsupervised_constituents(
    text: str, boundaries: Sequence[int]
) -> List[MorphemeSpan]:
    """Derive constituent spans from unsupervised structural boundaries when gold morphemes are absent."""
    cuts = {0, len(text)}
    for b in boundaries:
        if 0 < b < len(text):
            cuts.add(b)
    for i, ch in enumerate(text):
        if ch.isspace():
            cuts.add(i)
            cuts.add(i + 1)
    sorted_cuts = sorted(cuts)
    spans: List[MorphemeSpan] = []
    for i in range(len(sorted_cuts) - 1):
        a, b = sorted_cuts[i], sorted_cuts[i + 1]
        piece = text[a:b]
        if piece and not piece.isspace():
            spans.append(MorphemeSpan(text=piece, start_char=a, end_char=b, kind="unsupervised"))
    return spans


def compute_tib_intrinsic_metrics(
    tokenizer: BaseTokenizer,
    examples: Sequence[DataExample],
    sample_budget_n: Optional[int] = None,
    tau_id: float = 50.0,
    weights: Optional[Dict[str, float]] = None,
    encoded_outputs: Optional[Sequence[TokenizerOutput]] = None,
    unsupervised_entropy_model: Optional[CharacterBranchingEntropyModel] = None,
    min_cse_freq: int = 10,
) -> Dict[str, float]:
    """Compute OMR, SSR, CSE, ESC_N, TailDeficit_N, CLP, TIB-Penalty, and unified TAUE."""
    w = dict(DEFAULT_TIB_WEIGHTS if weights is None else weights)

    if not examples:
        return {
            "omr": 0.0,
            "ssr": 0.0,
            "cse": 0.0,
            "esc_n": 1.0,
            "tail_deficit_n": 0.0,
            "clp": 0.0,
            "tib_penalty": 0.0,
            "taue": 1.0,
        }

    # Check if we need unsupervised boundary detection (when gold annotations are absent)
    has_gold = any(bool(ex.gold_boundaries) for ex in examples)
    ent_model = unsupervised_entropy_model
    if not has_gold and ent_model is None:
        ent_model = CharacterBranchingEntropyModel(order=5, spike_percentile=75.0)
        ent_model.fit([ex.text for ex in examples])

    total_tokens = 0
    omr_straddle_tokens = 0

    total_units = 0
    total_unit_overlapping_tokens = 0

    # For CSE: map constituent string u -> Counter of segmentation signatures
    unit_seg_counts: Dict[str, Counter[Tuple[Tuple[int, bool, bool], ...]]] = defaultdict(Counter)

    # For ESC_N
    token_counts: Counter[int] = Counter()

    # For CLP (Collision Loss Proxy)
    raw_words: set[str] = set()
    encoded_words: set[Tuple[int, ...]] = set()
    unk_tokens = 0
    distorted_examples = 0

    for idx, ex in enumerate(examples):
        out = (
            encoded_outputs[idx]
            if encoded_outputs is not None
            else tokenizer.encode_with_spans(ex.text, gold_boundaries=ex.gold_boundaries)
        )
        ids = out.input_ids
        spans = out.spans
        total_tokens += len(ids)
        token_counts.update(ids)

        if not tokenizer.is_lossless:
            unk_tokens += sum(1 for tid in ids if tid == UNK_ID)
            if tokenizer.decode(ids) != ex.text:
                distorted_examples += 1
            for raw_w in ex.text.split():
                raw_words.add(raw_w)
                encoded_words.add(tuple(tokenizer.encode(raw_w)))

        # Only align char-level boundaries when normalization preserves string coordinates
        # (for lossy normalizers that change length, detect boundaries on normalized_text)
        same_coords = len(out.normalized_text) == len(ex.text)
        if ex.gold_boundaries and same_coords:
            b_list = ex.gold_boundaries
            u_list = ex.morphemes if ex.morphemes else _unsupervised_constituents(ex.text, b_list)
        else:
            if ent_model is None:
                ent_model = CharacterBranchingEntropyModel(order=5, spike_percentile=75.0)
                ent_model.fit([ex.text for ex in examples])
            b_list = ent_model.detect_text_boundaries(out.normalized_text)
            u_list = _unsupervised_constituents(out.normalized_text, b_list)

        # 1. OMR: fraction of tokens strictly straddling at least one structural boundary b in B*(x)
        if b_list and spans:
            b_idx = 0
            n_b = len(b_list)
            for sp in spans:
                s_j, e_j = sp.start_char, sp.end_char
                while b_idx < n_b and b_list[b_idx] <= s_j:
                    b_idx += 1
                if b_idx < n_b and s_j < b_list[b_idx] < e_j:
                    omr_straddle_tokens += 1

        # 2. SSR & 3. CSE over constituent spans U*(x)
        if u_list and spans:
            sp_ptr = 0
            n_sp = len(spans)
            for u in u_list:
                a_u, b_u = u.start_char, u.end_char
                if b_u <= a_u:
                    continue
                total_units += 1
                # Advance pointer while spans strictly precede a_u
                while sp_ptr < n_sp and spans[sp_ptr].end_char <= a_u and not (
                    spans[sp_ptr].start_char == spans[sp_ptr].end_char and spans[sp_ptr].start_char == a_u
                ):
                    sp_ptr += 1

                k = sp_ptr
                sig: List[Tuple[int, bool, bool]] = []
                while k < n_sp:
                    sp = spans[k]
                    if sp.start_char >= b_u and not (sp.start_char == sp.end_char and sp.start_char < b_u):
                        break
                    if _span_overlaps(sp.start_char, sp.end_char, a_u, b_u):
                        bleed_l = sp.start_char < a_u
                        bleed_r = sp.end_char > b_u
                        sig.append((sp.token_id, bleed_l, bleed_r))
                    k += 1

                overlap_cnt = max(1, len(sig))
                total_unit_overlapping_tokens += overlap_cnt
                if sig:
                    unit_seg_counts[u.text][tuple(sig)] += 1

    omr = omr_straddle_tokens / max(1, total_tokens)
    ssr = (
        1.0 - (total_units / max(1, total_unit_overlapping_tokens))
        if total_units > 0
        else 0.0
    )
    ssr = float(min(max(ssr, 0.0), 1.0))

    # 3. CSE: weighted normalized entropy of contextual segmentations for frequent units
    freq_threshold = min_cse_freq
    freq_units = {
        u: seg_c for u, seg_c in unit_seg_counts.items() if sum(seg_c.values()) >= freq_threshold
    }
    if not freq_units:
        freq_units = {
            u: seg_c for u, seg_c in unit_seg_counts.items() if sum(seg_c.values()) >= 2
        }

    cse_num = 0.0
    cse_den = 0.0
    for u_str, seg_counter in freq_units.items():
        u_total = sum(seg_counter.values())
        h_u = 0.0
        for c in seg_counter.values():
            p = c / u_total
            h_u -= p * math.log2(max(p, 1e-12))
        norm_factor = math.log2(max(2, len(u_str)))
        cse_num += u_total * (h_u / norm_factor)
        cse_den += u_total
    cse = min(1.0, cse_num / cse_den) if cse_den > 0.0 else 0.0

    # 4. ESC_N: Finite-sample effective coverage at sample budget N
    n_eval = len(examples)
    mean_len = total_tokens / max(1, n_eval)
    n_budget = sample_budget_n if sample_budget_n is not None else n_eval
    projected_total_tokens = float(n_budget) * mean_len

    esc_n = 0.0
    if total_tokens > 0 and tau_id > 0.0:
        for cnt in token_counts.values():
            p_v = cnt / total_tokens
            c_v = projected_total_tokens * p_v
            esc_n += p_v * min(1.0, c_v / tau_id)
    else:
        esc_n = 1.0
    esc_n = float(min(max(esc_n, 0.0), 1.0))
    tail_deficit_n = 1.0 - esc_n

    # 5. CLP: Collision Loss Proxy (strictly 0.0 for mathematically lossless bijective tokenizers)
    if tokenizer.is_lossless:
        clp = 0.0
    else:
        word_collision_rate = (
            max(0.0, 1.0 - len(encoded_words) / max(1, len(raw_words)))
            if raw_words
            else 0.0
        )
        unk_rate = unk_tokens / max(1, total_tokens)
        distort_rate = distorted_examples / max(1, n_eval)
        # Combine irreversible word collision rate, <UNK> rate, and distortion proxy
        clp = float(min(1.0, max(word_collision_rate, 0.5 * word_collision_rate + 0.5 * unk_rate + 0.1 * distort_rate)))

    # 6. Unified TIB-Penalty & TAUE
    weight_sum = w["coll"] + w["omr"] + w["cse"] + w["ssr"] + w["stat"]
    tib_penalty = (
        w["coll"] * clp
        + w["omr"] * omr
        + w["cse"] * cse
        + w["ssr"] * ssr
        + w["stat"] * tail_deficit_n
    )
    taue = 1.0 - (tib_penalty / max(weight_sum, 1e-12))
    taue = float(min(max(taue, 0.0), 1.0))

    return {
        "omr": float(omr),
        "ssr": float(ssr),
        "cse": float(cse),
        "esc_n": float(esc_n),
        "tail_deficit_n": float(tail_deficit_n),
        "clp": float(clp),
        "tib_penalty": float(tib_penalty),
        "taue": float(taue),
    }
