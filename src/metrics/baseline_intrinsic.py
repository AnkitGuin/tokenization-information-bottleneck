"""Baseline intrinsic tokenizer metrics: Fertility, Compression Ratio, Renyi Efficiency, MorphScore / Boundary F1."""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, List, Optional, Sequence

from src.data.schema import DataExample
from src.tokenizers.base import BaseTokenizer, TokenizerOutput


def compute_renyi_efficiency(token_counts: Counter[int] | Dict[int, int], alpha: float = 2.5) -> float:
    """Compute Zouhar et al. (ACL 2023) Renyi Efficiency E_alpha(T) in [0, 1].

    E_alpha(T) = H_alpha(p) / log2(|V_used|), filtering strictly to tokens with count > 0.
    Guards |V_used| <= 1 -> 0.0 and handles alpha == 1.0 (Shannon efficiency).
    """
    pos_counts = [c for c in token_counts.values() if c > 0]
    n_used = len(pos_counts)
    if n_used <= 1:
        return 0.0
    total = float(sum(pos_counts))
    if total <= 0.0:
        return 0.0

    probs = [c / total for c in pos_counts]
    denom = math.log2(n_used)
    if denom <= 0.0:
        return 0.0

    if abs(alpha - 1.0) < 1e-9:
        h = -sum(p * math.log2(max(p, 1e-12)) for p in probs)
    else:
        sum_p_alpha = sum(p ** alpha for p in probs)
        h = (1.0 / (1.0 - alpha)) * math.log2(max(sum_p_alpha, 1e-300))

    eff = h / denom
    return float(min(max(eff, 0.0), 1.0))


def compute_baseline_intrinsic_metrics(
    tokenizer: BaseTokenizer,
    examples: Sequence[DataExample],
    encoded_outputs: Optional[Sequence[TokenizerOutput]] = None,
    renyi_alpha: float = 2.5,
) -> Dict[str, float]:
    """Compute Fertility, Compression Ratio, Renyi Efficiency (alpha=2.5), and Boundary F1 / MorphScore."""
    total_tokens = 0
    total_words = 0
    total_bytes = 0
    token_counts: Counter[int] = Counter()

    tp = 0
    fp = 0
    fn = 0
    gold_total = 0

    for idx, ex in enumerate(examples):
        out = (
            encoded_outputs[idx]
            if encoded_outputs is not None
            else tokenizer.encode_with_spans(ex.text, gold_boundaries=ex.gold_boundaries)
        )
        ids = out.input_ids
        total_tokens += len(ids)
        total_words += max(1, len(ex.text.split()))
        total_bytes += len(ex.text.encode("utf-8"))
        token_counts.update(ids)

        # Boundary F1 / MorphScore (evaluated on internal boundaries of normalized text)
        if ex.gold_boundaries and len(out.normalized_text) == len(ex.text):
            gold_set = set(ex.gold_boundaries)
            pred_set = {
                sp.end_char
                for sp in out.spans[:-1]
                if 0 < sp.end_char < len(out.normalized_text)
            }
            # Filter predicted boundaries that fall right after a space (non-word-end space boundary)
            # so GPT-2 and space-separated tokenizers are compared fairly on intra-word/word-end boundaries
            pred_filtered = {
                b for b in pred_set if b > 0 and not out.normalized_text[b - 1].isspace()
            }
            matched = len(gold_set & pred_filtered)
            tp += matched
            fp += len(pred_filtered - gold_set)
            fn += len(gold_set - pred_filtered)
            gold_total += len(gold_set)

    fertility = total_tokens / max(1, total_words)
    compression_ratio = total_bytes / max(1, total_tokens)
    renyi_eff = compute_renyi_efficiency(token_counts, alpha=renyi_alpha)
    shannon_eff = compute_renyi_efficiency(token_counts, alpha=1.0)

    precision = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / max(1, tp + fn) if gold_total > 0 else 0.0
    boundary_f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "fertility": float(fertility),
        "compression_ratio": float(compression_ratio),
        "renyi_efficiency": float(renyi_eff),
        "shannon_efficiency": float(shannon_eff),
        "boundary_precision": float(precision),
        "boundary_recall": float(recall),
        "boundary_f1": float(boundary_f1),
        "morph_score": float(recall),  # Arnett & Bergen MorphScore tracks gold morpheme boundary recall
        "vocab_used": float(len(token_counts)),
        "mean_seq_len": float(total_tokens / max(1, len(examples))),
    }
