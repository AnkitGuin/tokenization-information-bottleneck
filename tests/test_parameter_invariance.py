"""Phase 5 tests: Constant-parameter RankFactorizedEmbedding, zero-truncation, and pad invariance."""

from __future__ import annotations

import pytest
import torch

from src.data.synth_morph_ib import SynthMorphIBGenerator
from src.models.transformer import TIBTransformer
from src.tokenizers import ALL_TOKENIZER_NAMES, PAD_ID, build_tokenizer
from src.training.collator import ZeroTruncationCollator


def test_constant_param_factorized_embedding_invariance() -> None:
    """Verify total model parameter count stays within +-1% across |V| in {261, 1024, 4096, 16384}."""
    target_total = 2_100_000
    vocab_sizes = [261, 1024, 4096, 16384]
    totals = {}

    for v in vocab_sizes:
        model = TIBTransformer(
            vocab_size=v,
            num_classes=4,
            n_layers=4,
            d_model=192,
            n_heads=6,
            dropout=0.1,
            embedding_type="constant_param",
            target_total_params=target_total,
            include_lm_head=False,
        )
        counts = model.param_counts()
        totals[v] = counts["total_params"]
        rel_err = abs(counts["total_params"] - target_total) / target_total
        assert rel_err <= 0.01, (
            f"Vocab {v}: total_params={counts['total_params']} deviates by {rel_err*100:.2f}% "
            f"from target {target_total}"
        )

    # Also verify pairwise spread across all vocab sizes is <= 1%
    spread = (max(totals.values()) - min(totals.values())) / min(totals.values())
    assert spread <= 0.01, f"Total param spread across vocabs is {spread*100:.2f}%: {totals}"


def test_zero_truncation_collator_across_all_tokenizers() -> None:
    """Verify ZeroTruncationCollator reports truncation_count == 0 across all 10 tokenizers."""
    gen = SynthMorphIBGenerator(n_stems=32, n_prefixes=8, n_suffixes=16, lexicon_seed=42)
    examples = gen.sample_examples("long_agree", n_samples=150, seed=42, n_attractors=8)
    texts = [ex.text for ex in examples]
    bnds = [ex.gold_boundaries for ex in examples]
    morphs = [[m.text for m in ex.morphemes] for ex in examples]

    device = torch.device("cpu")
    for tok_name in ALL_TOKENIZER_NAMES:
        tok = build_tokenizer(tok_name, vocab_size=512)
        tok.fit(texts, gold_boundaries_list=bnds, morphemes_list=morphs)
        collator = ZeroTruncationCollator(tok, reference_examples=examples)
        encoded = collator.encode_dataset(examples)
        batch = collator.collate_encoded(encoded[:32], device=device)
        assert collator.num_truncated == 0, f"{tok_name} suffered truncation!"
        assert batch["input_ids"].shape[0] == 32
        assert batch["attention_mask"].dtype == torch.bool


def test_attentive_pooling_padding_invariance() -> None:
    """Verify <PAD> tokens have zero effect on classification logits (Invariant 9)."""
    torch.manual_seed(42)
    model = TIBTransformer(
        vocab_size=300,
        num_classes=4,
        n_layers=2,
        d_model=64,
        n_heads=4,
        dropout=0.0,
        embedding_type="standard",
    )
    model.eval()

    x_short = torch.tensor([[10, 20, 30, 40]], dtype=torch.long)
    mask_short = torch.ones_like(x_short, dtype=torch.bool)

    x_padded = torch.tensor([[10, 20, 30, 40, PAD_ID, PAD_ID, PAD_ID, PAD_ID]], dtype=torch.long)
    mask_padded = torch.tensor([[True, True, True, True, False, False, False, False]], dtype=torch.bool)

    with torch.no_grad():
        logits_short = model(x_short, attention_mask=mask_short, task_mode="cls")
        logits_padded = model(x_padded, attention_mask=mask_padded, task_mode="cls")

    max_diff = float((logits_short - logits_padded).abs().max().item())
    assert max_diff < 1e-5, f"Padding affected classification logits by {max_diff:.2e}"
