"""Phase 4 tests: Oracle zero-OMR/CSE, OpaqueBPE OMR margin, and Cognetta counterexample."""

from __future__ import annotations

import pytest

from src.data.synth_morph_ib import SynthMorphIBGenerator
from src.metrics.baseline_intrinsic import compute_baseline_intrinsic_metrics, compute_renyi_efficiency
from src.metrics.tib_intrinsic import compute_tib_intrinsic_metrics
from src.tokenizers import build_tokenizer


@pytest.fixture(scope="module")
def synth_data():
    gen = SynthMorphIBGenerator(n_stems=64, n_prefixes=8, n_suffixes=16, zipf_alpha=1.1, lexicon_seed=42)
    fit_examples = gen.sample_examples("comp_xor", n_samples=2500, seed=10)
    eval_examples = gen.sample_examples("comp_xor", n_samples=1000, seed=20)
    return fit_examples, eval_examples


def test_oracle_achieves_zero_omr_and_zero_cse(synth_data) -> None:
    fit_ex, eval_ex = synth_data
    tok = build_tokenizer("oracle", vocab_size=2048)
    tok.fit(
        [ex.text for ex in fit_ex],
        gold_boundaries_list=[ex.gold_boundaries for ex in fit_ex],
        morphemes_list=[[m.text for m in ex.morphemes] for ex in fit_ex],
    )
    tib = compute_tib_intrinsic_metrics(tok, eval_ex, sample_budget_n=2500)
    assert tib["omr"] == 0.0, f"Expected Oracle OMR == 0.0, got {tib['omr']}"
    assert tib["cse"] == 0.0, f"Expected Oracle CSE == 0.0, got {tib['cse']}"
    assert tib["clp"] == 0.0


def test_opaque_bpe_exceeds_standard_bpe_omr_by_margin(synth_data) -> None:
    fit_ex, eval_ex = synth_data
    fit_texts = [ex.text for ex in fit_ex]
    fit_bnds = [ex.gold_boundaries for ex in fit_ex]

    std_bpe = build_tokenizer("bpe", vocab_size=1024).fit(fit_texts)
    opaque_bpe = build_tokenizer("opaque_bpe", vocab_size=1024).fit(
        fit_texts, gold_boundaries_list=fit_bnds
    )

    tib_std = compute_tib_intrinsic_metrics(std_bpe, eval_ex, sample_budget_n=2500)
    tib_opq = compute_tib_intrinsic_metrics(opaque_bpe, eval_ex, sample_budget_n=2500)

    margin = tib_opq["omr"] - tib_std["omr"]
    assert margin >= 0.25, (
        f"Expected CrossBoundaryOpaqueBPE OMR - StandardBPE OMR >= 0.25, "
        f"got {tib_opq['omr']:.4f} - {tib_std['omr']:.4f} = {margin:.4f}"
    )


def test_cognetta_duplicate_bpe_fools_renyi_but_caught_by_tib(synth_data) -> None:
    """Verify CognettaDuplicateBPE increases Renyi E_2.5 while worsening CSE, ESC_N, and TAUE."""
    fit_ex, eval_ex = synth_data
    fit_texts = [ex.text for ex in fit_ex]

    # Compare CognettaDuplicateBPE against its exact base StandardBPE (and full-size StandardBPE)
    base_vocab = int(round(1024 * 0.6))
    base_bpe = build_tokenizer("bpe", vocab_size=base_vocab).fit(fit_texts)
    dup_bpe = build_tokenizer("cognetta_dup", vocab_size=1024, base_ratio=0.6).fit(fit_texts)

    base_bl = compute_baseline_intrinsic_metrics(base_bpe, eval_ex)
    dup_bl = compute_baseline_intrinsic_metrics(dup_bpe, eval_ex)

    # Use sample_budget_n=1000 where tail starvation from synonym splitting is acute
    base_tib = compute_tib_intrinsic_metrics(base_bpe, eval_ex, sample_budget_n=1000, tau_id=50.0)
    dup_tib = compute_tib_intrinsic_metrics(dup_bpe, eval_ex, sample_budget_n=1000, tau_id=50.0)

    # Cognetta's counterexample: Renyi Efficiency INCREASES!
    assert dup_bl["renyi_efficiency"] > base_bl["renyi_efficiency"], (
        f"Expected CognettaDuplicateBPE Renyi E_2.5 ({dup_bl['renyi_efficiency']:.4f}) > "
        f"base BPE ({base_bl['renyi_efficiency']:.4f})"
    )
    # Yet TIB detects BOTH increased contextual allomorphy (CSE) and worse coverage (ESC_N) -> lower TAUE!
    assert dup_tib["cse"] > base_tib["cse"] + 0.05, (
        f"Expected CognettaDuplicateBPE CSE ({dup_tib['cse']:.4f}) > base CSE ({base_tib['cse']:.4f})"
    )
    assert dup_tib["esc_n"] < base_tib["esc_n"], (
        f"Expected CognettaDuplicateBPE ESC_N ({dup_tib['esc_n']:.4f}) < base ESC_N ({base_tib['esc_n']:.4f})"
    )
    assert dup_tib["taue"] < base_tib["taue"], (
        f"Expected CognettaDuplicateBPE TAUE ({dup_tib['taue']:.4f}) < base TAUE ({base_tib['taue']:.4f})"
    )


def test_renyi_efficiency_edge_cases() -> None:
    """Verify Renyi efficiency handles zero counts and single-token degenerate inputs safely."""
    assert compute_renyi_efficiency({}, alpha=2.5) == 0.0
    assert compute_renyi_efficiency({5: 100}, alpha=2.5) == 0.0
    assert compute_renyi_efficiency({5: 100, 6: 0, 7: 0}, alpha=2.5) == 0.0
    # Uniform over 4 tokens must give exact efficiency 1.0
    eff = compute_renyi_efficiency({5: 25, 6: 25, 7: 25, 8: 25, 9: 0}, alpha=2.5)
    assert abs(eff - 1.0) < 1e-9
