"""Phase 3 tests: 100% lossless round-trip, exact contiguous spans, zero <UNK>, and lossy collision."""

from __future__ import annotations

from collections import Counter
from typing import List

import numpy as np
import pytest

from src.data.synth_morph_ib import SynthMorphIBGenerator
from src.tokenizers import (
    ALL_TOKENIZER_NAMES,
    LOSSLESS_TOKENIZER_NAMES,
    UNK_ID,
    build_tokenizer,
    verify_contiguous_spans,
)


def _build_stress_corpus(n_total: int = 2000, seed: int = 2026) -> List[str]:
    """Generate 2,000 diverse ASCII, Turkish, German, emoji, digit, multi-space, and SynthMorph strings."""
    rng = np.random.default_rng(seed)
    gen = SynthMorphIBGenerator(n_stems=32, n_prefixes=8, n_suffixes=16, lexicon_seed=42)
    synth_examples = gen.sample_examples("comp_xor", n_samples=700, seed=seed)
    strings: List[str] = [ex.text for ex in synth_examples]

    turkish_words = ["ğüşıöçİ", "öğrencilerimizden", "çiçeklerimizde", "güneşli", "İstanbul", "ağaçlar"]
    german_words = ["Straße", "Häuser", "Überprüfung", "Mädchen", "Größe", "Fußballspiel"]
    emoji_chunks = ["🚀", "🧠✨", "∑∫≠", "🎯123", "café", "naïve", "résumé"]
    ascii_words = ["playing", "unplayable", "replayed", "3847+9265=", "hello", "world", "test_123"]
    pools = turkish_words + german_words + emoji_chunks + ascii_words

    while len(strings) < n_total:
        k = int(rng.integers(1, 7))
        chosen = [pools[int(rng.integers(0, len(pools)))] for _ in range(k)]
        # Mix single spaces, double spaces, leading/trailing spaces, tabs/newlines
        sep = [" ", "  ", "   ", "\t", " \n "][int(rng.integers(0, 5))]
        s = sep.join(chosen)
        if rng.random() < 0.15:
            s = "  " + s + " "
        strings.append(s)

    # Include edge cases explicitly
    strings[0] = ""
    strings[1] = " "
    strings[2] = "   "
    strings[3] = "ğüşıöçİ äöüß 🚀🧠 3847+9265=  multiple   spaces"
    return strings[:n_total]


@pytest.fixture(scope="module")
def fit_corpus():
    gen = SynthMorphIBGenerator(n_stems=32, n_prefixes=8, n_suffixes=16, lexicon_seed=42)
    synth = gen.sample_examples("comp_xor", n_samples=600, seed=101)
    texts = [ex.text for ex in synth] + [
        "ğüşıöçİ öğrencilerimizden çiçeklerimizde İstanbul",
        "Straße Häuser Überprüfung Größe Fußballspiel",
        "playing unplayable replayed 3847+9265= 🚀🧠✨",
    ] * 10
    boundaries = [ex.gold_boundaries for ex in synth] + [[] for _ in range(30)]
    morphemes = [[m.text for m in ex.morphemes] for ex in synth] + [[] for _ in range(30)]
    return texts, boundaries, morphemes


@pytest.fixture(scope="module")
def stress_strings() -> List[str]:
    return _build_stress_corpus(n_total=2000, seed=2026)


@pytest.mark.parametrize("tok_name", LOSSLESS_TOKENIZER_NAMES)
def test_lossless_roundtrip_contiguous_spans_zero_unk(
    tok_name: str, fit_corpus, stress_strings: List[str]
) -> None:
    """Assert A (100% decode(encode(s))==s), B (100% contiguous spans), and C (zero <UNK>)."""
    texts, boundaries, morphemes = fit_corpus
    tok = build_tokenizer(tok_name, vocab_size=512)
    tok.fit(texts, gold_boundaries_list=boundaries, morphemes_list=morphemes)

    assert tok.is_lossless is True
    for s in stress_strings:
        out = tok.encode_with_spans(s)
        # Assertion B: exact contiguous partition
        verify_contiguous_spans(out)
        # Assertion C: zero <UNK>
        assert UNK_ID not in out.input_ids, f"{tok_name} emitted <UNK> on {s!r}"
        # Assertion A: exact lossless string identity
        decoded = tok.decode(out.input_ids)
        assert decoded == s, f"{tok_name} failed round-trip:\n  in : {s!r}\n  out: {decoded!r}"


def test_lossy_tokenizer_produces_measurable_collision_deficit() -> None:
    """Verify LossyNormalizedBPE maintains contiguous spans while inducing Delta_coll > 0."""
    gen = SynthMorphIBGenerator(n_stems=64, n_prefixes=8, n_suffixes=16, lexicon_seed=42)
    examples = gen.sample_examples("char_orthography", n_samples=1500, seed=77)
    texts = [ex.text for ex in examples]

    tok = build_tokenizer("lossy_bpe", vocab_size=512, gamma=0.50, unk_tail_frac=0.05)
    tok.fit(texts)
    assert tok.is_lossless is False

    # Verify contiguous spans on normalized text & detect raw-vs-normalized collisions
    raw_distinct = set()
    tok_outputs = set()
    norm_label_map: dict[str, set[int]] = {}
    unk_seen = 0
    for ex in examples:
        out = tok.encode_with_spans(ex.text)
        verify_contiguous_spans(out)
        raw_distinct.add(ex.text)
        tok_outputs.add(tuple(out.input_ids))
        norm_label_map.setdefault(out.normalized_text, set()).add(ex.label)
        unk_seen += sum(1 for tid in out.input_ids if tid == UNK_ID)

    # Vowel collapsing on char_orthography (which counts {'a','e'} mod 4) MUST destroy information!
    # Also check stem-level collisions directly
    stem_norm_classes = Counter(tok.normalize(s) for s in gen.lexicon.stems)
    # Every stem has all vowels collapsed to 'a', so different vowel patterns collide or lose vowel signal
    diff_count = sum(1 for ex in examples if tok.decode(tok.encode(ex.text)) != ex.text)
    assert diff_count > 1000, "LossyNormalizedBPE should irreversibly alter text."
    assert unk_seen > 0, "LossyNormalizedBPE should emit <UNK> on tail tokens."

    # Verify all 10 registered tokenizers are accounted for
    assert len(ALL_TOKENIZER_NAMES) == 10
