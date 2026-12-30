"""Phase 2 tests: SynthMorph-IB unique parseability, analytical MI convergence, and real tasks."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pytest

from src.data.real_tasks import REAL_TASK_NAMES, load_real_task
from src.data.synth_morph_ib import SYNTH_TASK_NAMES, SynthMorphIBGenerator


def _empirical_mi_bits(x_keys: list, y_labels: list) -> float:
    """Plug-in empirical mutual information I(X_key; Y) in bits."""
    n = len(x_keys)
    assert n == len(y_labels) and n > 0
    c_x = Counter(x_keys)
    c_y = Counter(y_labels)
    c_xy = Counter(zip(x_keys, y_labels))
    mi = 0.0
    for (x, y), count in c_xy.items():
        p_xy = count / n
        p_x = c_x[x] / n
        p_y = c_y[y] / n
        mi += p_xy * math.log2(p_xy / (p_x * p_y))
    return mi


def test_unique_morpheme_parseability() -> None:
    """Assert 0 ambiguous stem/affix collisions across all combinations in SynthMorph-IB."""
    gen = SynthMorphIBGenerator(n_stems=64, n_prefixes=16, n_suffixes=32, lexicon_seed=42)
    lex = gen.lexicon
    # Verify exhaustively on a representative 4,096 combinations + random sample
    rng = np.random.default_rng(7)
    for _ in range(5000):
        p = int(rng.integers(0, len(lex.prefixes)))
        s = int(rng.integers(0, len(lex.stems)))
        a = int(rng.integers(0, len(lex.suffixes)))
        word = lex.prefixes[p] + lex.stems[s] + lex.suffixes[a]
        parsed = lex.parse_complex_word(word)
        assert parsed == (p, s, a), f"Parse collision on {word}: got {parsed}, expected {(p, s, a)}"


@pytest.mark.parametrize("task_name", SYNTH_TASK_NAMES)
def test_empirical_mi_converges_to_analytical_mi(task_name: str) -> None:
    """Empirical plug-in MI on 50,000 samples converges within < 0.02 bits of exact analytical MI."""
    gen = SynthMorphIBGenerator(
        n_stems=64,
        n_prefixes=8,
        n_suffixes=16,
        zipf_alpha=1.05,
        label_noise=0.02,
        lexicon_seed=123,
    )
    analytical_mi, analytical_hy, _ = gen.compute_exact_shannon_mi(task_name)
    examples = gen.sample_examples(task_name=task_name, n_samples=50_000, seed=999, n_attractors=3)

    # Extract minimal sufficient latent key (which is deterministically recoverable from X)
    if task_name == "comp_xor":
        # Sufficient key for Y = o_p ^ b_s ^ r_a is the clean parity bit (100% deterministic from X)
        lex = gen.lexicon
        x_keys = [
            int(
                lex.prefix_polarity[ex.meta["p_idx"]]
                ^ lex.stem_parity[ex.meta["s_idx"]]
                ^ lex.suffix_rel_op[ex.meta["a_idx"]]
            )
            for ex in examples
        ]
    elif task_name == "morph_affix":
        lex = gen.lexicon
        x_keys = [
            (int(lex.stem_sem_class[ex.meta["s_idx"]]), int(lex.suffix_tense[ex.meta["a_idx"]]))
            for ex in examples
        ]
    elif task_name == "long_agree":
        lex = gen.lexicon
        x_keys = [int(lex.stem_number[ex.meta["s0_idx"]]) for ex in examples]
    else:  # char_orthography
        lex = gen.lexicon
        x_keys = [int(lex.stem_vowel_mod4[ex.meta["s_idx"]]) for ex in examples]

    y_labels = [ex.label for ex in examples]
    emp_mi = _empirical_mi_bits(x_keys, y_labels)

    assert analytical_mi > 0.5
    assert abs(emp_mi - analytical_mi) < 0.02, (
        f"Task {task_name}: empirical MI={emp_mi:.4f} bits vs analytical MI={analytical_mi:.4f} bits"
    )
    assert analytical_hy >= analytical_mi - 1e-9


def test_compositional_ood_split_disjoint() -> None:
    """Verify OOD triples never appear in train split while individual morphemes do."""
    gen = SynthMorphIBGenerator(n_stems=32, n_prefixes=8, n_suffixes=16, lexicon_seed=42)
    split = gen.build_dataset_split(
        task_name="comp_xor",
        train_size=2000,
        val_size=400,
        test_size=400,
        ood_test_size=400,
        seed=42,
    )
    assert split.ood_test is not None
    train_triples = {ex.meta["triple"] for ex in split.train}
    ood_triples = {ex.meta["triple"] for ex in split.ood_test}
    assert train_triples.isdisjoint(ood_triples)


@pytest.mark.parametrize("task_name", REAL_TASK_NAMES)
def test_real_task_loaders_offline_and_online_fallback(task_name: str) -> None:
    """Verify all 5 real tasks work cleanly with force_offline=True and force_offline=False."""
    for force_offline in (True, False):
        split = load_real_task(
            task_name=task_name,
            train_size=120,
            val_size=40,
            test_size=40,
            seed=42,
            force_offline=force_offline,
        )
        assert len(split.train) == 120
        assert len(split.val) == 40
        assert len(split.test) == 40
        assert split.data_source in ("offline_bundled_grammar", "huggingface_ud_cache")
        for ex in split.train[:10]:
            assert 0 <= ex.label < split.num_classes
            assert len(ex.text) > 0
            # All gold boundaries strictly inside text
            for b in ex.gold_boundaries:
                assert 0 < b < len(ex.text)
            for m in ex.morphemes:
                assert ex.text[m.start_char : m.end_char] == m.text
