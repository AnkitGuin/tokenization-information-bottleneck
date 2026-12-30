"""SynthMorph-IB: Controlled morphological world with exact analytical Shannon MI."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src.data.schema import DataExample, DatasetSplit, MorphemeSpan


SYNTH_TASK_NAMES = ("comp_xor", "morph_affix", "long_agree", "char_orthography")
ALPHABET = "abcdefghijklmnopqrstuvwxyz"


def _binary_entropy_bits(p: float) -> float:
    p = min(max(p, 0.0), 1.0)
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _entropy_bits(probs: np.ndarray) -> float:
    p = probs[probs > 0.0]
    return float(-np.sum(p * np.log2(p)))


def _edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _zipf_probs(n: int, alpha: float) -> np.ndarray:
    ranks = np.arange(1, n + 1, dtype=np.float64)
    weights = np.power(ranks, -alpha) if alpha > 0.0 else np.ones(n, dtype=np.float64)
    return weights / weights.sum()


@dataclass
class SynthLexicon:
    """Uniquely parseable synthetic morpheme lexicon with latent semantic/syntactic features."""

    stems: List[str]
    prefixes: List[str]
    suffixes: List[str]
    stem_probs: np.ndarray
    prefix_probs: np.ndarray
    suffix_probs: np.ndarray
    # Latent properties
    stem_sem_class: np.ndarray  # int in {0..7}
    stem_parity: np.ndarray  # int in {0, 1}
    stem_number: np.ndarray  # int in {0 (SG), 1 (PL)}
    stem_vowel_mod4: np.ndarray  # int in {0..3}
    prefix_polarity: np.ndarray  # int in {0, 1}
    suffix_tense: np.ndarray  # int in {0..3}
    suffix_rel_op: np.ndarray  # int in {0, 1}
    # Fast lookup
    prefix_to_idx: Dict[str, int]
    stem_to_idx: Dict[str, int]
    suffix_to_idx: Dict[str, int]
    # Auxiliary context lexicon for multi-word sentences & agreement cues
    context_words: List[str]
    verb_cues: List[str]
    subj_case_suffixes: Tuple[str, str]  # distinct marker for subject word in long_agree
    attr_case_suffixes: Tuple[str, str]  # distinct marker for attractor words in long_agree

    def parse_complex_word(self, word: str) -> Tuple[int, int, int]:
        """Uniquely parse word = prefix + stem + suffix into (p_idx, s_idx, a_idx)."""
        matched_p: Optional[int] = None
        for p_idx, p in enumerate(self.prefixes):
            if word.startswith(p):
                if matched_p is not None:
                    raise ValueError(f"Ambiguous prefix parse for '{word}'")
                matched_p = p_idx
        if matched_p is None:
            raise ValueError(f"No prefix matched for '{word}'")

        matched_a: Optional[int] = None
        for a_idx, a in enumerate(self.suffixes):
            if word.endswith(a):
                if matched_a is not None:
                    raise ValueError(f"Ambiguous suffix parse for '{word}'")
                matched_a = a_idx
        if matched_a is None:
            raise ValueError(f"No suffix matched for '{word}'")

        p_str = self.prefixes[matched_p]
        a_str = self.suffixes[matched_a]
        stem_str = word[len(p_str) : len(word) - len(a_str)]
        if stem_str not in self.stem_to_idx:
            raise ValueError(f"Unknown stem '{stem_str}' parsed from '{word}'")
        return matched_p, self.stem_to_idx[stem_str], matched_a


class SynthMorphIBGenerator:
    """Probabilistic generator for SynthMorph-IB with exact analytical Shannon MI."""

    def __init__(
        self,
        n_stems: int = 128,
        n_prefixes: int = 16,
        n_suffixes: int = 32,
        zipf_alpha: float = 1.1,
        label_noise: float = 0.02,
        lexicon_seed: int = 12345,
    ) -> None:
        self.n_stems = int(n_stems)
        self.n_prefixes = int(n_prefixes)
        self.n_suffixes = int(n_suffixes)
        self.zipf_alpha = float(zipf_alpha)
        self.label_noise = float(label_noise)
        self.lexicon_seed = int(lexicon_seed)
        self.lexicon = self._build_lexicon(lexicon_seed)

    def _sample_random_str(self, rng: np.random.Generator, min_len: int, max_len: int) -> str:
        length = int(rng.integers(min_len, max_len + 1))
        idx = rng.integers(0, len(ALPHABET), size=length)
        return "".join(ALPHABET[i] for i in idx)

    def _build_lexicon(self, seed: int) -> SynthLexicon:
        rng = np.random.default_rng(seed)

        # 1. Prefix-free prefixes (len 2..4) -> guarantees unique left-parse
        prefixes: List[str] = []
        attempts = 0
        while len(prefixes) < self.n_prefixes:
            attempts += 1
            if attempts > 100_000:
                raise RuntimeError("Failed to sample prefix-free prefixes.")
            cand = self._sample_random_str(rng, 2, 4)
            if any(cand.startswith(p) or p.startswith(cand) for p in prefixes):
                continue
            prefixes.append(cand)

        # 2. Suffix-free suffixes (len 2..5) -> guarantees unique right-parse
        suffixes: List[str] = []
        attempts = 0
        while len(suffixes) < self.n_suffixes:
            attempts += 1
            if attempts > 100_000:
                raise RuntimeError("Failed to sample suffix-free suffixes.")
            cand = self._sample_random_str(rng, 2, 5)
            if any(cand.endswith(s) or s.endswith(cand) for s in suffixes):
                continue
            suffixes.append(cand)

        # 3. Stems (len 4..7) with min pairwise edit distance >= 2 and balanced vowel mod 4
        stems: List[str] = []
        stem_set: Set[str] = set()
        # Reserve a small disjoint set of context words / cues
        attempts = 0
        while len(stems) < self.n_stems:
            attempts += 1
            if attempts > 500_000:
                raise RuntimeError("Failed to sample stems with min edit distance >= 2.")
            cand = self._sample_random_str(rng, 4, 7)
            if cand in stem_set:
                continue
            # Ensure target vowel count mod 4 is well-represented across classes {0,1,2,3}
            desired_bucket = len(stems) % 4
            v_count = sum(1 for ch in cand if ch in ("a", "e"))
            if v_count % 4 != desired_bucket and attempts < 200_000:
                continue
            if any(_edit_distance(cand, existing) < 2 for existing in stems):
                continue
            stems.append(cand)
            stem_set.add(cand)

        # Auxiliary context words that never collide with complex words (pref+stem+suff)
        # Complex words always have length >= 2 + 4 + 2 = 8; keep context words distinct
        # and avoid starting with any prefix & ending with any suffix simultaneously.
        context_words: List[str] = []
        ctx_set: Set[str] = set()
        while len(context_words) < 48:
            cand = self._sample_random_str(rng, 3, 5)
            if cand in ctx_set or cand in stem_set:
                continue
            if any(cand.startswith(p) for p in prefixes) or any(cand.endswith(s) for s in suffixes):
                continue
            context_words.append(cand)
            ctx_set.add(cand)

        verb_cues = ["vrb", "act", "run", "mov"]
        subj_case_suffixes = ("nq", "zq")
        attr_case_suffixes = ("xk", "wk")

        # Zipfian probabilities
        stem_probs = _zipf_probs(self.n_stems, self.zipf_alpha)
        prefix_probs = _zipf_probs(self.n_prefixes, self.zipf_alpha)
        suffix_probs = _zipf_probs(self.n_suffixes, self.zipf_alpha)

        # Latent semantic/syntactic properties balanced across Zipf ranks
        # Using rank-interleaved assignments keeps class marginals close to uniform even at high alpha.
        stem_sem_class = np.array([i % 8 for i in range(self.n_stems)], dtype=np.int64)
        # Swap pairs deterministically with RNG so parity/number aren't trivially correlated with rank
        stem_parity = np.zeros(self.n_stems, dtype=np.int64)
        stem_number = np.zeros(self.n_stems, dtype=np.int64)
        for pair_idx in range(0, self.n_stems, 2):
            flip = int(rng.integers(0, 2))
            stem_parity[pair_idx] = flip
            if pair_idx + 1 < self.n_stems:
                stem_parity[pair_idx + 1] = 1 - flip
            flip_n = int(rng.integers(0, 2))
            stem_number[pair_idx] = flip_n
            if pair_idx + 1 < self.n_stems:
                stem_number[pair_idx + 1] = 1 - flip_n

        stem_vowel_mod4 = np.array(
            [sum(1 for ch in s if ch in ("a", "e")) % 4 for s in stems], dtype=np.int64
        )

        # Linguistic negation/reversal operators occur on ~1/3 of prefixes & suffixes
        # (e.g., un-/dis-/mis-), while stem polarity b_s remains balanced 50/50.
        # This keeps exact P(Y=1)=0.5 and I(X;Y)=1-h2(eps) while avoiding the
        # degenerate zero-gradient 3-way balanced parity saddle for SGD/Adam.
        prefix_polarity = np.array([1 if (i % 3 == 1) else 0 for i in range(self.n_prefixes)], dtype=np.int64)

        suffix_tense = np.array([i % 4 for i in range(self.n_suffixes)], dtype=np.int64)
        suffix_rel_op = np.array([1 if (i % 3 == 1) else 0 for i in range(self.n_suffixes)], dtype=np.int64)

        return SynthLexicon(
            stems=stems,
            prefixes=prefixes,
            suffixes=suffixes,
            stem_probs=stem_probs,
            prefix_probs=prefix_probs,
            suffix_probs=suffix_probs,
            stem_sem_class=stem_sem_class,
            stem_parity=stem_parity,
            stem_number=stem_number,
            stem_vowel_mod4=stem_vowel_mod4,
            prefix_polarity=prefix_polarity,
            suffix_tense=suffix_tense,
            suffix_rel_op=suffix_rel_op,
            prefix_to_idx={p: i for i, p in enumerate(prefixes)},
            stem_to_idx={s: i for i, s in enumerate(stems)},
            suffix_to_idx={a: i for i, a in enumerate(suffixes)},
            context_words=context_words,
            verb_cues=verb_cues,
            subj_case_suffixes=subj_case_suffixes,
            attr_case_suffixes=attr_case_suffixes,
        )

    def task_num_classes(self, task_name: str) -> int:
        if task_name in ("comp_xor", "long_agree"):
            return 2
        if task_name == "morph_affix":
            return 32
        if task_name == "char_orthography":
            return 4
        raise ValueError(f"Unknown SynthMorph-IB task: {task_name}")

    def compute_exact_shannon_mi(
        self, task_name: str, label_noise: Optional[float] = None
    ) -> Tuple[float, float, float]:
        """Return exact analytical (I(X; Y), H(Y), H(Y|X)) in bits.

        Because every generated word is 100% uniquely parseable into its latent morphemes,
        H(morphemes | X) = 0, so H(Y | X) = H(Y | morphemes) is known in closed form.
        """
        lex = self.lexicon
        if task_name == "comp_xor":
            eps = self.label_noise if label_noise is None else float(label_noise)
            p_o1 = float(lex.prefix_probs[lex.prefix_polarity == 1].sum())
            p_b1 = float(lex.stem_probs[lex.stem_parity == 1].sum())
            p_r1 = float(lex.suffix_probs[lex.suffix_rel_op == 1].sum())
            # Exact XOR marginal for three independent Bernoulli random variables
            p_clean_1 = 0.5 * (1.0 - (1.0 - 2.0 * p_o1) * (1.0 - 2.0 * p_b1) * (1.0 - 2.0 * p_r1))
            p_y1 = p_clean_1 * (1.0 - eps) + (1.0 - p_clean_1) * eps
            h_y = _binary_entropy_bits(p_y1)
            h_y_given_x = _binary_entropy_bits(eps)
            return h_y - h_y_given_x, h_y, h_y_given_x

        if task_name == "morph_affix":
            eps = 0.0 if label_noise is None else float(label_noise)
            p_c = np.array(
                [lex.stem_probs[lex.stem_sem_class == c].sum() for c in range(8)], dtype=np.float64
            )
            p_t = np.array(
                [lex.suffix_probs[lex.suffix_tense == t].sum() for t in range(4)], dtype=np.float64
            )
            p_clean = np.outer(p_c, p_t).reshape(-1)  # 32 classes
            if eps > 0.0:
                p_noisy = (1.0 - eps) * p_clean + (eps / 31.0) * (1.0 - p_clean)
                h_y_given_x = _binary_entropy_bits(eps) + eps * math.log2(31.0)
            else:
                p_noisy = p_clean
                h_y_given_x = 0.0
            h_y = _entropy_bits(p_noisy)
            return h_y - h_y_given_x, h_y, h_y_given_x

        if task_name == "long_agree":
            eps = 0.0 if label_noise is None else float(label_noise)
            p_sg = float(lex.stem_probs[lex.stem_number == 0].sum())
            p_pl = 1.0 - p_sg
            p_y1 = p_pl * (1.0 - eps) + p_sg * eps
            h_y = _binary_entropy_bits(p_y1)
            h_y_given_x = _binary_entropy_bits(eps)
            return h_y - h_y_given_x, h_y, h_y_given_x

        if task_name == "char_orthography":
            eps = 0.0 if label_noise is None else float(label_noise)
            p_clean = np.array(
                [lex.stem_probs[lex.stem_vowel_mod4 == v].sum() for v in range(4)],
                dtype=np.float64,
            )
            if eps > 0.0:
                p_noisy = (1.0 - eps) * p_clean + (eps / 3.0) * (1.0 - p_clean)
                h_y_given_x = _binary_entropy_bits(eps) + eps * math.log2(3.0)
            else:
                p_noisy = p_clean
                h_y_given_x = 0.0
            h_y = _entropy_bits(p_noisy)
            return h_y - h_y_given_x, h_y, h_y_given_x

        raise ValueError(f"Unknown SynthMorph-IB task: {task_name}")

    def _assemble_sentence(
        self,
        words_with_parts: Sequence[List[Tuple[str, str]]],
    ) -> Tuple[str, List[int], List[MorphemeSpan]]:
        """Build raw sentence text, gold boundaries, and morpheme spans.

        Gold boundaries B*(x) contain:
        - Every intra-word morpheme boundary (between prefix/stem/suffix)
        - Every word-end boundary (immediately after a word, before the following space)
        This convention ensures clean GPT-2 leading-space tokens (" pref") and space-split
        oracle tokens both achieve OMR = 0, while any cross-morpheme or cross-word merge
        strictly straddles a boundary in B*(x).
        """
        parts: List[str] = []
        boundaries: List[int] = []
        morphemes: List[MorphemeSpan] = []
        cursor = 0

        for w_idx, w_parts in enumerate(words_with_parts):
            if w_idx > 0:
                parts.append(" ")
                cursor += 1
            for m_idx, (m_str, m_kind) in enumerate(w_parts):
                start = cursor
                end = cursor + len(m_str)
                parts.append(m_str)
                morphemes.append(MorphemeSpan(text=m_str, start_char=start, end_char=end, kind=m_kind))
                cursor = end
                if m_idx < len(w_parts) - 1:
                    boundaries.append(cursor)
            if w_idx < len(words_with_parts) - 1:
                boundaries.append(cursor)

        text = "".join(parts)
        return text, sorted(set(boundaries)), morphemes

    def _make_standard_example(
        self,
        rng: np.random.Generator,
        task_name: str,
        p_idx: int,
        s_idx: int,
        a_idx: int,
        label_noise: Optional[float] = None,
        n_context_range: Tuple[int, int] = (2, 5),
    ) -> DataExample:
        lex = self.lexicon
        n_ctx = int(rng.integers(n_context_range[0], n_context_range[1] + 1))
        target_pos = int(rng.integers(0, n_ctx + 1))

        words_with_parts: List[List[Tuple[str, str]]] = []
        for pos in range(n_ctx + 1):
            if pos == target_pos:
                words_with_parts.append(
                    [
                        (lex.prefixes[p_idx], "prefix"),
                        (lex.stems[s_idx], "stem"),
                        (lex.suffixes[a_idx], "suffix"),
                    ]
                )
            else:
                cw = lex.context_words[int(rng.integers(0, len(lex.context_words)))]
                words_with_parts.append([(cw, "word")])

        text, boundaries, morphemes = self._assemble_sentence(words_with_parts)

        if task_name == "comp_xor":
            eps = self.label_noise if label_noise is None else float(label_noise)
            y = int(
                lex.prefix_polarity[p_idx] ^ lex.stem_parity[s_idx] ^ lex.suffix_rel_op[a_idx]
            )
            if eps > 0.0 and rng.random() < eps:
                y = 1 - y
        elif task_name == "morph_affix":
            eps = 0.0 if label_noise is None else float(label_noise)
            y = int(4 * lex.stem_sem_class[s_idx] + lex.suffix_tense[a_idx])
            if eps > 0.0 and rng.random() < eps:
                offset = int(rng.integers(1, 32))
                y = (y + offset) % 32
        elif task_name == "char_orthography":
            eps = 0.0 if label_noise is None else float(label_noise)
            y = int(lex.stem_vowel_mod4[s_idx])
            if eps > 0.0 and rng.random() < eps:
                offset = int(rng.integers(1, 4))
                y = (y + offset) % 4
        else:
            raise ValueError(f"Unsupported standard task: {task_name}")

        return DataExample(
            text=text,
            label=y,
            task_name=task_name,
            gold_boundaries=boundaries,
            morphemes=morphemes,
            meta={
                "p_idx": int(p_idx),
                "s_idx": int(s_idx),
                "a_idx": int(a_idx),
                "triple": (int(p_idx), int(s_idx), int(a_idx)),
            },
        )

    def _make_long_agree_example(
        self,
        rng: np.random.Generator,
        n_attractors: int,
        label_noise: Optional[float] = None,
    ) -> DataExample:
        lex = self.lexicon
        eps = 0.0 if label_noise is None else float(label_noise)

        s0_idx = int(rng.choice(self.n_stems, p=lex.stem_probs))
        p0_idx = int(rng.choice(self.n_prefixes, p=lex.prefix_probs))
        n0 = int(lex.stem_number[s0_idx])

        # Pools of opposite-number attractor stems weighted by Zipf probs
        opp_indices = np.where(lex.stem_number != n0)[0]
        opp_probs = lex.stem_probs[opp_indices]
        opp_probs = opp_probs / opp_probs.sum()

        words_with_parts: List[List[Tuple[str, str]]] = [
            [
                (lex.prefixes[p0_idx], "prefix"),
                (lex.stems[s0_idx], "stem"),
                (lex.subj_case_suffixes[int(rng.integers(0, 2))], "suffix"),
            ]
        ]

        for _ in range(n_attractors):
            att_p = int(rng.choice(self.n_prefixes, p=lex.prefix_probs))
            att_s = int(rng.choice(opp_indices, p=opp_probs))
            att_a = lex.attr_case_suffixes[int(rng.integers(0, 2))]
            words_with_parts.append(
                [
                    (lex.prefixes[att_p], "prefix"),
                    (lex.stems[att_s], "stem"),
                    (att_a, "suffix"),
                ]
            )

        verb_cue = lex.verb_cues[int(rng.integers(0, len(lex.verb_cues)))]
        words_with_parts.append([(verb_cue, "word")])

        text, boundaries, morphemes = self._assemble_sentence(words_with_parts)
        y = n0
        if eps > 0.0 and rng.random() < eps:
            y = 1 - y

        return DataExample(
            text=text,
            label=y,
            task_name="long_agree",
            gold_boundaries=boundaries,
            morphemes=morphemes,
            meta={"s0_idx": s0_idx, "n_attractors": int(n_attractors)},
        )

    def sample_examples(
        self,
        task_name: str,
        n_samples: int,
        seed: int,
        n_attractors: int = 4,
        label_noise: Optional[float] = None,
        forbidden_triples: Optional[Set[Tuple[int, int, int]]] = None,
        allowed_triples: Optional[Set[Tuple[int, int, int]]] = None,
    ) -> List[DataExample]:
        """Generate n_samples i.i.d. examples for the requested task."""
        rng = np.random.default_rng(seed)
        lex = self.lexicon
        examples: List[DataExample] = []

        if task_name == "long_agree":
            # Vectorize all weighted draws upfront for fast generation
            s0_arr = rng.choice(self.n_stems, size=n_samples, p=lex.stem_probs)
            p0_arr = rng.choice(self.n_prefixes, size=n_samples, p=lex.prefix_probs)
            subj_case_arr = rng.integers(0, 2, size=n_samples)
            verb_arr = rng.integers(0, len(lex.verb_cues), size=n_samples)

            sg_indices = np.where(lex.stem_number == 0)[0]
            sg_probs = lex.stem_probs[sg_indices]
            sg_probs = sg_probs / sg_probs.sum()
            pl_indices = np.where(lex.stem_number == 1)[0]
            pl_probs = lex.stem_probs[pl_indices]
            pl_probs = pl_probs / pl_probs.sum()

            att_p_mat = rng.choice(self.n_prefixes, size=(n_samples, n_attractors), p=lex.prefix_probs)
            att_sg_mat = rng.choice(sg_indices, size=(n_samples, n_attractors), p=sg_probs)
            att_pl_mat = rng.choice(pl_indices, size=(n_samples, n_attractors), p=pl_probs)
            att_case_mat = rng.integers(0, 2, size=(n_samples, n_attractors))
            eps = 0.0 if label_noise is None else float(label_noise)
            flip_arr = rng.random(size=n_samples) < eps if eps > 0.0 else None

            for i in range(n_samples):
                s0_idx = int(s0_arr[i])
                p0_idx = int(p0_arr[i])
                n0 = int(lex.stem_number[s0_idx])
                opp_row = att_pl_mat[i] if n0 == 0 else att_sg_mat[i]

                words_with_parts: List[List[Tuple[str, str]]] = [
                    [
                        (lex.prefixes[p0_idx], "prefix"),
                        (lex.stems[s0_idx], "stem"),
                        (lex.subj_case_suffixes[int(subj_case_arr[i])], "suffix"),
                    ]
                ]
                for d_i in range(n_attractors):
                    words_with_parts.append(
                        [
                            (lex.prefixes[int(att_p_mat[i, d_i])], "prefix"),
                            (lex.stems[int(opp_row[d_i])], "stem"),
                            (lex.attr_case_suffixes[int(att_case_mat[i, d_i])], "suffix"),
                        ]
                    )
                words_with_parts.append([(lex.verb_cues[int(verb_arr[i])], "word")])
                text, boundaries, morphemes = self._assemble_sentence(words_with_parts)
                y = (1 - n0) if (flip_arr is not None and flip_arr[i]) else n0
                examples.append(
                    DataExample(
                        text=text,
                        label=y,
                        task_name="long_agree",
                        gold_boundaries=boundaries,
                        morphemes=morphemes,
                        meta={"s0_idx": s0_idx, "n_attractors": int(n_attractors)},
                    )
                )
            return examples

        if allowed_triples is not None:
            # Sample from allowed_triples proportional to exact product distribution P(p)P(s)P(a)
            triple_list = sorted(allowed_triples)
            weights = np.array(
                [
                    lex.prefix_probs[p] * lex.stem_probs[s] * lex.suffix_probs[a]
                    for (p, s, a) in triple_list
                ],
                dtype=np.float64,
            )
            weights = weights / weights.sum()
            chosen = rng.choice(len(triple_list), size=n_samples, p=weights)
            for idx in chosen:
                p_idx, s_idx, a_idx = triple_list[int(idx)]
                examples.append(
                    self._make_standard_example(rng, task_name, p_idx, s_idx, a_idx, label_noise=label_noise)
                )
            return examples

        # Standard i.i.d. sampling with optional rejection of forbidden_triples (for OOD split)
        batch_chunk = max(n_samples, 256)
        while len(examples) < n_samples:
            p_arr = rng.choice(self.n_prefixes, size=batch_chunk, p=lex.prefix_probs)
            s_arr = rng.choice(self.n_stems, size=batch_chunk, p=lex.stem_probs)
            a_arr = rng.choice(self.n_suffixes, size=batch_chunk, p=lex.suffix_probs)
            for p_idx, s_idx, a_idx in zip(p_arr, s_arr, a_arr):
                t = (int(p_idx), int(s_idx), int(a_idx))
                if forbidden_triples is not None and t in forbidden_triples:
                    continue
                examples.append(
                    self._make_standard_example(rng, task_name, t[0], t[1], t[2], label_noise=label_noise)
                )
                if len(examples) >= n_samples:
                    break
        return examples

    def build_dataset_split(
        self,
        task_name: str,
        train_size: int,
        val_size: int = 2000,
        test_size: int = 2000,
        ood_test_size: int = 2000,
        seed: int = 42,
        n_attractors: int = 4,
        label_noise: Optional[float] = None,
    ) -> DatasetSplit:
        """Build train / val / iid_test / compositional_ood_test splits."""
        mi_bits, h_y_bits, h_y_given_x_bits = self.compute_exact_shannon_mi(
            task_name, label_noise=label_noise
        )

        # Deterministic compositional OOD partition of triples for comp_xor / morph_affix:
        # Hold out 20% of (p, s, a) triples so EVERY individual prefix, stem, and suffix
        # appears frequently in train, while held-out combinations are strictly unseen!
        ood_examples: Optional[List[DataExample]] = None
        forbidden_for_train: Optional[Set[Tuple[int, int, int]]] = None

        if task_name in ("comp_xor", "morph_affix") and ood_test_size > 0:
            ood_triples: Set[Tuple[int, int, int]] = set()
            for p in range(self.n_prefixes):
                for s in range(self.n_stems):
                    for a in range(self.n_suffixes):
                        # Deterministic hash holdout (~20%) ensuring all individual morphemes remain well-covered
                        if ((p * 31 + s * 17 + a * 13) % 5) == 0:
                            ood_triples.add((p, s, a))
            forbidden_for_train = ood_triples
            ood_examples = self.sample_examples(
                task_name=task_name,
                n_samples=ood_test_size,
                seed=seed + 300_000,
                n_attractors=n_attractors,
                label_noise=label_noise,
                allowed_triples=ood_triples,
            )

        train = self.sample_examples(
            task_name=task_name,
            n_samples=train_size,
            seed=seed + 10_000,
            n_attractors=n_attractors,
            label_noise=label_noise,
            forbidden_triples=forbidden_for_train,
        )
        val = self.sample_examples(
            task_name=task_name,
            n_samples=val_size,
            seed=seed + 100_000,
            n_attractors=n_attractors,
            label_noise=label_noise,
            forbidden_triples=forbidden_for_train,
        )
        test = self.sample_examples(
            task_name=task_name,
            n_samples=test_size,
            seed=seed + 200_000,
            n_attractors=n_attractors,
            label_noise=label_noise,
            forbidden_triples=forbidden_for_train,
        )

        return DatasetSplit(
            task_name=task_name,
            num_classes=self.task_num_classes(task_name),
            train=train,
            val=val,
            test=test,
            ood_test=ood_examples,
            analytical_shannon_mi_bits=mi_bits,
            analytical_entropy_y_bits=h_y_bits,
            data_source="synth_morph_ib",
            meta={
                "n_stems": self.n_stems,
                "n_prefixes": self.n_prefixes,
                "n_suffixes": self.n_suffixes,
                "zipf_alpha": self.zipf_alpha,
                "h_y_given_x_bits": h_y_given_x_bits,
                "n_attractors": n_attractors,
            },
        )
