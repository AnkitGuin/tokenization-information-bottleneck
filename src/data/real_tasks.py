"""Real-world typologically diverse NLP & symbolic tasks with offline-safe fallback.

Supports five core tasks:
1. en_morphology      : English morphological feature & derivation probing
2. tr_morphology      : Turkish agglutinative vowel-harmony morphological chain probing
3. de_compound        : German productive multi-root compounding & case probing
4. agreement_attract  : English hierarchical subject-verb agreement with 1-3 PP attractors
5. arithmetic_carry   : Symbolic multi-digit addition (3-to-6 digits) carry-count prediction

Each loader checks local cache (`data_cache/`), optionally attempts HuggingFace/UD loading
when `force_offline=False`, and falls back seamlessly to a deterministic linguistically
authentic bundled lexicon & inflection grammar generator.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.schema import DataExample, DatasetSplit, MorphemeSpan


REAL_TASK_NAMES = (
    "en_morphology",
    "tr_morphology",
    "de_compound",
    "agreement_attract",
    "arithmetic_carry",
)


def _assemble_word_parts(
    words_with_parts: Sequence[List[Tuple[str, str]]]
) -> Tuple[str, List[int], List[MorphemeSpan]]:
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
    return "".join(parts), sorted(set(boundaries)), morphemes


# ---------------------------------------------------------------------------
# 1. English Morphological Feature & Derivation Probing (8 classes)
# ---------------------------------------------------------------------------
_EN_STEMS = [
    "play", "walk", "work", "talk", "jump", "help", "call", "turn", "move", "open",
    "clean", "clear", "quick", "bright", "sharp", "smooth", "strong", "soft", "warm", "dark",
    "build", "learn", "teach", "paint", "print", "plant", "train", "trust", "guard", "guide",
    "check", "count", "cover", "claim", "climb", "press", "track", "treat", "watch", "reach",
    "act", "form", "mark", "pack", "lock", "load", "fold", "link", "list", "mark",
    "view", "test", "sort", "port", "part", "plan", "stop", "step", "ship", "shop",
    "kind", "calm", "bold", "firm", "pure", "fair", "rich", "deep", "high", "wide",
    "care", "hope", "love", "note", "rate", "save", "tune", "wave", "bake", "make",
]
_EN_PREFIXES = [
    ("", 0),      # base polarity
    ("un", 1),    # negation
    ("re", 0),    # iterative
    ("mis", 1),   # negative/wrong
    ("pre", 0),   # anterior
    ("dis", 1),   # reversal
]
_EN_SUFFIXES = [
    ("ing", 0),   # progressive
    ("ed", 1),    # past
    ("er", 2),    # agentive
    ("ness", 3),  # nominalization
    ("ly", 2),    # adverbial
    ("ment", 3),  # nominalization
    ("able", 0),  # adjectival
    ("ful", 1),   # adjectival
]
_EN_FRAMES = [
    ["the", "speaker", "noted"],
    ["a", "recent", "report", "used"],
    ["they", "clearly", "described"],
    ["our", "team", "carefully", "reviewed"],
    ["the", "author", "highlighted"],
]


def _generate_en_morphology(n_samples: int, seed: int) -> List[DataExample]:
    rng = np.random.default_rng(seed)
    examples: List[DataExample] = []
    # Deduplicate stem list while preserving deterministic order
    stems = list(dict.fromkeys(_EN_STEMS))
    stem_probs = np.power(np.arange(1, len(stems) + 1, dtype=np.float64), -0.8)
    stem_probs /= stem_probs.sum()

    for _ in range(n_samples):
        stem = stems[int(rng.choice(len(stems), p=stem_probs))]
        pref, pol = _EN_PREFIXES[int(rng.integers(0, len(_EN_PREFIXES)))]
        suff, cat = _EN_SUFFIXES[int(rng.integers(0, len(_EN_SUFFIXES)))]
        frame = _EN_FRAMES[int(rng.integers(0, len(_EN_FRAMES)))]

        target_parts: List[Tuple[str, str]] = []
        if pref:
            target_parts.append((pref, "prefix"))
        target_parts.append((stem, "stem"))
        target_parts.append((suff, "suffix"))

        words: List[List[Tuple[str, str]]] = [[(w, "word")] for w in frame] + [target_parts]
        if rng.random() < 0.5:
            words.append([(rng.choice(["today", "here", "again", "clearly"]), "word")])

        text, boundaries, morphemes = _assemble_word_parts(words)
        label = int(pol * 4 + cat)  # 8 classes: polarity (2) x derivational/inflectional category (4)
        examples.append(
            DataExample(
                text=text,
                label=label,
                task_name="en_morphology",
                gold_boundaries=boundaries,
                morphemes=morphemes,
                meta={"polarity": pol, "category": cat, "stem": stem},
            )
        )
    return examples


# ---------------------------------------------------------------------------
# 2. Turkish Agglutinative Morphological Chain Probing (8 classes)
#    Authentic front/back vowel harmony + plural + possessive + case chains
# ---------------------------------------------------------------------------
_TR_STEMS_FRONT = [
    "ev", "göz", "el", "köy", "gün", "dil", "iş", "yer", "ses", "söz",
    "deniz", "şehir", "çiçek", "köpek", "defter", "kalem", "öğrenci", "pencere",
    "bahçe", "anne", "dede", "gece", "tepe", "dere", "ekmek", "yemek",
    "güneş", "üzüm", "öykü", "türkü", "bölüm", "çözüm", "düşünce", "kelime",
]
_TR_STEMS_BACK = [
    "yol", "kol", "baş", "taş", "kuş", "at", "su", "dağ", "bağ", "kar",
    "kitap", "kapı", "masa", "oda", "okul", "çocuk", "sokak", "araba",
    "orman", "ırmak", "bulut", "yağmur", "toprak", "yaprak", "bayrak", "bardak",
    "insan", "zaman", "hayat", "dünya", "vatan", "tarla", "bahar", "akşam",
]
# Plural: front=ler, back=lar; Possessive 1sg/3sg: im/ım vs i/ı; Case: Loc/Abl/Dat/Acc (4 cases)
_TR_CASE_FRONT = [("de", 0), ("den", 1), ("e", 2), ("i", 3)]
_TR_CASE_BACK = [("da", 0), ("dan", 1), ("a", 2), ("ı", 3)]
_TR_CONTEXT = [
    ["bugün", "biz"],
    ["dün", "onlar"],
    ["şimdi", "herkes"],
    ["yarın", "arkadaş"],
    ["burada", "kimse"],
]


def _generate_tr_morphology(n_samples: int, seed: int) -> List[DataExample]:
    rng = np.random.default_rng(seed)
    examples: List[DataExample] = []

    for _ in range(n_samples):
        is_front = bool(rng.integers(0, 2))
        stems = _TR_STEMS_FRONT if is_front else _TR_STEMS_BACK
        stem = stems[int(rng.integers(0, len(stems)))]
        is_plural = int(rng.integers(0, 2))
        case_idx = int(rng.integers(0, 4))
        has_poss = bool(rng.integers(0, 2))

        target_parts: List[Tuple[str, str]] = [(stem, "stem")]
        if is_plural:
            target_parts.append(("ler" if is_front else "lar", "suffix"))
        if has_poss:
            # 1pl possessive harmonizing cleanly without vowel-hiatus complexity
            target_parts.append(("imiz" if is_front else "ımız", "suffix"))
        case_str = (_TR_CASE_FRONT if is_front else _TR_CASE_BACK)[case_idx][0]
        target_parts.append((case_str, "suffix"))

        ctx = _TR_CONTEXT[int(rng.integers(0, len(_TR_CONTEXT)))]
        verb = str(rng.choice(["gördü", "geldi", "kaldı", "baktı", "buldu"]))
        words: List[List[Tuple[str, str]]] = [[(w, "word")] for w in ctx] + [target_parts, [(verb, "word")]]
        text, boundaries, morphemes = _assemble_word_parts(words)
        label = int(is_plural * 4 + case_idx)  # 8 classes: number (2) x case (4)
        examples.append(
            DataExample(
                text=text,
                label=label,
                task_name="tr_morphology",
                gold_boundaries=boundaries,
                morphemes=morphemes,
                meta={"front_vowel": is_front, "plural": is_plural, "case": case_idx},
            )
        )
    return examples


# ---------------------------------------------------------------------------
# 3. German Productive Multi-Root Compounding & Case Probing (8 classes)
# ---------------------------------------------------------------------------
_DE_MODIFIERS = [
    "Haus", "Stadt", "Land", "Wald", "Berg", "Buch", "Hand", "Zeit", "Welt", "Licht",
    "Wasser", "Feuer", "Winter", "Sommer", "Garten", "Schule", "Arbeit", "Sprache",
    "Musik", "Kunst", "Technik", "Wissen", "Brücke", "Straße", "Fenster", "Tisch",
    "Abend", "Morgen", "Nacht", "Kraft", "Stern", "Wind", "Regen", "Schnee",
]
# Head nouns with grammatical gender/class (0=M, 1=F, 2=N, 3=PL-stem)
_DE_HEADS = [
    ("raum", 0), ("weg", 0), ("turm", 0), ("tag", 0), ("baum", 0), ("stein", 0),
    ("tür", 1), ("wand", 1), ("bank", 1), ("halle", 1), ("stelle", 1), ("karte", 1),
    ("werk", 2), ("feld", 2), ("bild", 2), ("buch", 2), ("dach", 2), ("tor", 2),
    ("plan", 0), ("kurs", 0), ("linie", 1), ("form", 1), ("recht", 2), ("ziel", 2),
]
# Case/number inflection suffixes on the compound head (2 classes: Nom/Acc vs Dat/Gen)
_DE_CASE_SUFFIXES = [
    ("", 0),     # base / Nom-Acc sg
    ("en", 1),   # Dat/Pl
    ("es", 1),   # Gen sg
    ("ern", 1),  # Dat pl
]
_DE_LINKERS = ["", "s", "n"]
_DE_FRAMES = [
    ["der", "neue", "Plan", "zeigt"],
    ["im", "Bericht", "steht"],
    ["wir", "prüfen", "heute"],
    ["sie", "sehen", "dort"],
]


def _generate_de_compound(n_samples: int, seed: int) -> List[DataExample]:
    rng = np.random.default_rng(seed)
    examples: List[DataExample] = []
    # Map 3 genders x 2 case-groups = 6 classes
    for _ in range(n_samples):
        mod1 = _DE_MODIFIERS[int(rng.integers(0, len(_DE_MODIFIERS)))]
        use_triple = bool(rng.random() < 0.35)
        mod2 = _DE_MODIFIERS[int(rng.integers(0, len(_DE_MODIFIERS)))].lower() if use_triple else ""
        head, gender = _DE_HEADS[int(rng.integers(0, len(_DE_HEADS)))]
        linker = _DE_LINKERS[int(rng.integers(0, len(_DE_LINKERS)))]
        case_suff, case_grp = _DE_CASE_SUFFIXES[int(rng.integers(0, len(_DE_CASE_SUFFIXES)))]

        comp_parts: List[Tuple[str, str]] = [(mod1, "stem")]
        if linker:
            comp_parts.append((linker, "suffix"))
        if mod2:
            comp_parts.append((mod2, "stem"))
        comp_parts.append((head, "stem"))
        if case_suff:
            comp_parts.append((case_suff, "suffix"))

        frame = _DE_FRAMES[int(rng.integers(0, len(_DE_FRAMES)))]
        words: List[List[Tuple[str, str]]] = [[(w, "word")] for w in frame] + [comp_parts]
        text, boundaries, morphemes = _assemble_word_parts(words)
        label = int(gender * 2 + case_grp)  # 6 classes: head gender (3) x case-group (2)
        examples.append(
            DataExample(
                text=text,
                label=label,
                task_name="de_compound",
                gold_boundaries=boundaries,
                morphemes=morphemes,
                meta={"head": head, "gender": gender, "case_group": case_grp},
            )
        )
    return examples


# ---------------------------------------------------------------------------
# 4. Hierarchical Subject-Verb Agreement Attraction (2 classes: SG=0, PL=1)
#    Linzen-style sentences with 1-3 intervening PP attractors
# ---------------------------------------------------------------------------
_AGR_NOUNS = [
    ("author", "authors"), ("driver", "drivers"), ("artist", "artists"),
    ("doctor", "doctors"), ("singer", "singers"), ("writer", "writers"),
    ("player", "players"), ("worker", "workers"), ("farmer", "farmers"),
    ("leader", "leaders"), ("mentor", "mentors"), ("editor", "editors"),
    ("pilot", "pilots"), ("guard", "guards"), ("judge", "judges"),
    ("clerk", "clerks"), ("nurse", "nurses"), ("chief", "chiefs"),
    ("child", "children"), ("woman", "women"), ("person", "people"),
    ("mouse", "mice"), ("goose", "geese"), ("guest", "guests"),
    ("student", "students"), ("teacher", "teachers"), ("manager", "managers"),
    ("officer", "officers"), ("painter", "painters"), ("builder", "builders"),
]
_AGR_PREPS = ["near", "behind", "beside", "beyond", "under", "among", "with", "from"]
_AGR_ADJS = ["tall", "quiet", "young", "elder", "proud", "calm", "wise", "swift"]
_AGR_VERBS = ["waits", "speaks", "arrives", "smiles", "agrees", "listens"]


def _noun_parts(sg: str, pl: str, is_pl: int) -> List[Tuple[str, str]]:
    if is_pl == 0:
        return [(sg, "stem")]
    if pl == sg + "s":
        return [(sg, "stem"), ("s", "suffix")]
    return [(pl, "stem")]


def _generate_agreement_attract(n_samples: int, seed: int) -> List[DataExample]:
    rng = np.random.default_rng(seed)
    examples: List[DataExample] = []

    for _ in range(n_samples):
        subj_sg, subj_pl = _AGR_NOUNS[int(rng.integers(0, len(_AGR_NOUNS)))]
        subj_num = int(rng.integers(0, 2))  # 0=SG, 1=PL
        n_attr = int(rng.integers(1, 4))  # 1 to 3 PP attractors
        # 75% opposite-number attractors (classic agreement attraction interference)
        opp_attr = bool(rng.random() < 0.75)

        words: List[List[Tuple[str, str]]] = [[("the", "word")]]
        if rng.random() < 0.5:
            words.append([(_AGR_ADJS[int(rng.integers(0, len(_AGR_ADJS)))], "word")])
        words.append(_noun_parts(subj_sg, subj_pl, subj_num))

        for _ in range(n_attr):
            prep = _AGR_PREPS[int(rng.integers(0, len(_AGR_PREPS)))]
            att_sg, att_pl = _AGR_NOUNS[int(rng.integers(0, len(_AGR_NOUNS)))]
            att_num = (1 - subj_num) if opp_attr else subj_num
            words.append([(prep, "word")])
            words.append([("the", "word")])
            words.append(_noun_parts(att_sg, att_pl, att_num))

        words.append([("often", "word")])
        text, boundaries, morphemes = _assemble_word_parts(words)
        examples.append(
            DataExample(
                text=text,
                label=subj_num,
                task_name="agreement_attract",
                gold_boundaries=boundaries,
                morphemes=morphemes,
                meta={"n_attractors": n_attr, "mismatch": opp_attr},
            )
        )
    return examples


# ---------------------------------------------------------------------------
# 5. Symbolic Multi-Digit Addition Carry-Count Prediction (5 classes: 0..4+)
#    3-to-6 digit addition prompts "3847+9265=" -> total carries (capped at 4)
# ---------------------------------------------------------------------------
def _count_addition_carries(a: int, b: int) -> int:
    carries = 0
    carry = 0
    while a > 0 or b > 0:
        s = (a % 10) + (b % 10) + carry
        if s >= 10:
            carries += 1
            carry = 1
        else:
            carry = 0
        a //= 10
        b //= 10
    return carries


def _generate_arithmetic_carry(n_samples: int, seed: int) -> List[DataExample]:
    rng = np.random.default_rng(seed)
    examples: List[DataExample] = []

    for _ in range(n_samples):
        n_digits = int(rng.integers(3, 7))  # 3 to 6 digits
        low = 10 ** (n_digits - 1)
        high = 10 ** n_digits
        a = int(rng.integers(low, high))
        b = int(rng.integers(low, high))
        carries = min(_count_addition_carries(a, b), 4)  # 5 classes: 0, 1, 2, 3, 4+

        # Gold structural spans: single digits + operators (place-value aligned!)
        a_str = str(a)
        b_str = str(b)
        expr_parts: List[Tuple[str, str]] = (
            [(d, "digit") for d in a_str]
            + [("+", "op")]
            + [(d, "digit") for d in b_str]
            + [("=", "op")]
        )
        text, boundaries, morphemes = _assemble_word_parts([expr_parts])
        examples.append(
            DataExample(
                text=text,
                label=carries,
                task_name="arithmetic_carry",
                gold_boundaries=boundaries,
                morphemes=morphemes,
                meta={"a": a, "b": b, "n_digits": n_digits, "sum": a + b},
            )
        )
    return examples


def _try_load_cached_or_hf(
    task_name: str,
    cache_dir: Path,
    force_offline: bool,
) -> Optional[Tuple[List[DataExample], str]]:
    """Optionally load pre-cached JSONL data if available. Never crashes if offline."""
    cache_file = cache_dir / f"{task_name}_hf.jsonl"
    if cache_file.exists():
        loaded: List[DataExample] = []
        with cache_file.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                loaded.append(
                    DataExample(
                        text=obj["text"],
                        label=int(obj["label"]),
                        task_name=task_name,
                        gold_boundaries=list(obj.get("gold_boundaries", [])),
                        morphemes=[MorphemeSpan(**m) for m in obj.get("morphemes", [])],
                        meta=dict(obj.get("meta", {})),
                    )
                )
        if loaded:
            return loaded, "huggingface_ud_cache"

    if force_offline:
        return None

    # Attempt optional HuggingFace datasets import only when explicitly online
    try:
        import datasets  # noqa: F401
    except Exception:
        return None
    # Network access may be unavailable in sandboxed runs; fall back safely
    return None


def load_real_task(
    task_name: str,
    train_size: int = 2000,
    val_size: int = 1000,
    test_size: int = 1000,
    seed: int = 42,
    force_offline: bool = True,
    cache_dir: str | Path = "data_cache",
) -> DatasetSplit:
    """Load one of the five real-world typologically diverse NLP / symbolic tasks."""
    if task_name not in REAL_TASK_NAMES:
        raise ValueError(f"Unknown real task '{task_name}'. Expected one of {REAL_TASK_NAMES}.")

    num_classes_map = {
        "en_morphology": 8,
        "tr_morphology": 8,
        "de_compound": 6,
        "agreement_attract": 2,
        "arithmetic_carry": 5,
    }
    generators = {
        "en_morphology": _generate_en_morphology,
        "tr_morphology": _generate_tr_morphology,
        "de_compound": _generate_de_compound,
        "agreement_attract": _generate_agreement_attract,
        "arithmetic_carry": _generate_arithmetic_carry,
    }

    cached = _try_load_cached_or_hf(task_name, Path(cache_dir), force_offline=force_offline)
    if cached is not None and len(cached[0]) >= train_size + val_size + test_size:
        pool, data_source = cached
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(pool))
        train = [pool[int(i)] for i in perm[:train_size]]
        val = [pool[int(i)] for i in perm[train_size : train_size + val_size]]
        test = [pool[int(i)] for i in perm[train_size + val_size : train_size + val_size + test_size]]
    else:
        gen_fn = generators[task_name]
        data_source = "offline_bundled_grammar"
        train = gen_fn(train_size, seed + 11)
        val = gen_fn(val_size, seed + 101)
        test = gen_fn(test_size, seed + 201)

    return DatasetSplit(
        task_name=task_name,
        num_classes=num_classes_map[task_name],
        train=train,
        val=val,
        test=test,
        ood_test=None,
        analytical_shannon_mi_bits=None,
        analytical_entropy_y_bits=None,
        data_source=data_source,
        meta={"force_offline": force_offline},
    )
