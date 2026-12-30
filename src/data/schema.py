"""Canonical data schema shared across synthetic and real tasks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class MorphemeSpan:
    """A single gold constituent/morpheme span inside DataExample.text."""

    text: str
    start_char: int  # inclusive
    end_char: int  # exclusive
    kind: str = "morpheme"  # prefix | stem | suffix | word | digit | op


@dataclass
class DataExample:
    """Single task example with exact character-level structural annotations."""

    text: str
    label: int
    task_name: str
    gold_boundaries: List[int] = field(default_factory=list)
    morphemes: List[MorphemeSpan] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetSplit:
    """Container for train/val/test (and optional OOD test) splits plus analytical metadata."""

    task_name: str
    num_classes: int
    train: List[DataExample]
    val: List[DataExample]
    test: List[DataExample]
    ood_test: Optional[List[DataExample]] = None
    analytical_shannon_mi_bits: Optional[float] = None
    analytical_entropy_y_bits: Optional[float] = None
    data_source: str = "synthetic"
    meta: Dict[str, Any] = field(default_factory=dict)
