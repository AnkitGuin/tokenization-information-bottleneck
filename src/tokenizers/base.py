"""Base span-aligned tokenizer interface and UTF-8 lossless round-trip utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
MASK_ID = 4
SPECIAL_OFFSET = 5

SPECIAL_TOKENS: Dict[int, str] = {
    PAD_ID: "<PAD>",
    BOS_ID: "<BOS>",
    EOS_ID: "<EOS>",
    UNK_ID: "<UNK>",
    MASK_ID: "<MASK>",
}


@dataclass(frozen=True)
class TokenSpan:
    """Single emitted token with exact character span into normalized_text."""

    token_id: int
    token_str: str
    start_char: int  # inclusive index into normalized_text
    end_char: int  # exclusive index into normalized_text


@dataclass
class TokenizerOutput:
    """Span-aligned output of a deterministic tokenizer."""

    input_ids: List[int]
    spans: List[TokenSpan]
    normalized_text: str


def text_to_byte_char_spans(text: str) -> Tuple[bytes, List[Tuple[int, int]]]:
    """Convert a Python string to UTF-8 bytes and contiguous per-byte character spans.

    For a single-byte ASCII char at index `c`, its byte gets span `(c, c + 1)`.
    For a k-byte UTF-8 char at index `c` (k > 1), the first `k - 1` bytes get `(c, c)`
    and the final byte gets `(c, c + 1)`.

    This guarantees:
    - `spans[0][0] == 0`
    - `spans[-1][1] == len(text)`
    - `spans[i][1] == spans[i + 1][0]` for all `i`
    And any contiguous byte slice `[b_start : b_end]` has merged char span
    `(spans[b_start][0], spans[b_end - 1][1])`, preserving contiguity inductively!
    """
    raw_bytes = bytearray()
    byte_spans: List[Tuple[int, int]] = []
    for char_idx, ch in enumerate(text):
        encoded = ch.encode("utf-8")
        k = len(encoded)
        raw_bytes.extend(encoded)
        for j in range(k - 1):
            byte_spans.append((char_idx, char_idx))
        byte_spans.append((char_idx, char_idx + 1))
    return bytes(raw_bytes), byte_spans


def bytes_to_display_str(b: bytes) -> str:
    """Human-readable representation of a byte token (UTF-8 decoded with hex fallback)."""
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        return "".join(f"<0x{x:02x}>" for x in b)


def verify_contiguous_spans(output: TokenizerOutput) -> None:
    """Assert that output.spans forms an exact gap-free, overlap-free partition of normalized_text."""
    text = output.normalized_text
    spans = output.spans
    if len(text) == 0:
        assert len(spans) == 0, f"Expected 0 spans for empty text, got {len(spans)}"
        return
    assert len(spans) > 0, f"Expected non-empty spans for non-empty text of len {len(text)}"
    assert spans[0].start_char == 0, f"First span starts at {spans[0].start_char}, expected 0"
    assert spans[-1].end_char == len(text), (
        f"Last span ends at {spans[-1].end_char}, expected {len(text)}"
    )
    for i, sp in enumerate(spans):
        assert sp.start_char <= sp.end_char, f"Inverted span at {i}: {sp}"
        if i + 1 < len(spans):
            assert sp.end_char == spans[i + 1].start_char, (
                f"Span discontinuity between {i} ({sp}) and {i + 1} ({spans[i + 1]})"
            )
    assert len(output.input_ids) == len(spans), "Mismatch between input_ids and spans length"


class BaseTokenizer(ABC):
    """Abstract base class for all 9 span-aligned tokenizers."""

    name: str = "base"
    is_lossless: bool = True

    def __init__(self, vocab_size: int = 261) -> None:
        self.target_vocab_size = int(vocab_size)
        # Map token_id -> raw bytes (for IDs >= SPECIAL_OFFSET)
        self.id_to_bytes: Dict[int, bytes] = {}
        self._init_base_byte_vocab()

    def _init_base_byte_vocab(self) -> None:
        self.id_to_bytes = {SPECIAL_OFFSET + b: bytes([b]) for b in range(256)}

    @property
    def vocab_size(self) -> int:
        return SPECIAL_OFFSET + len(self.id_to_bytes)

    def normalize(self, text: str) -> str:
        """Deterministic pre-normalization nu_T(x). Identity for all lossless tokenizers."""
        return text

    @abstractmethod
    def fit(
        self,
        texts: Sequence[str],
        gold_boundaries_list: Optional[Sequence[Sequence[int]]] = None,
        morphemes_list: Optional[Sequence[Sequence[str]]] = None,
    ) -> "BaseTokenizer":
        """Train tokenizer vocabulary on corpus texts."""

    @abstractmethod
    def encode_with_spans(
        self,
        text: str,
        gold_boundaries: Optional[Sequence[int]] = None,
    ) -> TokenizerOutput:
        """Encode text into token IDs and exact contiguous character spans."""

    def encode(
        self,
        text: str,
        gold_boundaries: Optional[Sequence[int]] = None,
    ) -> List[int]:
        return self.encode_with_spans(text, gold_boundaries=gold_boundaries).input_ids

    def decode(self, token_ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        buf = bytearray()
        out_parts: List[str] = []
        for tid in token_ids:
            tid_int = int(tid)
            if tid_int < SPECIAL_OFFSET:
                if not skip_special_tokens:
                    if buf:
                        out_parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    out_parts.append(SPECIAL_TOKENS.get(tid_int, "<UNK>"))
                continue
            b = self.id_to_bytes.get(tid_int)
            if b is None:
                if not skip_special_tokens:
                    if buf:
                        out_parts.append(buf.decode("utf-8", errors="replace"))
                        buf.clear()
                    out_parts.append("<UNK>")
            else:
                buf.extend(b)
        if buf:
            out_parts.append(buf.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def token_bytes(self, token_id: int) -> bytes:
        return self.id_to_bytes.get(int(token_id), b"")

    def verify_roundtrip(self, texts: Sequence[str]) -> Tuple[int, int]:
        """Verify lossless round-trip and contiguous spans across a corpus. Returns (passed, total)."""
        passed = 0
        for s in texts:
            out = self.encode_with_spans(s)
            verify_contiguous_spans(out)
            if self.is_lossless:
                assert UNK_ID not in out.input_ids, f"<UNK> emitted by lossless tokenizer {self.name}"
                decoded = self.decode(out.input_ids)
                if decoded == s:
                    passed += 1
            else:
                passed += 1
        return passed, len(texts)
