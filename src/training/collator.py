"""Zero-Truncation Dynamic Padding Collator with Raw-Byte Accounting (Control 2)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch

from src.data.schema import DataExample
from src.tokenizers.base import BOS_ID, BaseTokenizer, EOS_ID, PAD_ID


class ZeroTruncationCollator:
    """Dynamic padding collator enforcing max_seq_len >= max_byte_len + 4 and zero truncation."""

    def __init__(
        self,
        tokenizer: BaseTokenizer,
        reference_examples: Optional[Sequence[DataExample]] = None,
        min_max_seq_len: int = 64,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_truncated: int = 0
        self.total_examples_collated: int = 0
        self.total_raw_bytes_collated: int = 0

        if reference_examples:
            max_bytes = max(len(ex.text.encode("utf-8")) for ex in reference_examples)
            self.max_seq_len = max(min_max_seq_len, max_bytes + 4)
        else:
            self.max_seq_len = max(min_max_seq_len, 512)

    def encode_dataset(
        self, examples: Sequence[DataExample], add_bos_eos: bool = False
    ) -> List[Dict[str, object]]:
        """Pre-tokenize examples once, strictly checking zero truncation."""
        encoded: List[Dict[str, object]] = []
        for ex in examples:
            ids = self.tokenizer.encode(ex.text, gold_boundaries=ex.gold_boundaries)
            if add_bos_eos:
                ids = [BOS_ID] + ids + [EOS_ID]
            if len(ids) == 0:
                ids = [BOS_ID]
            if len(ids) > self.max_seq_len:
                # Dynamically expand to uphold Zero-Truncation Guarantee (Invariant 2)
                self.max_seq_len = len(ids) + 4
            encoded.append(
                {
                    "input_ids": ids,
                    "input_tensor": torch.tensor(ids, dtype=torch.long),
                    "label": int(ex.label),
                    "n_bytes": len(ex.text.encode("utf-8")),
                }
            )
        return encoded

    def collate_encoded(
        self,
        batch_items: Sequence[Dict[str, object]],
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        bsz = len(batch_items)
        max_len = max(len(item["input_ids"]) for item in batch_items)  # type: ignore[arg-type]
        if max_len > self.max_seq_len:
            self.num_truncated += sum(
                1 for item in batch_items if len(item["input_ids"]) > self.max_seq_len  # type: ignore[arg-type]
            )
            max_len = self.max_seq_len

        input_ids = torch.full((bsz, max_len), PAD_ID, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
        labels = torch.empty(bsz, dtype=torch.long)
        raw_bytes = 0

        for i, item in enumerate(batch_items):
            t_seq = item["input_tensor"][:max_len]  # type: ignore[index]
            l_seq = t_seq.numel()
            input_ids[i, :l_seq] = t_seq
            attention_mask[i, :l_seq] = True
            labels[i] = int(item["label"])  # type: ignore[arg-type]
            raw_bytes += int(item["n_bytes"])  # type: ignore[arg-type]

        self.total_examples_collated += bsz
        self.total_raw_bytes_collated += raw_bytes

        return {
            "input_ids": input_ids.to(device),
            "attention_mask": attention_mask.to(device),
            "labels": labels.to(device),
            "raw_bytes": torch.tensor(raw_bytes, dtype=torch.long),
        }

    def collate(
        self, examples: Sequence[DataExample], device: torch.device, add_bos_eos: bool = False
    ) -> Dict[str, torch.Tensor]:
        encoded = self.encode_dataset(examples, add_bos_eos=add_bos_eos)
        return self.collate_encoded(encoded, device=device)
