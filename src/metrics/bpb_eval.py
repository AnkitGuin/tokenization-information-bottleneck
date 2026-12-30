"""Exact Bits-Per-Byte (BPB) causal LM evaluator & tokenizer canonicality check."""

from __future__ import annotations

import math
from typing import Dict, Sequence

import torch
import torch.nn.functional as F

from src.tokenizers.base import BOS_ID, BaseTokenizer, EOS_ID, PAD_ID


LN2 = math.log(2.0)


def check_canonicality(tokenizer: BaseTokenizer, texts: Sequence[str]) -> float:
    """Return fraction of strings whose encoding is canonical: encode(decode(encode(x))) == encode(x)."""
    if not texts:
        return 1.0
    canonical = 0
    for s in texts:
        ids = tokenizer.encode(s)
        dec = tokenizer.decode(ids)
        re_ids = tokenizer.encode(dec)
        if re_ids == ids:
            canonical += 1
    return canonical / len(texts)


@torch.no_grad()
def compute_exact_bpb(
    model: torch.nn.Module,
    tokenizer: BaseTokenizer,
    texts: Sequence[str],
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, float]:
    """Compute exact prefix-free Bits-Per-Byte (BPB) over raw UTF-8 strings.

    BPB = (sum_{x} sum_{t=1}^{|T(x)|+1} -log2 P_theta(v_t | v_{<t})) / (sum_{x} len_utf8_bytes(x))
    where v_{|T(x)|+1} = <EOS> properly terminates the prefix-free code over Sigma^*,
    and raw UTF-8 byte count excludes <BOS> and <EOS>.
    """
    model.eval()
    total_nll_bits = 0.0
    total_bytes = 0
    total_pred_tokens = 0

    encoded_seqs = []
    byte_lengths = []
    for s in texts:
        b_len = len(s.encode("utf-8"))
        if b_len == 0:
            continue
        ids = tokenizer.encode(s)
        # Full sequence: [<BOS>, v_1, ..., v_m, <EOS>]
        full_seq = [BOS_ID] + ids + [EOS_ID]
        encoded_seqs.append(full_seq)
        byte_lengths.append(b_len)

    if not encoded_seqs:
        return {"bpb": 0.0, "nll_bits_per_token": 0.0, "total_bytes": 0.0}

    for start in range(0, len(encoded_seqs), batch_size):
        batch_seqs = encoded_seqs[start : start + batch_size]
        batch_bytes = byte_lengths[start : start + batch_size]
        max_len = max(len(seq) for seq in batch_seqs)

        inp = torch.full((len(batch_seqs), max_len - 1), PAD_ID, dtype=torch.long, device=device)
        tgt = torch.full((len(batch_seqs), max_len - 1), -100, dtype=torch.long, device=device)
        mask = torch.zeros((len(batch_seqs), max_len - 1), dtype=torch.bool, device=device)

        for i, seq in enumerate(batch_seqs):
            l_seq = len(seq) - 1
            inp[i, :l_seq] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
            tgt[i, :l_seq] = torch.tensor(seq[1:], dtype=torch.long, device=device)
            mask[i, :l_seq] = True

        logits = model(inp, attention_mask=mask, task_mode="lm")
        # Sum cross-entropy in nats over all non-ignored target tokens (including <EOS>!)
        loss_nats = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll_bits += float(loss_nats.item()) / LN2
        total_bytes += sum(batch_bytes)
        total_pred_tokens += int(mask.sum().item())

    bpb = total_nll_bits / max(1, total_bytes)
    bpt = total_nll_bits / max(1, total_pred_tokens)
    return {
        "bpb": float(bpb),
        "nll_bits_per_token": float(bpt),
        "total_bytes": float(total_bytes),
    }
