"""Raw-Example and Raw-Byte Budget-Matched Trainer with Validation Calibration."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.data.schema import DataExample
from src.metrics.bpb_eval import compute_exact_bpb
from src.metrics.v_information import VInfoResult, compute_calibrated_v_information
from src.models.transformer import TIBTransformer
from src.tokenizers.base import BOS_ID, BaseTokenizer, EOS_ID, PAD_ID
from src.training.collator import ZeroTruncationCollator
from src.utils.seeding import get_autocast_dtype


@dataclass
class ClassificationRunResult:
    model: TIBTransformer
    v_info_test: VInfoResult
    v_info_ood: Optional[VInfoResult]
    param_counts: Dict[str, int]
    best_val_loss_bits: float
    epochs_trained: int
    truncation_count: int


@dataclass
class LMRunResult:
    bpb_test: float
    nll_bits_per_token: float
    total_train_bytes_seen: int
    param_counts: Dict[str, int]


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def _predict_logits(
    model: TIBTransformer,
    encoded_items: Sequence[Dict[str, object]],
    collator: ZeroTruncationCollator,
    device: torch.device,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    logits_list: List[np.ndarray] = []
    labels_list: List[np.ndarray] = []
    for start in range(0, len(encoded_items), batch_size):
        batch = collator.collate_encoded(encoded_items[start : start + batch_size], device=device)
        out = model(batch["input_ids"], attention_mask=batch["attention_mask"], task_mode="cls")
        logits_list.append(out.detach().cpu().numpy().astype(np.float64))
        labels_list.append(batch["labels"].detach().cpu().numpy().astype(np.int64))
    return np.concatenate(logits_list, axis=0), np.concatenate(labels_list, axis=0)


def train_classifier(
    tokenizer: BaseTokenizer,
    train_examples: Sequence[DataExample],
    val_examples: Sequence[DataExample],
    test_examples: Sequence[DataExample],
    num_classes: int,
    model_kwargs: Dict[str, object],
    device: torch.device,
    ood_test_examples: Optional[Sequence[DataExample]] = None,
    epochs: int = 15,
    batch_size: int = 64,
    lr: float = 6e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    warmup_ratio: float = 0.1,
    early_stopping_patience: int = 5,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> ClassificationRunResult:
    """Train TIBTransformer on exact N raw examples, calibrate on D_val, evaluate on D_test."""
    all_ref = list(train_examples) + list(val_examples) + list(test_examples)
    if ood_test_examples:
        all_ref.extend(ood_test_examples)
    collator = ZeroTruncationCollator(tokenizer, reference_examples=all_ref)

    tr_enc = collator.encode_dataset(train_examples, add_bos_eos=False)
    va_enc = collator.encode_dataset(val_examples, add_bos_eos=False)
    te_enc = collator.encode_dataset(test_examples, add_bos_eos=False)
    ood_enc = (
        collator.encode_dataset(ood_test_examples, add_bos_eos=False)
        if ood_test_examples
        else None
    )

    model = TIBTransformer(
        vocab_size=tokenizer.vocab_size,
        num_classes=num_classes,
        n_layers=int(model_kwargs["n_layers"]),
        d_model=int(model_kwargs["d_model"]),
        n_heads=int(model_kwargs["n_heads"]),
        dropout=float(model_kwargs.get("dropout", 0.1)),
        embedding_type=str(model_kwargs.get("embedding_type", "standard")),
        factorized_rank=int(model_kwargs.get("factorized_rank", 64)),
        target_total_params=model_kwargs.get("target_total_params"),  # type: ignore[arg-type]
        include_lm_head=False,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.98),
        weight_decay=weight_decay,
    )

    n_train = len(tr_enc)
    steps_per_epoch = max(1, math.ceil(n_train / batch_size))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    autocast_dtype = get_autocast_dtype(device)
    use_scaler = device.type == "cuda" and autocast_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if use_scaler else None

    rng = np.random.default_rng(seed)
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    global_step = 0
    epochs_ran = 0

    for epoch in range(epochs):
        epochs_ran = epoch + 1
        model.train()
        order = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            batch_idx = order[start : start + batch_size]
            batch_items = [tr_enc[int(i)] for i in batch_idx]
            batch = collator.collate_encoded(batch_items, device=device)

            cur_lr = _cosine_lr(global_step, total_steps, warmup_steps, lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            if autocast_dtype is not None:
                with torch.autocast(device_type=device.type, dtype=autocast_dtype):
                    logits = model(
                        batch["input_ids"], attention_mask=batch["attention_mask"], task_mode="cls"
                    )
                    loss = F.cross_entropy(logits, batch["labels"])
            else:
                logits = model(
                    batch["input_ids"], attention_mask=batch["attention_mask"], task_mode="cls"
                )
                loss = F.cross_entropy(logits, batch["labels"])

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            global_step += 1

        # Validation loss check for early stopping
        val_logits, val_labels = _predict_logits(model, va_enc, collator, device)
        val_loss_nats = float(
            F.cross_entropy(
                torch.tensor(val_logits, dtype=torch.float32),
                torch.tensor(val_labels, dtype=torch.long),
            ).item()
        )
        if val_loss_nats < best_val_loss - 1e-5:
            best_val_loss = val_loss_nats
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= early_stopping_patience:
                break

    model.load_state_dict(best_state)
    val_logits, val_labels = _predict_logits(model, va_enc, collator, device)
    test_logits, test_labels = _predict_logits(model, te_enc, collator, device)

    v_info_test = compute_calibrated_v_information(
        val_logits=val_logits,
        val_labels=val_labels,
        test_logits=test_logits,
        test_labels=test_labels,
        num_classes=num_classes,
        n_bootstrap=bootstrap_samples,
        seed=seed,
    )

    v_info_ood: Optional[VInfoResult] = None
    if ood_enc is not None:
        ood_logits, ood_labels = _predict_logits(model, ood_enc, collator, device)
        v_info_ood = compute_calibrated_v_information(
            val_logits=val_logits,
            val_labels=val_labels,
            test_logits=ood_logits,
            test_labels=ood_labels,
            num_classes=num_classes,
            n_bootstrap=bootstrap_samples,
            seed=seed + 1,
        )

    assert collator.num_truncated == 0, f"Zero-truncation violated: {collator.num_truncated} truncated"
    return ClassificationRunResult(
        model=model,
        v_info_test=v_info_test,
        v_info_ood=v_info_ood,
        param_counts=model.param_counts(),
        best_val_loss_bits=best_val_loss / math.log(2.0),
        epochs_trained=epochs_ran,
        truncation_count=collator.num_truncated,
    )


def train_causal_lm(
    tokenizer: BaseTokenizer,
    train_texts: Sequence[str],
    test_texts: Sequence[str],
    model_kwargs: Dict[str, object],
    device: torch.device,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 8e-4,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    byte_budget: Optional[int] = None,
    seed: int = 42,
) -> LMRunResult:
    """Train Causal LM matching exact raw UTF-8 bytes seen and evaluate exact prefix-free BPB."""
    encoded_seqs = []
    byte_lens = []
    for s in train_texts:
        b_len = len(s.encode("utf-8"))
        if b_len == 0:
            continue
        encoded_seqs.append([BOS_ID] + tokenizer.encode(s) + [EOS_ID])
        byte_lens.append(b_len)

    model = TIBTransformer(
        vocab_size=tokenizer.vocab_size,
        num_classes=2,
        n_layers=int(model_kwargs["n_layers"]),
        d_model=int(model_kwargs["d_model"]),
        n_heads=int(model_kwargs["n_heads"]),
        dropout=float(model_kwargs.get("dropout", 0.1)),
        embedding_type=str(model_kwargs.get("embedding_type", "standard")),
        factorized_rank=int(model_kwargs.get("factorized_rank", 64)),
        target_total_params=model_kwargs.get("target_total_params"),  # type: ignore[arg-type]
        include_lm_head=True,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=weight_decay
    )

    n_train = len(encoded_seqs)
    if n_train == 0:
        return LMRunResult(
            bpb_test=0.0,
            nll_bits_per_token=0.0,
            total_train_bytes_seen=0,
            param_counts=model.param_counts(),
        )

    total_corpus_bytes = sum(byte_lens)
    target_bytes = byte_budget if byte_budget is not None else total_corpus_bytes * epochs
    est_steps = max(1, int(math.ceil((target_bytes / max(1, total_corpus_bytes)) * math.ceil(n_train / batch_size))))
    warmup_steps = max(1, int(0.1 * est_steps))

    rng = np.random.default_rng(seed)
    bytes_seen = 0
    step = 0
    model.train()

    while bytes_seen < target_bytes:
        order = rng.permutation(n_train)
        for start in range(0, n_train, batch_size):
            if bytes_seen >= target_bytes:
                break
            idx_chunk = order[start : start + batch_size]
            seqs = [encoded_seqs[int(i)] for i in idx_chunk]
            chunk_bytes = sum(byte_lens[int(i)] for i in idx_chunk)
            max_len = max(len(s) for s in seqs)

            inp = torch.full((len(seqs), max_len - 1), PAD_ID, dtype=torch.long, device=device)
            tgt = torch.full((len(seqs), max_len - 1), -100, dtype=torch.long, device=device)
            mask = torch.zeros((len(seqs), max_len - 1), dtype=torch.bool, device=device)

            for i, seq in enumerate(seqs):
                l_seq = len(seq) - 1
                inp[i, :l_seq] = torch.tensor(seq[:-1], dtype=torch.long, device=device)
                tgt[i, :l_seq] = torch.tensor(seq[1:], dtype=torch.long, device=device)
                mask[i, :l_seq] = True

            cur_lr = _cosine_lr(step, est_steps, warmup_steps, lr)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            logits = model(inp, attention_mask=mask, task_mode="lm")
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            bytes_seen += chunk_bytes
            step += 1

    bpb_res = compute_exact_bpb(model, tokenizer, test_texts, device=device, batch_size=batch_size)
    return LMRunResult(
        bpb_test=bpb_res["bpb"],
        nll_bits_per_token=bpb_res["nll_bits_per_token"],
        total_train_bytes_seen=int(bytes_seen),
        param_counts=model.param_counts(),
    )
