"""Multi-Family V-Information Probes: Bag-of-Tokens (F_BoT) and Layerwise Linear Probes (F_l)."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.data.schema import DataExample
from src.metrics.v_information import VInfoResult, compute_calibrated_v_information
from src.tokenizers.base import BaseTokenizer
from src.training.collator import ZeroTruncationCollator


def _build_bow_matrix(
    token_id_lists: Sequence[Sequence[int]], vocab_size: int
) -> csr_matrix:
    """Build L1-normalized sparse Bag-of-Tokens count matrix of shape (N, |V|)."""
    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for r, ids in enumerate(token_id_lists):
        length = float(max(1, len(ids)))
        counts: Dict[int, int] = {}
        for tid in ids:
            if 0 <= tid < vocab_size:
                counts[tid] = counts.get(tid, 0) + 1
        for tid, cnt in counts.items():
            rows.append(r)
            cols.append(tid)
            vals.append(cnt / length)
    return csr_matrix((vals, (rows, cols)), shape=(len(token_id_lists), vocab_size), dtype=np.float64)


def _clf_logits(clf: LogisticRegression, X, num_classes: int) -> np.ndarray:
    """Convert fitted sklearn LogisticRegression decision_function / log_proba into (N, C) logits."""
    probs = clf.predict_proba(X)
    full_probs = np.full((X.shape[0], num_classes), 1e-12, dtype=np.float64)
    for col_idx, cls_id in enumerate(clf.classes_):
        full_probs[:, int(cls_id)] = np.clip(probs[:, col_idx], 1e-12, 1.0)
    return np.log(full_probs)


def evaluate_bot_probe(
    tokenizer: BaseTokenizer,
    train_examples: Sequence[DataExample],
    val_examples: Sequence[DataExample],
    test_examples: Sequence[DataExample],
    num_classes: int,
    c_grid: Sequence[float] = (0.3, 1.0, 5.0),
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> VInfoResult:
    """Fit L2-regularized Bag-of-Tokens logistic probe (F_BoT) and compute calibrated V-Info in bits."""
    v_size = tokenizer.vocab_size
    tr_ids = [tokenizer.encode(ex.text, gold_boundaries=ex.gold_boundaries) for ex in train_examples]
    va_ids = [tokenizer.encode(ex.text, gold_boundaries=ex.gold_boundaries) for ex in val_examples]
    te_ids = [tokenizer.encode(ex.text, gold_boundaries=ex.gold_boundaries) for ex in test_examples]

    X_tr = _build_bow_matrix(tr_ids, v_size)
    X_va = _build_bow_matrix(va_ids, v_size)
    X_te = _build_bow_matrix(te_ids, v_size)

    y_tr = np.array([ex.label for ex in train_examples], dtype=np.int64)
    y_va = np.array([ex.label for ex in val_examples], dtype=np.int64)
    y_te = np.array([ex.label for ex in test_examples], dtype=np.int64)

    # Guard degenerate single-class train set
    if len(np.unique(y_tr)) < 2:
        zero_val = np.zeros((len(y_va), num_classes), dtype=np.float64)
        zero_te = np.zeros((len(y_te), num_classes), dtype=np.float64)
        return compute_calibrated_v_information(
            zero_val, y_va, zero_te, y_te, num_classes, n_bootstrap=n_bootstrap, seed=seed
        )

    best_val_vinfo = -1e9
    best_val_logits = None
    best_test_logits = None

    for c_val in c_grid:
        clf = LogisticRegression(
            C=float(c_val),
            max_iter=300,
            solver="lbfgs",
            random_state=seed,
        )
        clf.fit(X_tr, y_tr)
        val_logits = _clf_logits(clf, X_va, num_classes)
        # Score on val using calibrated NLL via split? Here pick C by val log-loss directly
        val_probs = np.exp(val_logits - np.max(val_logits, axis=1, keepdims=True))
        val_probs /= np.sum(val_probs, axis=1, keepdims=True)
        val_ll = float(np.mean(np.log(np.clip(val_probs[np.arange(len(y_va)), y_va], 1e-12, 1.0))))
        if val_ll > best_val_vinfo:
            best_val_vinfo = val_ll
            best_val_logits = val_logits
            best_test_logits = _clf_logits(clf, X_te, num_classes)

    assert best_val_logits is not None and best_test_logits is not None
    return compute_calibrated_v_information(
        val_logits=best_val_logits,
        val_labels=y_va,
        test_logits=best_test_logits,
        test_labels=y_te,
        num_classes=num_classes,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


@torch.no_grad()
def _extract_layer_pooled_features(
    model: torch.nn.Module,
    tokenizer: BaseTokenizer,
    examples: Sequence[DataExample],
    device: torch.device,
    batch_size: int = 64,
) -> List[np.ndarray]:
    """Extract masked mean-pooled representations h^(l) at every layer l in {0..L}."""
    model.eval()
    collator = ZeroTruncationCollator(tokenizer, examples)
    all_layers: List[List[np.ndarray]] = []

    for start in range(0, len(examples), batch_size):
        batch_ex = examples[start : start + batch_size]
        batch = collator.collate(batch_ex, device=device)
        _, hidden_states = model(
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            task_mode="cls",
            return_hidden_states=True,
        )
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden_states[0].dtype)
        denom = mask.sum(dim=1).clamp(min=1.0)

        if not all_layers:
            all_layers = [[] for _ in range(len(hidden_states))]

        for l_idx, h in enumerate(hidden_states):
            pooled = (h * mask).sum(dim=1) / denom  # (B, D)
            all_layers[l_idx].append(pooled.detach().cpu().numpy().astype(np.float64))

    assert collator.num_truncated == 0, "Truncation occurred during layerwise probe extraction!"
    return [np.concatenate(chunks, axis=0) for chunks in all_layers]


def evaluate_layerwise_probes(
    model: torch.nn.Module,
    tokenizer: BaseTokenizer,
    train_examples: Sequence[DataExample],
    val_examples: Sequence[DataExample],
    test_examples: Sequence[DataExample],
    num_classes: int,
    device: torch.device,
    max_probe_train: int = 4000,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[int, VInfoResult]:
    """Freeze trained Transformer and compute calibrated V-Info trajectories for l in {0..L}."""
    tr_sub = train_examples[:max_probe_train]
    tr_feats = _extract_layer_pooled_features(model, tokenizer, tr_sub, device)
    va_feats = _extract_layer_pooled_features(model, tokenizer, val_examples, device)
    te_feats = _extract_layer_pooled_features(model, tokenizer, test_examples, device)

    y_tr = np.array([ex.label for ex in tr_sub], dtype=np.int64)
    y_va = np.array([ex.label for ex in val_examples], dtype=np.int64)
    y_te = np.array([ex.label for ex in test_examples], dtype=np.int64)

    results: Dict[int, VInfoResult] = {}
    for l_idx in range(len(tr_feats)):
        if len(np.unique(y_tr)) < 2:
            zero_va = np.zeros((len(y_va), num_classes), dtype=np.float64)
            zero_te = np.zeros((len(y_te), num_classes), dtype=np.float64)
            results[l_idx] = compute_calibrated_v_information(
                zero_va, y_va, zero_te, y_te, num_classes, n_bootstrap=n_bootstrap, seed=seed
            )
            continue

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(tr_feats[l_idx])
        X_va = scaler.transform(va_feats[l_idx])
        X_te = scaler.transform(te_feats[l_idx])

        clf = LogisticRegression(C=1.0, max_iter=300, solver="lbfgs", random_state=seed)
        clf.fit(X_tr, y_tr)
        va_logits = _clf_logits(clf, X_va, num_classes)
        te_logits = _clf_logits(clf, X_te, num_classes)

        results[l_idx] = compute_calibrated_v_information(
            val_logits=va_logits,
            val_labels=y_va,
            test_logits=te_logits,
            test_labels=y_te,
            num_classes=num_classes,
            n_bootstrap=n_bootstrap,
            seed=seed + l_idx,
        )
    return results
