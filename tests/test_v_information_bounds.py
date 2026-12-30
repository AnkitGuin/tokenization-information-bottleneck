"""Phase 4 tests: Calibrated Predictive V-Information bounds under random noise & overfitting."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from src.metrics.v_information import compute_calibrated_v_information


def test_calibrated_v_info_bounded_under_random_noise_and_severe_overfitting() -> None:
    """Even an overparameterized MLP that memorizes 100% of random train labels yields
    calibrated V-information in [-0.01, +0.02] bits on test after D_val calibration!
    """
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    n_train, n_val, n_test = 256, 1500, 1500
    d_in = 64
    num_classes = 4

    X_train = torch.tensor(rng.normal(size=(n_train, d_in)), dtype=torch.float32)
    y_train = torch.tensor(rng.integers(0, num_classes, size=n_train), dtype=torch.long)

    X_val = torch.tensor(rng.normal(size=(n_val, d_in)), dtype=torch.float32)
    y_val = rng.integers(0, num_classes, size=n_val)

    X_test = torch.tensor(rng.normal(size=(n_test, d_in)), dtype=torch.float32)
    y_test = rng.integers(0, num_classes, size=n_test)

    # Deliberately overfit a wide MLP to 100% training accuracy with wild confident logits
    model = nn.Sequential(
        nn.Linear(d_in, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, num_classes),
    )
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(120):
        opt.zero_grad()
        loss = loss_fn(model(X_train), y_train)
        loss.backward()
        opt.step()

    with torch.no_grad():
        train_acc = float((model(X_train).argmax(dim=1) == y_train).float().mean().item())
        val_logits = model(X_val).numpy()
        test_logits = model(X_test).numpy()

    assert train_acc > 0.99, f"Expected memorized train accuracy > 0.99, got {train_acc}"

    res = compute_calibrated_v_information(
        val_logits=val_logits,
        val_labels=y_val,
        test_logits=test_logits,
        test_labels=y_test,
        num_classes=num_classes,
        n_bootstrap=500,
        seed=42,
    )

    # Uncalibrated V-info MUST be horribly negative due to overconfident memorized logits
    assert res.uncalibrated_v_info_bits < -1.0, (
        f"Expected uncalibrated V-info to be strongly negative under overfitting, got {res.uncalibrated_v_info_bits}"
    )
    # Calibrated V-info MUST stay tightly inside [-0.01, +0.02] bits!
    assert -0.01 <= res.v_info_bits <= 0.02, (
        f"Calibrated V-info out of noise bounds [-0.01, 0.02]: got {res.v_info_bits:.5f} bits "
        f"(tau*={res.tau_star:.5f})"
    )
    assert res.v_info_bits <= res.h_null_bits + 1e-6


def test_calibrated_v_info_recovers_full_entropy_on_perfect_signal() -> None:
    """On a clean 8-class signal, calibrated V-information recovers ~log2(8) = 3.0 bits."""
    rng = np.random.default_rng(123)
    num_classes = 8
    n_val, n_test = 2000, 2000
    y_val = rng.integers(0, num_classes, size=n_val)
    y_test = rng.integers(0, num_classes, size=n_test)

    # Clean discriminative logits scaled arbitrarily (testing temperature invariance)
    val_logits = np.zeros((n_val, num_classes), dtype=np.float64)
    val_logits[np.arange(n_val), y_val] = 2.0
    test_logits = np.zeros((n_test, num_classes), dtype=np.float64)
    test_logits[np.arange(n_test), y_test] = 2.0

    res = compute_calibrated_v_information(
        val_logits=val_logits,
        val_labels=y_val,
        test_logits=test_logits,
        test_labels=y_test,
        num_classes=num_classes,
        n_bootstrap=500,
        seed=123,
    )

    expected_bits = math.log2(num_classes)
    assert abs(res.h_null_bits - expected_bits) < 0.05
    assert abs(res.v_info_bits - res.h_null_bits) < 0.01
    assert res.v_info_bits <= res.h_null_bits + 1e-6
    assert res.ci_low_bits <= res.v_info_bits <= res.ci_high_bits
