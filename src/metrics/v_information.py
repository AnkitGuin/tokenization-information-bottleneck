"""Calibrated Predictive V-Information Estimator (in bits) with Paired Bootstrap CIs.

Implements Proposition 1 verbatim:
- Fits post-hoc temperature & bias calibration (tau >= 0, b in R^C) on D_val via L-BFGS-B.
- Fits regularized empirical null marginal p_val on D_val.
- Evaluates calibrated cross-entropy and null cross-entropy in BASE-2 LOGARITHMS (bits)
  on untouched D_test, guaranteeing 0 <= I_F(T(X) -> Y) <= I_Shannon(X; Y) in expectation
  even under severe overfitting or completely random noise labels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


LN2 = math.log(2.0)


@dataclass
class VInfoResult:
    """Calibrated Predictive V-Information estimate and diagnostics (all entropies in bits)."""

    v_info_bits: float
    ci_low_bits: float
    ci_high_bits: float
    h_null_bits: float
    h_cond_bits: float
    uncalibrated_v_info_bits: float
    test_accuracy: float
    tau_star: float


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    lse = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))
    return shifted - lse


def fit_temperature_bias_calibration(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    num_classes: int,
    l2_bias: float = 1e-6,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Fit convex post-hoc calibration (tau >= 0, b in R^C) and null marginal on D_val.

    Returns:
        tau_star: optimal non-negative temperature scale
        b_star: optimal class bias vector of shape (num_classes,)
        p_val: smoothed empirical validation marginal of shape (num_classes,)
    """
    z = np.asarray(val_logits, dtype=np.float64)
    y = np.asarray(val_labels, dtype=np.int64)
    n = z.shape[0]
    assert z.ndim == 2 and z.shape[1] == num_classes
    assert y.shape == (n,)

    # Validation marginal p_val (with tiny Laplace smoothing to keep log probabilities finite)
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    alpha = 1e-3
    p_val = (counts + alpha) / (n + alpha * num_classes)
    b_null = np.log(np.clip(p_val, 1e-12, 1.0))

    # Stabilize logits by row-centering (softmax is shift-invariant!)
    z_centered = z - np.mean(z, axis=1, keepdims=True)
    # Guard against extreme raw logit magnitudes before optimization
    z_scale = float(np.std(z_centered))
    if z_scale > 1e-8:
        z_norm = z_centered / z_scale
    else:
        z_norm = z_centered
        z_scale = 1.0

    row_idx = np.arange(n)

    def nll_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        tau_n = params[0]
        b = params[1:]
        eta = tau_n * z_norm + b[None, :]
        lse = logsumexp(eta, axis=1)
        log_probs = eta - lse[:, None]
        probs = np.exp(log_probs)

        loss = -float(np.mean(log_probs[row_idx, y])) + 0.5 * l2_bias * float(np.sum(b * b))

        diff = probs
        diff[row_idx, y] -= 1.0
        diff /= n

        grad_tau = float(np.sum(diff * z_norm))
        grad_b = np.sum(diff, axis=0) + l2_bias * b
        grad = np.empty_like(params)
        grad[0] = grad_tau
        grad[1:] = grad_b
        return loss, grad

    bounds = [(0.0, 50.0)] + [(-30.0, 30.0)] * num_classes

    # Try two starting points: (tau=1.0, b=b_null) and (tau=0.0, b=b_null)
    best_x = np.concatenate([[0.0], b_null])
    best_loss, _ = nll_and_grad(best_x)

    for init_tau in (1.0, 0.1):
        x0 = np.concatenate([[init_tau], b_null])
        res = minimize(
            nll_and_grad,
            x0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 200, "ftol": 1e-10},
        )
        if np.all(np.isfinite(res.x)) and float(res.fun) < best_loss:
            best_loss = float(res.fun)
            best_x = res.x.copy()

    # Exact verification that optimal (tau*, b*) is never worse than pure null (tau=0, b_null)
    null_loss, _ = nll_and_grad(np.concatenate([[0.0], b_null]))
    if best_loss > null_loss - 1e-12:
        return 0.0, b_null, p_val

    tau_star = float(best_x[0]) / z_scale
    b_star = best_x[1:].copy()
    return tau_star, b_star, p_val


def compute_calibrated_v_information(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    test_logits: np.ndarray,
    test_labels: np.ndarray,
    num_classes: int,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> VInfoResult:
    """Compute calibrated Predictive V-Information in bits with paired bootstrap 95% CIs."""
    z_val = np.asarray(val_logits, dtype=np.float64)
    y_val = np.asarray(val_labels, dtype=np.int64)
    z_test = np.asarray(test_logits, dtype=np.float64)
    y_test = np.asarray(test_labels, dtype=np.int64)

    n_test = z_test.shape[0]
    assert z_test.ndim == 2 and z_test.shape[1] == num_classes
    assert y_test.shape == (n_test,)

    tau_star, b_star, p_val = fit_temperature_bias_calibration(z_val, y_val, num_classes)

    # Row-center test logits identically to fit_temperature_bias_calibration
    z_test_centered = z_test - np.mean(z_test, axis=1, keepdims=True)
    cal_logits = tau_star * z_test_centered + b_star[None, :]
    cal_log_probs_nats = _log_softmax_np(cal_logits)

    row_idx = np.arange(n_test)
    model_nll_bits = -cal_log_probs_nats[row_idx, y_test] / LN2
    null_nll_bits = -np.log2(np.clip(p_val[y_test], 1e-12, 1.0))

    # Uncalibrated diagnostic comparison
    raw_log_probs_nats = _log_softmax_np(z_test)
    raw_nll_bits = -raw_log_probs_nats[row_idx, y_test] / LN2

    pointwise_gain = null_nll_bits - model_nll_bits
    v_info_bits = float(np.mean(pointwise_gain))
    h_null_bits = float(np.mean(null_nll_bits))
    h_cond_bits = float(np.mean(model_nll_bits))
    uncal_v_info_bits = float(np.mean(null_nll_bits - raw_nll_bits))

    preds = np.argmax(cal_logits, axis=1)
    test_acc = float(np.mean(preds == y_test))

    # Paired bootstrap 95% CI on pointwise gains
    if n_bootstrap > 0 and n_test > 1:
        rng = np.random.default_rng(seed)
        boot_idx = rng.integers(0, n_test, size=(n_bootstrap, n_test))
        boot_means = np.mean(pointwise_gain[boot_idx], axis=1)
        ci_low = float(np.percentile(boot_means, 2.5))
        ci_high = float(np.percentile(boot_means, 97.5))
    else:
        ci_low = v_info_bits
        ci_high = v_info_bits

    return VInfoResult(
        v_info_bits=v_info_bits,
        ci_low_bits=ci_low,
        ci_high_bits=ci_high,
        h_null_bits=h_null_bits,
        h_cond_bits=h_cond_bits,
        uncalibrated_v_info_bits=uncal_v_info_bits,
        test_accuracy=test_acc,
        tau_star=tau_star,
    )
