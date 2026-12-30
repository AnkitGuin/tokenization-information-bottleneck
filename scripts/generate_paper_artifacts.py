#!/usr/bin/env python3
"""Generate publication-quality 300 DPI PNG + vector PDF figures and booktabs LaTeX tables.

Reads results/*/metrics.jsonl cleanly for BOTH partial smoke-test runs and full
exp1..exp6 experiment suites without hardcoded row-count assumptions.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.logging_io import atomic_write_text, load_jsonl


# Clean publication styling
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

TOKENIZER_LABELS: Dict[str, str] = {
    "byte": "Byte (261)",
    "oracle": "Oracle Morpheme",
    "bpe": "Standard BPE",
    "wordpiece": "WordPiece",
    "unigram": "Unigram LM",
    "opaque_bpe": "Opaque-BPE (Adv)",
    "cognetta_dup": "Dup-BPE (Cognetta)",
    "cognetta_drop": "Drop-BPE (Cognetta)",
    "lossy_bpe": "Lossy-BPE",
    "ib_bpe": "IB-BPE (Ours)",
}

TOKENIZER_COLORS: Dict[str, str] = {
    "oracle": "#1b9e77",
    "ib_bpe": "#2b6cb0",
    "bpe": "#7570b3",
    "wordpiece": "#66a61e",
    "unigram": "#e6ab02",
    "byte": "#666666",
    "opaque_bpe": "#d95f02",
    "cognetta_dup": "#e41a1c",
    "cognetta_drop": "#b2182b",
    "lossy_bpe": "#8c510a",
}


def _save_fig(fig: plt.Figure, out_stem: Path) -> List[Path]:
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_stem.with_suffix(".pdf")
    png_path = out_stem.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return [pdf_path, png_path]


def _load_all_records(results_dir: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    if not results_dir.exists():
        return records
    for jsonl_path in sorted(results_dir.glob("*/metrics.jsonl")):
        records.extend(load_jsonl(jsonl_path))
    return records


def _safe_stat(x: np.ndarray, y: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (spearman_rho, spearman_p, kendall_tau, pearson_r) safely handling constant arrays."""
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return 0.0, 1.0, 0.0, 0.0
    sr = spearmanr(x, y)
    kt = kendalltau(x, y)
    pr = pearsonr(x, y)
    rho = 0.0 if math.isnan(sr.statistic) else float(sr.statistic)
    pval = 1.0 if math.isnan(sr.pvalue) else float(sr.pvalue)
    tau = 0.0 if math.isnan(kt.statistic) else float(kt.statistic)
    r = 0.0 if math.isnan(pr.statistic) else float(pr.statistic)
    return rho, pval, tau, r


def _plot_fig1_sample_curves(records: List[Dict[str, Any]], fig_dir: Path) -> List[Path]:
    """Fig 1: Two-panel IID vs Compositional OOD V-Information vs sample size N."""
    sub = [
        r
        for r in records
        if r.get("task_name") == "comp_xor"
        and r.get("experiment_name") in ("exp1_sample_complexity", "smoke_exp1")
    ]
    if not sub:
        sub = [r for r in records if r.get("task_name") == "comp_xor"]

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)
    panels = [
        (axes[0], "v_info_bits", "v_info_ci_low", "v_info_ci_high", "(a) IID Test Split"),
        (axes[1], "ood_v_info_bits", "ood_v_info_ci_low", "ood_v_info_ci_high", "(b) Compositional OOD Split"),
    ]

    shannon_mi = next(
        (r["analytical_shannon_mi_bits"] for r in sub if r.get("analytical_shannon_mi_bits") is not None),
        None,
    )

    for ax, metric_key, low_key, high_key, title in panels:
        grouped: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
        ci_lo_g: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
        ci_hi_g: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))

        for r in sub:
            val = r.get(metric_key)
            if val is None:
                continue
            tok = r["tokenizer"]
            n_val = int(r["sample_size"])
            grouped[tok][n_val].append(float(val))
            if r.get(low_key) is not None and r.get(high_key) is not None:
                ci_lo_g[tok][n_val].append(float(r[low_key]))
                ci_hi_g[tok][n_val].append(float(r[high_key]))

        if shannon_mi is not None:
            ax.axhline(
                shannon_mi,
                color="black",
                linestyle="--",
                linewidth=1.4,
                label=f"Analytical Shannon $I(X;Y)$ ({shannon_mi:.3f} b)",
            )

        for tok in sorted(grouped.keys()):
            ns = sorted(grouped[tok].keys())
            means = np.array([np.mean(grouped[tok][n]) for n in ns])
            if len(grouped[tok][ns[0]]) > 1:
                stds = np.array([1.96 * np.std(grouped[tok][n], ddof=1) / math.sqrt(len(grouped[tok][n])) for n in ns])
                lo, hi = means - stds, means + stds
            elif ns[0] in ci_lo_g[tok]:
                lo = np.array([np.mean(ci_lo_g[tok][n]) for n in ns])
                hi = np.array([np.mean(ci_hi_g[tok][n]) for n in ns])
            else:
                lo, hi = means, means

            color = TOKENIZER_COLORS.get(tok, "#333333")
            label = TOKENIZER_LABELS.get(tok, tok)
            ax.plot(ns, means, marker="o", linewidth=2.0, color=color, label=label)
            ax.fill_between(ns, lo, hi, color=color, alpha=0.14)

        ax.set_xscale("log")
        ax.set_xlabel("Training Examples $N$ (log scale)")
        ax.set_title(title)

    axes[0].set_ylabel(r"Calibrated $\mathcal{V}$-Information $\hat{I}_{\mathcal{F}}(T(X) \to Y)$ (bits)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), frameon=True)
    fig.suptitle("Lossless Tokenization Paradox: Usable Information Sample Curves (Theorem 1)", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, fig_dir / "fig1_lossless_paradox_sample_curves")


def _plot_fig2_layerwise(records: List[Dict[str, Any]], fig_dir: Path) -> List[Path]:
    """Fig 2: Layerwise V-Information trajectories under low vs high distractor load (Theorem 2)."""
    sub = [r for r in records if r.get("layerwise_v_info")]
    if not sub:
        # Fallback placeholder if no layerwise runs exist
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        ax.text(0.5, 0.5, "No layerwise trajectory records found.", ha="center", va="center")
        return _save_fig(fig, fig_dir / "fig2_layerwise_v_info_trajectories")

    attr_values = sorted({int(r.get("n_attractors", 4)) for r in sub})
    low_d = attr_values[0]
    high_d = attr_values[-1]
    panels_d = [low_d, high_d] if low_d != high_d else [low_d]

    fig, axes = plt.subplots(1, len(panels_d), figsize=(5.6 * len(panels_d), 4.3), sharey=True)
    if len(panels_d) == 1:
        axes = [axes]

    for ax, d_val in zip(axes, panels_d):
        d_recs = [r for r in sub if int(r.get("n_attractors", 4)) == d_val]
        # Pick maximum depth per tokenizer for cleanest full trajectory
        max_l = max(int(r["n_layers"]) for r in d_recs)
        d_recs = [r for r in d_recs if int(r["n_layers"]) == max_l]

        by_tok: Dict[str, Dict[int, List[float]]] = defaultdict(lambda: defaultdict(list))
        for r in d_recs:
            lw = r["layerwise_v_info"]
            for k, v in lw.items():
                l_idx = int(k.split("_")[1])
                by_tok[r["tokenizer"]][l_idx].append(float(v))

        for tok in sorted(by_tok.keys()):
            ls = sorted(by_tok[tok].keys())
            means = [float(np.mean(by_tok[tok][l])) for l in ls]
            color = TOKENIZER_COLORS.get(tok, "#333333")
            ax.plot(ls, means, marker="s", linewidth=2.0, color=color, label=TOKENIZER_LABELS.get(tok, tok))

        ax.set_xticks(range(0, max_l + 1))
        ax.set_xlabel(r"Transformer Layer $\ell$")
        ax.set_title(f"Attractor Load $D = {d_val}$ (Depth $L = {max_l}$)")

    axes[0].set_ylabel(r"Layerwise $\mathcal{V}$-Information $\hat{I}_{\mathcal{F}_\ell}(T(X) \to Y)$ (bits)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.10), frameon=True)
    fig.suptitle("Layerwise Usable Information Trajectories Across Fragmentation Regimes (Theorem 2)", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, fig_dir / "fig2_layerwise_v_info_trajectories")


def _plot_fig3_correlations(records: List[Dict[str, Any]], fig_dir: Path) -> Tuple[List[Path], Dict[str, Dict[str, float]]]:
    """Fig 3: 1x4 scatter of downstream V-Info vs Compression, Renyi E_2.5, MorphScore, and TAUE."""
    sub = [
        r
        for r in records
        if r.get("experiment_name") in ("exp3_metric_benchmark", "smoke_exp3")
        and r.get("intrinsic_baseline")
        and r.get("intrinsic_tib")
    ]
    if not sub:
        sub = [r for r in records if r.get("intrinsic_baseline") and r.get("intrinsic_tib")]

    # Normalize downstream V-info by task H_null (fraction of task entropy captured) so multi-task points align
    xs_comp, xs_renyi, xs_morph, xs_taue, ys_norm = [], [], [], [], []
    tib_feats: List[List[float]] = []
    tok_names: List[str] = []

    for r in sub:
        h_null = max(float(r.get("h_null_bits", 1.0)), 1e-6)
        v_norm = float(r["v_info_bits"]) / h_null
        bl = r["intrinsic_baseline"]
        tib = r["intrinsic_tib"]

        xs_comp.append(float(bl["compression_ratio"]))
        xs_renyi.append(float(bl["renyi_efficiency"]))
        xs_morph.append(float(bl["morph_score"]))
        xs_taue.append(float(tib["taue"]))
        ys_norm.append(v_norm)
        tib_feats.append([tib["clp"], tib["omr"], tib["cse"], tib["ssr"], tib["tail_deficit_n"]])
        tok_names.append(str(r["tokenizer"]))

    y_arr = np.array(ys_norm, dtype=np.float64)
    predictors = [
        ("Compression Ratio", np.array(xs_comp, dtype=np.float64)),
        (r"Rényi Efficiency $E_{2.5}$", np.array(xs_renyi, dtype=np.float64)),
        ("MorphScore (Boundary Recall)", np.array(xs_morph, dtype=np.float64)),
        ("TAUE (Ours)", np.array(xs_taue, dtype=np.float64)),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8), sharey=True)
    corr_summary: Dict[str, Dict[str, float]] = {}

    is_cognetta = np.array([t in ("cognetta_dup", "cognetta_drop") for t in tok_names])
    is_opaque = np.array([t == "opaque_bpe" for t in tok_names])
    is_normal = ~(is_cognetta | is_opaque)

    for ax, (label, x_arr) in zip(axes, predictors):
        rho, pval, tau, r_val = _safe_stat(x_arr, y_arr)
        # Out-of-fold linear R^2
        r2_oof = 0.0
        if len(y_arr) >= 6 and np.std(x_arr) > 1e-12:
            kf = KFold(n_splits=min(5, len(y_arr)), shuffle=True, random_state=42)
            preds = cross_val_predict(RidgeCV(), x_arr[:, None], y_arr, cv=kf)
            ss_res = float(np.sum((y_arr - preds) ** 2))
            ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
            r2_oof = 1.0 - ss_res / max(ss_tot, 1e-12)

        corr_summary[label] = {
            "spearman_rho": rho,
            "spearman_p": pval,
            "kendall_tau": tau,
            "pearson_r": r_val,
            "oof_r2": r2_oof,
        }

        ax.scatter(x_arr[is_normal], y_arr[is_normal], color="#2b6cb0", alpha=0.80, s=42, label="Standard / Ours")
        if np.any(is_opaque):
            ax.scatter(x_arr[is_opaque], y_arr[is_opaque], color="#d95f02", marker="^", s=60, label="Opaque-BPE (Adv)")
        if np.any(is_cognetta):
            ax.scatter(x_arr[is_cognetta], y_arr[is_cognetta], color="#e41a1c", marker="X", s=68, label="Cognetta Counterex.")

        ax.set_xlabel(label)
        ax.set_title(f"$\\rho={rho:+.2f}$, $\\tau={tau:+.2f}$\n($p={pval:.2g}$)", fontsize=9.5)

    # Also compute multivariate RidgeCV out-of-fold R^2 for 5 TIB components
    if len(y_arr) >= 8:
        X_tib = np.array(tib_feats, dtype=np.float64)
        kf = KFold(n_splits=min(5, len(y_arr)), shuffle=True, random_state=42)
        preds_tib = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 2, 15)), X_tib, y_arr, cv=kf)
        ss_res = float(np.sum((y_arr - preds_tib) ** 2))
        ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
        rho_m, p_m, tau_m, r_m = _safe_stat(preds_tib, y_arr)
        corr_summary["TIB-Components (Ridge OOF)"] = {
            "spearman_rho": rho_m,
            "spearman_p": p_m,
            "kendall_tau": tau_m,
            "pearson_r": r_m,
            "oof_r2": 1.0 - ss_res / max(ss_tot, 1e-12),
        }

    axes[0].set_ylabel(r"Normalized $\mathcal{V}$-Info $\hat{I}_{\mathcal{F}} / H(Y)$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), frameon=True)
    fig.suptitle("Predicting Downstream Usable Information Across Tokenizers & Adversarial Counterexamples", y=1.03)
    fig.tight_layout()
    return _save_fig(fig, fig_dir / "fig3_metric_correlation_scatter"), corr_summary


def _plot_fig4_phase_diagram(records: List[Dict[str, Any]], fig_dir: Path) -> List[Path]:
    """Fig 4: 2D contour/heatmap phase diagram of (|V|, N) -> V-Information with optimal ridge |V*|."""
    sub = [
        r
        for r in records
        if r.get("experiment_name") in ("exp4_vocab_phase_transition", "smoke_exp4")
        and r.get("tokenizer") in ("bpe", "ib_bpe")
    ]
    if not sub:
        sub = [r for r in records if r.get("tokenizer") in ("bpe", "ib_bpe")]

    toks_present = [t for t in ("bpe", "ib_bpe") if any(r["tokenizer"] == t for r in sub)]
    if not toks_present:
        fig, ax = plt.subplots(figsize=(6.0, 4.0))
        ax.text(0.5, 0.5, "No phase-diagram records found.", ha="center", va="center")
        return _save_fig(fig, fig_dir / "fig4_vocab_sample_phase_diagram")

    fig, axes = plt.subplots(1, len(toks_present), figsize=(5.8 * len(toks_present), 4.4), sharey=True)
    if len(toks_present) == 1:
        axes = [axes]

    for ax, tok in zip(axes, toks_present):
        t_recs = [r for r in sub if r["tokenizer"] == tok]
        vocabs = sorted({int(r["target_vocab_size"]) for r in t_recs})
        ns = sorted({int(r["sample_size"]) for r in t_recs})
        mat = np.full((len(ns), len(vocabs)), np.nan, dtype=np.float64)
        for i, n_val in enumerate(ns):
            for j, v_val in enumerate(vocabs):
                vals = [
                    float(r["v_info_bits"])
                    for r in t_recs
                    if int(r["sample_size"]) == n_val and int(r["target_vocab_size"]) == v_val
                ]
                if vals:
                    mat[i, j] = float(np.mean(vals))

        # Fill any missing cells gracefully for visualization
        valid_mean = float(np.nanmean(mat)) if np.any(np.isfinite(mat)) else 0.0
        mat_filled = np.where(np.isfinite(mat), mat, valid_mean)

        im = ax.imshow(mat_filled, origin="lower", aspect="auto", cmap="viridis")
        # Annotate cell values & mark empirical optimal |V*|(N) ridge
        opt_j = []
        for i in range(len(ns)):
            best_j = int(np.argmax(mat_filled[i]))
            opt_j.append(best_j)
            for j in range(len(vocabs)):
                val = mat_filled[i, j]
                # Contrast-aware text color so bright yellow cells stay crystal-clear
                norm_v = (val - float(np.min(mat_filled))) / max(float(np.ptp(mat_filled)), 1e-9)
                txt_col = "black" if norm_v > 0.65 else "white"
                y_off = 0.16 if j == best_j else 0.0
                ax.text(j, i + y_off, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
        ax.plot(opt_j, [i - 0.12 for i in range(len(ns))], color="#ff3b30", marker="*", markersize=11, linewidth=2.2, label=r"Optimal Ridge $|\mathcal{V}^*|(N)$")

        ax.set_xticks(range(len(vocabs)))
        ax.set_xticklabels([str(v) for v in vocabs])
        ax.set_yticks(range(len(ns)))
        ax.set_yticklabels([str(n) for n in ns])
        ax.set_xlabel(r"Target Vocabulary Size $|\mathcal{V}_T|$")
        ax.set_title(TOKENIZER_LABELS.get(tok, tok))
        ax.legend(loc="upper right", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$\mathcal{V}$-Info (bits)")

    axes[0].set_ylabel("Training Sample Budget $N$")
    fig.suptitle(r"Vocabulary Size $\times$ Sample Budget Phase Diagram (Zipfian Trade-Off)", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, fig_dir / "fig4_vocab_sample_phase_diagram")


def _plot_fig5_real_tasks(records: List[Dict[str, Any]], fig_dir: Path) -> List[Path]:
    """Fig 5: Cross-lingual & symbolic task-dependence comparison (V-Info + BPB)."""
    real_tasks = ["en_morphology", "tr_morphology", "de_compound", "agreement_attract", "arithmetic_carry"]
    sub = [r for r in records if r.get("task_name") in real_tasks]
    if not sub:
        fig, ax = plt.subplots(figsize=(7.0, 4.0))
        ax.text(0.5, 0.5, "No real-task records found.", ha="center", va="center")
        return _save_fig(fig, fig_dir / "fig5_task_dependence_radar_and_bars")

    tasks_present = [t for t in real_tasks if any(r["task_name"] == t for r in sub)]
    toks_present = sorted({r["tokenizer"] for r in sub})

    bpb_recs = [r for r in sub if r.get("bpb_test") is not None]
    n_panels = 2 if bpb_recs else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 4.4))
    if n_panels == 1:
        axes = [axes]

    ax = axes[0]
    x = np.arange(len(tasks_present))
    width = 0.78 / max(1, len(toks_present))
    for i, tok in enumerate(toks_present):
        means = []
        errs = []
        for t in tasks_present:
            vals = [float(r["v_info_bits"]) for r in sub if r["task_name"] == t and r["tokenizer"] == tok]
            means.append(float(np.mean(vals)) if vals else 0.0)
            errs.append(float(np.std(vals)) if len(vals) > 1 else 0.0)
        offset = (i - (len(toks_present) - 1) / 2.0) * width
        ax.bar(
            x + offset,
            means,
            width=width,
            yerr=errs if any(e > 0 for e in errs) else None,
            capsize=2.5,
            color=TOKENIZER_COLORS.get(tok, "#444444"),
            label=TOKENIZER_LABELS.get(tok, tok),
        )

    short_labels = {
        "en_morphology": "EN Morph",
        "tr_morphology": "TR Agglut.",
        "de_compound": "DE Comp.",
        "agreement_attract": "Agreement",
        "arithmetic_carry": "Arithmetic",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([short_labels.get(t, t) for t in tasks_present], rotation=15)
    ax.set_ylabel(r"Calibrated $\mathcal{V}$-Information (bits)")
    ax.set_title("(a) Downstream Usable Information by Task")

    if n_panels == 2:
        ax2 = axes[1]
        bpb_toks = sorted({r["tokenizer"] for r in bpb_recs})
        bpb_means = [
            float(np.mean([float(r["bpb_test"]) for r in bpb_recs if r["tokenizer"] == tok]))
            for tok in bpb_toks
        ]
        colors = [TOKENIZER_COLORS.get(tok, "#444444") for tok in bpb_toks]
        ax2.bar(range(len(bpb_toks)), bpb_means, color=colors)
        ax2.set_xticks(range(len(bpb_toks)))
        ax2.set_xticklabels([TOKENIZER_LABELS.get(tok, tok) for tok in bpb_toks], rotation=25, ha="right")
        ax2.set_ylabel("Exact Bits Per Byte (BPB, lower is better)")
        ax2.set_title("(b) Byte-Budget-Matched Causal LM BPB")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.09), frameon=True)
    fig.suptitle("Typologically Diverse Real-World NLP & Symbolic Benchmarks", y=1.02)
    fig.tight_layout()
    return _save_fig(fig, fig_dir / "fig5_task_dependence_radar_and_bars")


def _write_latex_tables(
    records: List[Dict[str, Any]],
    corr_summary: Dict[str, Dict[str, float]],
    tables_dir: Path,
) -> List[Path]:
    """Generate booktabs LaTeX tables table1_main_correlations.tex & table2_real_tasks_results.tex."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    # Table 1: Intrinsic Metric Correlations
    best_rho_key = max(corr_summary.keys(), key=lambda k: corr_summary[k]["spearman_rho"]) if corr_summary else ""
    best_r2_key = max(corr_summary.keys(), key=lambda k: corr_summary[k]["oof_r2"]) if corr_summary else ""

    t1_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Predictive power of intrinsic tokenizer metrics for downstream calibrated $\mathcal{V}$-information across tokenizer families and adversarial counterexamples.}",
        r"\label{tab:main_correlations}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Intrinsic Predictor & Spearman $\rho$ & Kendall $\tau$ & Pearson $r$ & OOF $R^2$ \\",
        r"\midrule",
    ]
    for name, stats in corr_summary.items():
        clean_name = name.replace("Rényi", r"R\'enyi")
        rho_s = f"{stats['spearman_rho']:+.3f}"
        if name == best_rho_key:
            rho_s = r"\textbf{" + rho_s + "}"
        r2_s = f"{stats['oof_r2']:+.3f}"
        if name == best_r2_key:
            r2_s = r"\textbf{" + r2_s + "}"
        t1_lines.append(
            f"{clean_name} & {rho_s} & {stats['kendall_tau']:+.3f} & {stats['pearson_r']:+.3f} & {r2_s} \\\\"
        )
    t1_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    t1_path = tables_dir / "table1_main_correlations.tex"
    atomic_write_text(t1_path, "\n".join(t1_lines))
    written.append(t1_path)

    # Table 2: Real-World Multilingual & Symbolic Results (mean +- std across seeds)
    real_tasks = ["en_morphology", "tr_morphology", "de_compound", "agreement_attract", "arithmetic_carry"]
    sub = [r for r in records if r.get("task_name") in real_tasks]
    tasks_present = [t for t in real_tasks if any(r["task_name"] == t for r in sub)]
    toks_present = sorted({r["tokenizer"] for r in sub})

    task_headers = {
        "en_morphology": "EN Morph",
        "tr_morphology": "TR Agglut.",
        "de_compound": "DE Comp.",
        "agreement_attract": "Agreement",
        "arithmetic_carry": "Arithmetic",
    }

    col_spec = "l" + "c" * max(1, len(tasks_present))
    header_cells = " & ".join(task_headers.get(t, t) for t in tasks_present) if tasks_present else "No Data"
    t2_lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Calibrated Predictive $\mathcal{V}$-Information (bits, mean $\pm$ std across seeds) on typologically diverse real NLP and symbolic reasoning tasks. Best per column bolded.}",
        r"\label{tab:real_tasks}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Tokenizer & {header_cells} \\\\",
        r"\midrule",
    ]

    # Identify column winners
    col_means: Dict[str, Dict[str, Tuple[float, float]]] = defaultdict(dict)
    for t in tasks_present:
        for tok in toks_present:
            vals = [float(r["v_info_bits"]) for r in sub if r["task_name"] == t and r["tokenizer"] == tok]
            if vals:
                col_means[t][tok] = (float(np.mean(vals)), float(np.std(vals)))

    col_best = {
        t: max(col_means[t].keys(), key=lambda k: col_means[t][k][0])
        for t in tasks_present
        if col_means[t]
    }

    for tok in toks_present:
        cells = []
        for t in tasks_present:
            if tok in col_means[t]:
                m, s = col_means[t][tok]
                cell_str = f"{m:.3f} $\\pm$ {s:.3f}"
                if col_best.get(t) == tok:
                    cell_str = r"\textbf{" + cell_str + "}"
                cells.append(cell_str)
            else:
                cells.append("--")
        row_label = TOKENIZER_LABELS.get(tok, tok)
        t2_lines.append(f"{row_label} & {' & '.join(cells)} \\\\")

    t2_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    t2_path = tables_dir / "table2_real_tasks_results.tex"
    atomic_write_text(t2_path, "\n".join(t2_lines))
    written.append(t2_path)
    return written


def generate_all_artifacts(
    results_dir: Path | str = "results",
    artifacts_dir: Path | str = "paper_artifacts",
) -> Dict[str, List[Path]]:
    """Read all results/*/metrics.jsonl and generate all 5 figures, 2 LaTeX tables, and summary report."""
    res_dir = Path(results_dir)
    art_dir = Path(artifacts_dir)
    fig_dir = art_dir / "figures"
    tab_dir = art_dir / "tables"

    records = _load_all_records(res_dir)
    if not records:
        raise FileNotFoundError(f"No metrics.jsonl records found under {res_dir}")

    fig_paths: List[Path] = []
    fig_paths.extend(_plot_fig1_sample_curves(records, fig_dir))
    fig_paths.extend(_plot_fig2_layerwise(records, fig_dir))
    f3_paths, corr_summary = _plot_fig3_correlations(records, fig_dir)
    fig_paths.extend(f3_paths)
    fig_paths.extend(_plot_fig4_phase_diagram(records, fig_dir))
    fig_paths.extend(_plot_fig5_real_tasks(records, fig_dir))

    table_paths = _write_latex_tables(records, corr_summary, tab_dir)

    # Write concise Markdown summary report
    report_lines = [
        "# Paper Artifacts Summary Report",
        "",
        f"- **Total Experiment Records Loaded:** {len(records)}",
        f"- **Figures Generated:** {len(fig_paths)} files ({len(fig_paths) // 2} PDF/PNG pairs)",
        f"- **LaTeX Tables Generated:** {len(table_paths)}",
        "",
        "## Intrinsic Predictor Correlations (vs. Normalized Downstream V-Info)",
        "",
        "| Predictor | Spearman rho | Kendall tau | Pearson r | OOF R^2 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, st in corr_summary.items():
        report_lines.append(
            f"| {name} | {st['spearman_rho']:+.4f} | {st['kendall_tau']:+.4f} | "
            f"{st['pearson_r']:+.4f} | {st['oof_r2']:+.4f} |"
        )
    report_path = art_dir / "summary_report.md"
    atomic_write_text(report_path, "\n".join(report_lines) + "\n")

    print(f"Generated {len(fig_paths)} figure files and {len(table_paths)} LaTeX tables in {art_dir}")
    return {"figures": fig_paths, "tables": table_paths, "report": [report_path]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication figures and LaTeX tables.")
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--artifacts-dir", type=str, default="paper_artifacts")
    args = parser.parse_args()
    generate_all_artifacts(args.results_dir, args.artifacts_dir)


if __name__ == "__main__":
    main()
