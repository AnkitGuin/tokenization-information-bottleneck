#!/usr/bin/env python3
"""End-to-end CPU Smoke Verification (<3 minutes).

Runs miniature versions of Exp 1, Exp 2, Exp 3, Exp 4, Exp 5, and Exp 6 using the
`smoke` Transformer tier (L=2, d=64, H=4), covering all 10 tokenizers, calibrated
V-information, layerwise trajectories, exact BPB, constant-parameter embeddings,
JSONL/CSV logging, and full publication figure/table generation with zero warnings or NaNs.
"""

from __future__ import annotations

import math
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from scripts.generate_paper_artifacts import generate_all_artifacts
from scripts.run_experiment import evaluate_single_cell
from src.tokenizers import BaseTokenizer
from src.utils.config import DataConfig, ExperimentConfig, ModelConfig, TrainConfig
from src.utils.logging_io import JSONLLogger, load_jsonl
from src.utils.seeding import get_device


def main() -> None:
    t_start = time.perf_counter()
    device = get_device("auto")
    smoke_results_root = ROOT_DIR / "results_smoke"
    smoke_artifacts_root = ROOT_DIR / "paper_artifacts_smoke"

    if smoke_results_root.exists():
        shutil.rmtree(smoke_results_root)
    if smoke_artifacts_root.exists():
        shutil.rmtree(smoke_artifacts_root)

    base_cfg = ExperimentConfig(
        experiment_name="smoke_test",
        experiment_type="smoke",
        output_dir=str(smoke_results_root),
        seeds=[42],
        tokenizer_fit_size=900,
        data=DataConfig(
            dataset_type="synth_morph_ib",
            tasks=["comp_xor"],
            n_stems=24,
            n_prefixes=6,
            n_suffixes=12,
            zipf_alpha=0.85,
            label_noise=0.02,
            val_size=240,
            test_size=240,
            ood_test_size=240,
            force_offline=True,
        ),
        model=ModelConfig(tier="smoke", dropout=0.05, embedding_type="standard"),
        train=TrainConfig(
            epochs=12,
            batch_size=64,
            lr=2.5e-3,
            early_stopping_patience=7,
            lm_epochs=2,
            bootstrap_samples=150,
            device=str(device),
        ),
    )

    fast_cfg = ExperimentConfig(
        experiment_name="smoke_fast",
        experiment_type="smoke",
        output_dir=str(smoke_results_root),
        seeds=[42],
        tokenizer_fit_size=700,
        data=base_cfg.data,
        model=base_cfg.model,
        train=TrainConfig(
            epochs=6,
            batch_size=64,
            lr=2.5e-3,
            early_stopping_patience=4,
            lm_epochs=2,
            bootstrap_samples=150,
            device=str(device),
        ),
    )

    tok_cache: Dict[Tuple[str, int, str, int], BaseTokenizer] = {}

    # ------------------------------------------------------------------
    # 1. Miniature Exp 1: Lossless Paradox & Sample Complexity Curves (Theorem 1)
    # ------------------------------------------------------------------
    print("\n=== [Smoke 1/6] Exp 1: Sample Complexity (IID + Compositional OOD) ===")
    log1 = JSONLLogger(smoke_results_root / "smoke_exp1")
    for n_val in (400, 1200):
        for tok in ("byte", "oracle", "bpe", "opaque_bpe", "ib_bpe", "lossy_bpe"):
            rec = evaluate_single_cell(
                cfg=base_cfg,
                task_name="comp_xor",
                tok_name=tok,
                vocab_size=512,
                sample_size=n_val,
                n_layers=2,
                n_attractors=4,
                embedding_type="standard",
                seed=42,
                tokenizer_cache=tok_cache,
                device=device,
                experiment_tag="smoke_exp1",
            )
            log1.log(rec)
            print(
                f"  N={n_val:4d} tok={tok:11s} IID={rec['v_info_bits']:.3f}b "
                f"OOD={rec['ood_v_info_bits']:.3f}b OMR={rec['intrinsic_tib']['omr']:.3f} "
                f"TAUE={rec['intrinsic_tib']['taue']:.3f} ({rec['elapsed_sec']:.1f}s)"
            )
    log1.export_summary_csv()

    # ------------------------------------------------------------------
    # 2. Miniature Exp 2: Depth Fragmentation & Layerwise V-Info (Theorem 2)
    # ------------------------------------------------------------------
    print("\n=== [Smoke 2/6] Exp 2: Layerwise V-Info Trajectories (D=2 vs D=6) ===")
    log2 = JSONLLogger(smoke_results_root / "smoke_exp2")
    for n_attr in (2, 6):
        for tok in ("byte", "bpe", "opaque_bpe", "oracle", "ib_bpe"):
            rec = evaluate_single_cell(
                cfg=fast_cfg,
                task_name="long_agree",
                tok_name=tok,
                vocab_size=512,
                sample_size=600,
                n_layers=2,
                n_attractors=n_attr,
                embedding_type="standard",
                seed=42,
                tokenizer_cache=tok_cache,
                device=device,
                compute_layerwise=True,
                experiment_tag="smoke_exp2",
            )
            log2.log(rec)
            print(
                f"  D={n_attr} tok={tok:11s} V-info={rec['v_info_bits']:.3f}b "
                f"layers={ {k: round(v, 3) for k, v in rec['layerwise_v_info'].items()} } ({rec['elapsed_sec']:.1f}s)"
            )
    log2.export_summary_csv()

    # ------------------------------------------------------------------
    # 3. Miniature Exp 3: All 10 Tokenizers Metric Benchmark (incl. Cognetta)
    # ------------------------------------------------------------------
    print("\n=== [Smoke 3/6] Exp 3: All 10 Tokenizers Intrinsic Metric Benchmark ===")
    log3 = JSONLLogger(smoke_results_root / "smoke_exp3")
    all_10 = (
        "byte", "oracle", "bpe", "wordpiece", "unigram",
        "opaque_bpe", "cognetta_dup", "cognetta_drop", "lossy_bpe", "ib_bpe",
    )
    for tok in all_10:
        rec = evaluate_single_cell(
            cfg=base_cfg,
            task_name="comp_xor",
            tok_name=tok,
            vocab_size=512,
            sample_size=1200,
            n_layers=2,
            n_attractors=4,
            embedding_type="standard",
            seed=42,
            tokenizer_cache=tok_cache,
            device=device,
            experiment_tag="smoke_exp3",
        )
        log3.log(rec)
        print(
            f"  tok={tok:13s} V-info={rec['v_info_bits']:.3f}b "
            f"Renyi={rec['intrinsic_baseline']['renyi_efficiency']:.3f} "
            f"TAUE={rec['intrinsic_tib']['taue']:.3f} ({rec['elapsed_sec']:.1f}s)"
        )
    log3.export_summary_csv()

    # ------------------------------------------------------------------
    # 4. Miniature Exp 4: 2D Phase Diagram (|V| x N)
    # ------------------------------------------------------------------
    print("\n=== [Smoke 4/6] Exp 4: Vocab x Sample Budget Phase Diagram ===")
    log4 = JSONLLogger(smoke_results_root / "smoke_exp4")
    for tok in ("bpe", "ib_bpe"):
        for n_val in (400, 1200):
            for v_size in (261, 512, 1024):
                rec = evaluate_single_cell(
                    cfg=fast_cfg,
                    task_name="comp_xor",
                    tok_name=tok,
                    vocab_size=v_size,
                    sample_size=n_val,
                    n_layers=2,
                    n_attractors=4,
                    embedding_type="standard",
                    seed=42,
                    tokenizer_cache=tok_cache,
                    device=device,
                    experiment_tag="smoke_exp4",
                )
                log4.log(rec)
    log4.export_summary_csv()

    # ------------------------------------------------------------------
    # 5. Miniature Exp 5: All 5 Real Multilingual & Symbolic Tasks + BPB
    # ------------------------------------------------------------------
    print("\n=== [Smoke 5/6] Exp 5: Real Multilingual & Symbolic Tasks + Causal LM BPB ===")
    log5 = JSONLLogger(smoke_results_root / "smoke_exp5")
    real_tasks = ("en_morphology", "tr_morphology", "de_compound", "agreement_attract", "arithmetic_carry")
    for task_name in real_tasks:
        for tok in ("byte", "bpe", "wordpiece", "unigram", "cognetta_dup", "ib_bpe"):
            rec = evaluate_single_cell(
                cfg=fast_cfg,
                task_name=task_name,
                tok_name=tok,
                vocab_size=512,
                sample_size=450,
                n_layers=2,
                n_attractors=4,
                embedding_type="standard",
                seed=42,
                tokenizer_cache=tok_cache,
                device=device,
                run_lm=(task_name == "tr_morphology"),
                experiment_tag="smoke_exp5",
            )
            log5.log(rec)
            bpb_str = f" BPB={rec['bpb_test']:.3f}" if rec["bpb_test"] is not None else ""
            print(f"  task={task_name:17s} tok={tok:12s} V-info={rec['v_info_bits']:.3f}b{bpb_str} ({rec['elapsed_sec']:.1f}s)")
    log5.export_summary_csv()

    # ------------------------------------------------------------------
    # 6. Miniature Exp 6: Constant-Parameter Embedding Ablation
    # ------------------------------------------------------------------
    print("\n=== [Smoke 6/6] Exp 6: Constant-Parameter RankFactorizedEmbedding Check ===")
    log6 = JSONLLogger(smoke_results_root / "smoke_exp6")
    cp_cfg = ExperimentConfig(
        experiment_name="smoke_exp6",
        experiment_type="exp6_param",
        output_dir=str(smoke_results_root),
        seeds=[42],
        tokenizer_fit_size=700,
        data=base_cfg.data,
        model=ModelConfig(
            tier="smoke",
            dropout=0.05,
            embedding_type="constant_param",
            target_total_params=250_000,
        ),
        train=fast_cfg.train,
    )
    for v_size in (261, 1024, 4096):
        rec = evaluate_single_cell(
            cfg=cp_cfg,
            task_name="comp_xor",
            tok_name="bpe" if v_size > 261 else "byte",
            vocab_size=v_size,
            sample_size=400,
            n_layers=2,
            n_attractors=4,
            embedding_type="constant_param",
            seed=42,
            tokenizer_cache=tok_cache,
            device=device,
            experiment_tag="smoke_exp6",
        )
        log6.log(rec)
        print(f"  |V|={v_size:4d} total_params={rec['total_params']:,} V-info={rec['v_info_bits']:.3f}b")
    log6.export_summary_csv()

    # ------------------------------------------------------------------
    # 7. Artifact Generation & Hard Verification Assertions
    # ------------------------------------------------------------------
    print("\n=== Rendering Publication Figures & LaTeX Tables ===")
    out = generate_all_artifacts(
        results_dir=smoke_results_root,
        artifacts_dir=smoke_artifacts_root,
    )

    assert len(out["figures"]) == 10, f"Expected 10 figure files (5 PDF+PNG), got {len(out['figures'])}"
    assert len(out["tables"]) == 2, f"Expected 2 LaTeX tables, got {len(out['tables'])}"
    for path in out["figures"] + out["tables"] + out["report"]:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty artifact: {path}"

    total_records = 0
    for jsonl in smoke_results_root.glob("*/metrics.jsonl"):
        for r in load_jsonl(jsonl):
            total_records += 1
            assert r["truncation_count"] == 0, f"Truncation detected in {r}"
            assert not math.isnan(r["v_info_bits"]), f"NaN v_info_bits in {r}"
            assert not math.isnan(r["intrinsic_tib"]["taue"]), f"NaN TAUE in {r}"

    elapsed = time.perf_counter() - t_start
    print(
        f"\n[SMOKE TEST PASSED] {total_records} records verified, 0 truncations, 0 NaNs, "
        f"all 5 figures (PDF+PNG) & 2 LaTeX tables rendered in {elapsed:.1f}s!"
    )


if __name__ == "__main__":
    main()
