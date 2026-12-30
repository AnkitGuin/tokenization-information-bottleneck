#!/usr/bin/env python3
"""Unified CLI experiment runner for Experiments 1-6 and Smoke Test.

Usage:
    python scripts/run_experiment.py --config configs/exp1_sample_complexity.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure repository root is importable when invoked as a script
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

from src.data.real_tasks import REAL_TASK_NAMES, load_real_task
from src.data.schema import DatasetSplit
from src.data.synth_morph_ib import SYNTH_TASK_NAMES, SynthMorphIBGenerator
from src.metrics.baseline_intrinsic import compute_baseline_intrinsic_metrics
from src.metrics.bpb_eval import check_canonicality
from src.metrics.tib_intrinsic import compute_tib_intrinsic_metrics
from src.models.probes import evaluate_bot_probe, evaluate_layerwise_probes
from src.tokenizers import BaseTokenizer, build_tokenizer
from src.training.trainer import train_causal_lm, train_classifier
from src.utils.config import ExperimentConfig, load_experiment_config
from src.utils.logging_io import JSONLLogger
from src.utils.seeding import get_device, seed_everything


def _load_split_for_cell(
    cfg: ExperimentConfig,
    task_name: str,
    train_size: int,
    seed: int,
    n_attractors: int = 4,
) -> DatasetSplit:
    if task_name in SYNTH_TASK_NAMES:
        gen = SynthMorphIBGenerator(
            n_stems=cfg.data.n_stems,
            n_prefixes=cfg.data.n_prefixes,
            n_suffixes=cfg.data.n_suffixes,
            zipf_alpha=cfg.data.zipf_alpha,
            label_noise=cfg.data.label_noise,
            lexicon_seed=12345,
        )
        return gen.build_dataset_split(
            task_name=task_name,
            train_size=train_size,
            val_size=cfg.data.val_size,
            test_size=cfg.data.test_size,
            ood_test_size=cfg.data.ood_test_size,
            seed=seed,
            n_attractors=n_attractors,
        )
    if task_name in REAL_TASK_NAMES:
        return load_real_task(
            task_name=task_name,
            train_size=train_size,
            val_size=cfg.data.val_size,
            test_size=cfg.data.test_size,
            seed=seed,
            force_offline=cfg.data.force_offline,
            cache_dir=cfg.data.cache_dir,
        )
    raise ValueError(f"Unknown task: {task_name}")


def _fit_tokenizer_cached(
    cache: Dict[Tuple[str, int, str, int], BaseTokenizer],
    tok_name: str,
    vocab_size: int,
    task_name: str,
    split: DatasetSplit,
    cfg: ExperimentConfig,
    seed: int,
    n_attractors: int = 4,
) -> BaseTokenizer:
    eff_vocab = 261 if tok_name == "byte" else int(vocab_size)
    cache_key = (tok_name, eff_vocab, task_name, n_attractors)
    if cache_key in cache:
        return cache[cache_key]

    # Fit on a fixed corpus pool of size tokenizer_fit_size (or train split if smaller)
    if len(split.train) >= cfg.tokenizer_fit_size:
        fit_examples = split.train[: cfg.tokenizer_fit_size]
    else:
        fit_split = _load_split_for_cell(
            cfg,
            task_name=task_name,
            train_size=max(len(split.train), cfg.tokenizer_fit_size),
            seed=seed + 7777,
            n_attractors=n_attractors,
        )
        fit_examples = fit_split.train

    tok = build_tokenizer(tok_name, vocab_size=eff_vocab)
    tok.fit(
        [ex.text for ex in fit_examples],
        gold_boundaries_list=[ex.gold_boundaries for ex in fit_examples],
        morphemes_list=[[m.text for m in ex.morphemes] for ex in fit_examples],
    )
    cache[cache_key] = tok
    return tok


def evaluate_single_cell(
    cfg: ExperimentConfig,
    task_name: str,
    tok_name: str,
    vocab_size: int,
    sample_size: int,
    n_layers: int,
    n_attractors: int,
    embedding_type: str,
    seed: int,
    tokenizer_cache: Dict[Tuple[str, int, str, int], BaseTokenizer],
    device,
    run_lm: bool = False,
    compute_layerwise: bool = False,
    experiment_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one complete controlled cell and return structured JSONL record."""
    t0 = time.perf_counter()
    seed_everything(seed)

    split = _load_split_for_cell(
        cfg, task_name=task_name, train_size=sample_size, seed=seed, n_attractors=n_attractors
    )
    tok = _fit_tokenizer_cached(
        tokenizer_cache,
        tok_name=tok_name,
        vocab_size=vocab_size,
        task_name=task_name,
        split=split,
        cfg=cfg,
        seed=seed,
        n_attractors=n_attractors,
    )

    # 1. Pre-encode test set once for intrinsic metrics
    eval_examples = split.test
    encoded_eval = [
        tok.encode_with_spans(ex.text, gold_boundaries=ex.gold_boundaries) for ex in eval_examples
    ]
    baseline_metrics = compute_baseline_intrinsic_metrics(
        tok, eval_examples, encoded_outputs=encoded_eval
    )
    tib_metrics = compute_tib_intrinsic_metrics(
        tok, eval_examples, sample_budget_n=sample_size, encoded_outputs=encoded_eval
    )

    # 2. Bag-of-Tokens Probe (F_BoT)
    bot_res = evaluate_bot_probe(
        tokenizer=tok,
        train_examples=split.train,
        val_examples=split.val,
        test_examples=split.test,
        num_classes=split.num_classes,
        n_bootstrap=min(cfg.train.bootstrap_samples, 300),
        seed=seed,
    )

    # 3. End-to-End Parameter-Controlled Transformer (F_Transformer)
    model_kwargs = cfg.model.resolved(n_layers_override=n_layers)
    model_kwargs["embedding_type"] = embedding_type

    cls_res = train_classifier(
        tokenizer=tok,
        train_examples=split.train,
        val_examples=split.val,
        test_examples=split.test,
        num_classes=split.num_classes,
        model_kwargs=model_kwargs,
        device=device,
        ood_test_examples=split.ood_test,
        epochs=cfg.train.epochs,
        batch_size=cfg.train.batch_size,
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        grad_clip=cfg.train.grad_clip,
        warmup_ratio=cfg.train.warmup_ratio,
        early_stopping_patience=cfg.train.early_stopping_patience,
        bootstrap_samples=cfg.train.bootstrap_samples,
        seed=seed,
    )

    # 4. Optional Layerwise V-Information Trajectory
    layerwise_vinfo: Optional[Dict[str, float]] = None
    if compute_layerwise:
        lw_res = evaluate_layerwise_probes(
            model=cls_res.model,
            tokenizer=tok,
            train_examples=split.train,
            val_examples=split.val,
            test_examples=split.test,
            num_classes=split.num_classes,
            device=device,
            n_bootstrap=min(cfg.train.bootstrap_samples, 300),
            seed=seed,
        )
        layerwise_vinfo = {f"layer_{k}": float(v.v_info_bits) for k, v in lw_res.items()}

    # 5. Optional Raw-Byte-Budget-Matched Causal LM BPB
    bpb_test: Optional[float] = None
    canonicality_rate: Optional[float] = None
    if run_lm:
        lm_res = train_causal_lm(
            tokenizer=tok,
            train_texts=[ex.text for ex in split.train],
            test_texts=[ex.text for ex in split.test],
            model_kwargs=model_kwargs,
            device=device,
            epochs=cfg.train.lm_epochs,
            batch_size=min(cfg.train.batch_size, 32),
            lr=cfg.train.lr,
            byte_budget=cfg.train.lm_byte_budget,
            seed=seed,
        )
        bpb_test = float(lm_res.bpb_test)
        canonicality_rate = float(check_canonicality(tok, [ex.text for ex in split.test[:200]]))

    elapsed_sec = time.perf_counter() - t0
    eff_vocab = 261 if tok_name == "byte" else int(vocab_size)

    record: Dict[str, Any] = {
        "experiment_name": experiment_tag or cfg.experiment_name,
        "experiment_type": cfg.experiment_type,
        "task_name": task_name,
        "data_source": split.data_source,
        "tokenizer": tok_name,
        "is_lossless": bool(tok.is_lossless),
        "target_vocab_size": eff_vocab,
        "actual_vocab_size": int(tok.vocab_size),
        "sample_size": int(sample_size),
        "n_layers": int(n_layers),
        "d_model": int(model_kwargs["d_model"]),
        "n_attractors": int(n_attractors),
        "embedding_type": embedding_type,
        "seed": int(seed),
        "num_classes": int(split.num_classes),
        "analytical_shannon_mi_bits": split.analytical_shannon_mi_bits,
        "analytical_entropy_y_bits": split.analytical_entropy_y_bits,
        # Parameter accounting (Invariant 10)
        "embedding_params": int(cls_res.param_counts["embedding_params"]),
        "non_embedding_params": int(cls_res.param_counts["non_embedding_params"]),
        "total_params": int(cls_res.param_counts["total_params"]),
        "truncation_count": int(cls_res.truncation_count),
        # Intrinsic baseline & TIB metrics
        "intrinsic_baseline": baseline_metrics,
        "intrinsic_tib": tib_metrics,
        # Multi-family V-information (in bits)
        "bot_v_info_bits": float(bot_res.v_info_bits),
        "bot_test_acc": float(bot_res.test_accuracy),
        "v_info_bits": float(cls_res.v_info_test.v_info_bits),
        "v_info_ci_low": float(cls_res.v_info_test.ci_low_bits),
        "v_info_ci_high": float(cls_res.v_info_test.ci_high_bits),
        "h_null_bits": float(cls_res.v_info_test.h_null_bits),
        "h_cond_bits": float(cls_res.v_info_test.h_cond_bits),
        "test_accuracy": float(cls_res.v_info_test.test_accuracy),
        "tau_star": float(cls_res.v_info_test.tau_star),
        "ood_v_info_bits": (
            float(cls_res.v_info_ood.v_info_bits) if cls_res.v_info_ood is not None else None
        ),
        "ood_v_info_ci_low": (
            float(cls_res.v_info_ood.ci_low_bits) if cls_res.v_info_ood is not None else None
        ),
        "ood_v_info_ci_high": (
            float(cls_res.v_info_ood.ci_high_bits) if cls_res.v_info_ood is not None else None
        ),
        "ood_test_accuracy": (
            float(cls_res.v_info_ood.test_accuracy) if cls_res.v_info_ood is not None else None
        ),
        "layerwise_v_info": layerwise_vinfo,
        "bpb_test": bpb_test,
        "canonicality_rate": canonicality_rate,
        "epochs_trained": int(cls_res.epochs_trained),
        "elapsed_sec": float(elapsed_sec),
    }
    return record


def run_experiment_from_config(cfg: ExperimentConfig, resume: bool = True) -> Path:
    """Execute all grid cells defined by cfg with resume support."""
    device = get_device(cfg.train.device)
    out_dir = Path(cfg.output_dir) / cfg.experiment_name
    logger = JSONLLogger(out_dir)

    key_fields = (
        "task_name",
        "tokenizer",
        "target_vocab_size",
        "sample_size",
        "n_layers",
        "n_attractors",
        "embedding_type",
        "seed",
    )
    completed = logger.completed_keys(key_fields) if resume else set()

    # Build grid of cells cleanly
    depths = cfg.model.depth_sweep if cfg.model.depth_sweep else [cfg.model.resolved()["n_layers"]]
    emb_types = (
        ["standard", "constant_param"]
        if cfg.experiment_type == "exp6_param"
        else [cfg.model.embedding_type]
    )

    cells: List[Tuple[str, str, int, int, int, int, str, int]] = []
    seen_cells: set[Tuple[str, str, int, int, int, int, str, int]] = set()

    for task_name in cfg.data.tasks:
        attr_list = cfg.data.attractor_counts if task_name == "long_agree" else [4]
        for n_attr in attr_list:
            for sample_size in cfg.sample_sizes:
                for tok_name in cfg.tokenizers:
                    v_list = [261] if tok_name == "byte" else cfg.vocab_sizes
                    for vocab_size in v_list:
                        for n_layers in depths:
                            for emb_type in emb_types:
                                for seed in cfg.seeds:
                                    cell = (
                                        task_name,
                                        tok_name,
                                        int(vocab_size),
                                        int(sample_size),
                                        int(n_layers),
                                        int(n_attr),
                                        emb_type,
                                        int(seed),
                                    )
                                    if cell not in seen_cells:
                                        seen_cells.add(cell)
                                        cells.append(cell)

    tokenizer_cache: Dict[Tuple[str, int, str, int], BaseTokenizer] = {}
    total = len(cells)
    print(f"[{cfg.experiment_name}] Running {total} cells on device={device} (already done: {len(completed)})")

    for idx, cell in enumerate(cells, start=1):
        if cell in completed:
            continue
        task_name, tok_name, vocab_size, sample_size, n_layers, n_attr, emb_type, seed = cell
        record = evaluate_single_cell(
            cfg=cfg,
            task_name=task_name,
            tok_name=tok_name,
            vocab_size=vocab_size,
            sample_size=sample_size,
            n_layers=n_layers,
            n_attractors=n_attr,
            embedding_type=emb_type,
            seed=seed,
            tokenizer_cache=tokenizer_cache,
            device=device,
            run_lm=cfg.train.run_lm_bpb,
            compute_layerwise=cfg.train.compute_layerwise,
        )
        logger.log(record)
        print(
            f"  [{idx}/{total}] task={task_name} tok={tok_name} |V|={record['actual_vocab_size']} "
            f"N={sample_size} L={n_layers} -> V-info={record['v_info_bits']:.3f}b "
            f"TAUE={record['intrinsic_tib']['taue']:.3f} ({record['elapsed_sec']:.1f}s)"
        )

    csv_path = logger.export_summary_csv()
    print(f"[{cfg.experiment_name}] Complete. Logs: {logger.path}, CSV: {csv_path}")
    return logger.path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a TIB experiment from YAML config.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--no-resume", action="store_true", help="Re-run all cells ignoring existing logs.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cpu/cuda/mps/auto).")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    if args.device is not None:
        cfg.train.device = args.device
    run_experiment_from_config(cfg, resume=not args.no_resume)


if __name__ == "__main__":
    main()
