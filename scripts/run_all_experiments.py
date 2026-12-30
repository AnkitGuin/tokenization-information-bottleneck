#!/usr/bin/env python3
"""Orchestrate Experiments 1-6 sequentially with resume support and artifact generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.generate_paper_artifacts import generate_all_artifacts
from scripts.run_experiment import run_experiment_from_config
from src.utils.config import load_experiment_config

DEFAULT_CONFIGS = [
    "configs/exp1_sample_complexity.yaml",
    "configs/exp2_depth_fragmentation.yaml",
    "configs/exp3_metric_benchmark.yaml",
    "configs/exp4_vocab_phase_transition.yaml",
    "configs/exp5_real_multilingual.yaml",
    "configs/exp6_param_invariance.yaml",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Experiments 1-6 sequentially with resume support.")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_CONFIGS,
        help="List of YAML config paths to execute.",
    )
    parser.add_argument("--no-resume", action="store_true", help="Disable resume from existing JSONL logs.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device.")
    parser.add_argument("--results-dir", type=str, default="results", help="Root results directory.")
    parser.add_argument("--artifacts-dir", type=str, default="paper_artifacts", help="Output artifacts directory.")
    args = parser.parse_args()

    for cfg_path in args.configs:
        cfg = load_experiment_config(ROOT_DIR / cfg_path)
        cfg.output_dir = args.results_dir
        if args.device is not None:
            cfg.train.device = args.device
        run_experiment_from_config(cfg, resume=not args.no_resume)

    generate_all_artifacts(results_dir=ROOT_DIR / args.results_dir, artifacts_dir=ROOT_DIR / args.artifacts_dir)


if __name__ == "__main__":
    main()
