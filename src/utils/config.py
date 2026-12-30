"""Dataclass-validated YAML configuration loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


MODEL_TIERS: Dict[str, Dict[str, int]] = {
    "smoke": {"n_layers": 2, "d_model": 64, "n_heads": 4},
    "small": {"n_layers": 4, "d_model": 192, "n_heads": 6},
    "medium": {"n_layers": 6, "d_model": 384, "n_heads": 6},
}


@dataclass
class DataConfig:
    dataset_type: str = "synth_morph_ib"  # synth_morph_ib | real_tasks
    tasks: List[str] = field(default_factory=lambda: ["comp_xor"])
    n_stems: int = 128
    n_prefixes: int = 16
    n_suffixes: int = 32
    zipf_alpha: float = 1.1
    label_noise: float = 0.02
    val_size: int = 2000
    test_size: int = 2000
    ood_test_size: int = 2000
    attractor_counts: List[int] = field(default_factory=lambda: [2, 6, 10])
    force_offline: bool = True
    cache_dir: str = "data_cache"


@dataclass
class ModelConfig:
    tier: str = "small"
    n_layers: Optional[int] = None
    d_model: Optional[int] = None
    n_heads: Optional[int] = None
    dropout: float = 0.1
    embedding_type: str = "standard"  # standard | factorized | constant_param
    factorized_rank: int = 64
    target_total_params: Optional[int] = None
    depth_sweep: List[int] = field(default_factory=list)

    def resolved(self, n_layers_override: Optional[int] = None) -> Dict[str, Any]:
        base = MODEL_TIERS.get(self.tier, MODEL_TIERS["small"]).copy()
        if self.n_layers is not None:
            base["n_layers"] = self.n_layers
        if self.d_model is not None:
            base["d_model"] = self.d_model
        if self.n_heads is not None:
            base["n_heads"] = self.n_heads
        if n_layers_override is not None:
            base["n_layers"] = n_layers_override
        base["dropout"] = self.dropout
        base["embedding_type"] = self.embedding_type
        base["factorized_rank"] = self.factorized_rank
        base["target_total_params"] = self.target_total_params
        return base


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 64
    lr: float = 6e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    warmup_ratio: float = 0.1
    early_stopping_patience: int = 5
    run_lm_bpb: bool = False
    lm_epochs: int = 6
    lm_byte_budget: Optional[int] = None
    compute_layerwise: bool = False
    bootstrap_samples: int = 1000
    device: str = "auto"


@dataclass
class ExperimentConfig:
    experiment_name: str
    experiment_type: str  # exp1_sample | exp2_depth | exp3_metrics | exp4_phase | exp5_real | exp6_param | smoke
    output_dir: str = "results"
    seeds: List[int] = field(default_factory=lambda: [42, 137, 2026])
    tokenizers: List[str] = field(default_factory=lambda: ["byte", "oracle", "bpe", "ib_bpe"])
    vocab_sizes: List[int] = field(default_factory=lambda: [1024])
    sample_sizes: List[int] = field(default_factory=lambda: [1000, 5000])
    tokenizer_fit_size: int = 20000
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    extra: Dict[str, Any] = field(default_factory=dict)


def load_experiment_config(path: Path | str) -> ExperimentConfig:
    """Load and validate an ExperimentConfig from a YAML file."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    data_cfg = DataConfig(**raw.get("data", {}))
    model_cfg = ModelConfig(**raw.get("model", {}))
    train_cfg = TrainConfig(**raw.get("train", {}))

    known_top = {
        "experiment_name",
        "experiment_type",
        "output_dir",
        "seeds",
        "tokenizers",
        "vocab_sizes",
        "sample_sizes",
        "tokenizer_fit_size",
        "data",
        "model",
        "train",
        "extra",
    }
    extra = dict(raw.get("extra", {}))
    for k, v in raw.items():
        if k not in known_top:
            extra[k] = v

    return ExperimentConfig(
        experiment_name=raw["experiment_name"],
        experiment_type=raw["experiment_type"],
        output_dir=raw.get("output_dir", "results"),
        seeds=list(raw.get("seeds", [42, 137, 2026])),
        tokenizers=list(raw.get("tokenizers", ["byte", "oracle", "bpe", "ib_bpe"])),
        vocab_sizes=list(raw.get("vocab_sizes", [1024])),
        sample_sizes=list(raw.get("sample_sizes", [1000, 5000])),
        tokenizer_fit_size=int(raw.get("tokenizer_fit_size", 20000)),
        data=data_cfg,
        model=model_cfg,
        train=train_cfg,
        extra=extra,
    )
