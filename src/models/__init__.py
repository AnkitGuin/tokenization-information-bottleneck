"""Parameter-controlled Transformer, factorized embeddings, and V-information probes."""

from src.models.embeddings import (
    StandardEmbedding,
    RankFactorizedEmbedding,
    build_embedding,
)
from src.models.transformer import TIBTransformer, compute_backbone_param_count
from src.models.probes import evaluate_bot_probe, evaluate_layerwise_probes

__all__ = [
    "StandardEmbedding",
    "RankFactorizedEmbedding",
    "build_embedding",
    "TIBTransformer",
    "compute_backbone_param_count",
    "evaluate_bot_probe",
    "evaluate_layerwise_probes",
]
