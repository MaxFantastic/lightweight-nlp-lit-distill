"""Extractive literature distillation subpackage."""

from .extractor import (
    LexicalCentroidExtractor,
    NeuralExtractiveRefiner,
    cosine_similarity,
    mmr_select,
)

__all__ = [
    "cosine_similarity",
    "mmr_select",
    "LexicalCentroidExtractor",
    "NeuralExtractiveRefiner",
]
