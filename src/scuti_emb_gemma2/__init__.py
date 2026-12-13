"""Multimodal embeddings with `google/embeddinggemma-2` via `sentence-transformers`."""

from __future__ import annotations

from .gemma2 import (
    BUILDS,
    DIMENSIONS,
    DIMENSION_CHOICES,
    DEFAULT_BUILD,
    DEFAULT_INSTRUCTION,
    EmbedResult,
    Gemma2Embedder,
    MODALITIES,
    MODEL_ID,
    REVISION,
    download,
)
from .media import Media, decode_audio, decode_image, decode_video
from .types import Item

__all__ = [
    "MODEL_ID",
    "REVISION",
    "BUILDS",
    "DEFAULT_BUILD",
    "DIMENSIONS",
    "DIMENSION_CHOICES",
    "MODALITIES",
    "DEFAULT_INSTRUCTION",
    "Media",
    "Item",
    "EmbedResult",
    "Gemma2Embedder",
    "download",
    "decode_audio",
    "decode_image",
    "decode_video",
]
