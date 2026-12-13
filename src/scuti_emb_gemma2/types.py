"""Public data types for scuti_emb_gemma2."""

from __future__ import annotations

from dataclasses import dataclass
from os import PathLike
from typing import Sequence

Media = str | PathLike | bytes
"""A local file path or the file's raw bytes."""


@dataclass(frozen=True)
class Item:
    """One input item: optional text plus media of each kind.

    A str input to :meth:`Gemma2Embedder.embed` is treated as ``Item(text=...)``.
    """

    text: str | None = None
    images: Sequence[Media] = ()
    audio: Sequence[Media] = ()
    videos: Sequence[Media] = ()


@dataclass(frozen=True)
class EmbedResult:
    """The result of an embedding run."""

    vectors: list[list[float]]
    tokens: int
    truncated: int
