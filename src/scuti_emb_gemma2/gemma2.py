"""Multimodal embeddings with `google/embeddinggemma-2` via `sentence-transformers`.

Loads the embeddinggemma-2 checkpoint from a folder and embeds text, images, audio and
video. Text is prefixed by the library; media are decoded locally (Pillow / PyAV) and
passed to the model as decoded objects. One embedding run at a time per instance.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Sequence

from .media import (
    AUDIO_TOKENS_PER_SECOND,
    IMAGE_TOKENS,
    MEDIA_MARKERS,
    VIDEO_TOKENS_PER_FRAME,
    decode_audio,
    decode_image,
    decode_video,
)
from .types import EmbedResult, Item

_log = logging.getLogger(__name__)

MODEL_ID = "google/embeddinggemma-2"
REVISION = "f9972ac22e696a105c482202646979e33e4b5a1e"
BUILDS = ("bfloat16", "float32")
DEFAULT_BUILD = "bfloat16"
DIMENSIONS = 768
DIMENSION_CHOICES = (768, 512, 256, 128)
MODALITIES = ("text", "image", "audio", "video")
DEFAULT_INSTRUCTION = "search result"

_IMAGE = "<|image|>"
_AUDIO = "<|audio|>"
_VIDEO = "<|video|>"
_TEXT_MARKERS = 2  # room for the start and end tokens the processor may add to text

_DOWNLOAD_ALLOW_PATTERNS = [
    "config.json",
    "modules.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "2_Normalize/config.json",
    "chat_template.jinja",
    "tokenizer.model",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
    "processor_config.json",
    "feature_extractor_config.json",
    "model.safetensors",
]


def _folder_path(folder: str | os.PathLike[str]) -> Path:
    try:
        return Path(folder)
    except (TypeError, ValueError) as error:
        raise ValueError("folder must be a filesystem path") from error


def _require(build: str) -> None:
    if build not in BUILDS:
        raise ValueError(f"build must be one of {', '.join(BUILDS)}, not {build!r}")


def _require_device(device: str) -> None:
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"device must be one of auto/cpu/cuda, not {device!r}")


def _require_dimensions(dimensions: int) -> None:
    if not isinstance(dimensions, int) or dimensions not in DIMENSION_CHOICES:
        raise ValueError(
            f"dimensions must be one of {', '.join(map(str, DIMENSION_CHOICES))}, not {dimensions!r}"
        )


async def download(folder: str | os.PathLike[str], build: str = DEFAULT_BUILD) -> Path:
    """Download the embeddinggemma-2 weights of `MODEL_ID` into `folder` and return `Path(folder)`.

    Only the files needed to run the model are fetched (see `_DOWNLOAD_ALLOW_PATTERNS`),
    including the module and processor config files, at `REVISION`.
    """
    _require(build)
    target = _folder_path(folder)

    def fetch() -> None:
        from huggingface_hub import snapshot_download

        snapshot_download(
            MODEL_ID,
            revision=REVISION,
            local_dir=str(target),
            allow_patterns=_DOWNLOAD_ALLOW_PATTERNS,
        )

    try:
        await asyncio.to_thread(fetch)
    except Exception as error:
        raise RuntimeError(f"Failed to download {MODEL_ID}") from error
    return target


async def _in_thread(func: Any, *args: Any) -> Any:
    """`asyncio.to_thread`, but a cancelled caller first waits for the thread, so the lock is
    never released while the model is still working."""
    task = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.wait([task])
            except asyncio.CancelledError:
                continue
        if not task.cancelled():
            task.exception()  # Observe worker failures without replacing cancellation.
        raise


def _check_weights(folder: Path) -> None:
    for name in (
        "config.json", "config_sentence_transformers.json", "modules.json",
        "sentence_bert_config.json", "processor_config.json", "chat_template.jinja",
        "1_Pooling/config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors",
    ):
        if not (folder / name).is_file():
            raise FileNotFoundError(f"Missing Gemma model file: {name}")


class Gemma2Embedder:
    """A multimodal embedder for `google/embeddinggemma-2`.

    One `asyncio.Lock` guards every call on an instance. Encoders for modalities that are
    not requested are not loaded.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str,
        build: str,
        max_length: int,
        modalities: tuple[str, ...],
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.build = build
        self.max_length = max_length
        self.modalities = modalities
        self._lock = asyncio.Lock()
        self._closed = False

    @classmethod
    async def load(
        cls,
        folder: str | os.PathLike[str],
        build: str = DEFAULT_BUILD,
        *,
        device: str = "auto",
        max_length: int = 8192,
        modalities: Sequence[str] = MODALITIES,
    ) -> "Gemma2Embedder":
        """Load the checkpoint in `folder` (offline only) and resolve the device.

        `modalities` must contain "text" and only names from `MODALITIES`; encoders for
        unused modalities are not loaded. `device` is "auto", "cpu" or "cuda". "cuda"
        without a GPU raises `RuntimeError`.
        """
        _require(build)
        _require_device(device)
        if not isinstance(max_length, int) or isinstance(max_length, bool) or not 1 <= max_length <= 8192:
            raise ValueError("max_length must be an int between 1 and 8192")
        if isinstance(modalities, str) or not isinstance(modalities, Sequence):
            raise ValueError("modalities must be a sequence of modality names")
        modals = tuple(modalities)
        if "text" not in modals or any(m not in MODALITIES for m in modals):
            raise ValueError(f"modalities must contain 'text' and only names from {MODALITIES}")
        source = _folder_path(folder)
        await asyncio.to_thread(_check_weights, source)

        def build_model() -> tuple[Any, Any, str]:
            import torch
            from sentence_transformers import SentenceTransformer
            from sentence_transformers.base.modules.normalize import Normalize

            if device == "auto":
                dev = "cuda" if torch.cuda.is_available() else "cpu"
            elif device == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("cuda requested but no GPU is available")
                dev = "cuda"
            else:
                dev = "cpu"
            dtype = torch.bfloat16 if build == "bfloat16" else torch.float32

            # Drop encoders for modalities that are not needed.
            config_kwargs: dict[str, Any] = {}
            if "image" not in modals and "video" not in modals:
                config_kwargs["vision_config"] = None
            if "audio" not in modals:
                config_kwargs["audio_config"] = None

            model = SentenceTransformer(
                str(source),
                device=dev,
                local_files_only=True,
                trust_remote_code=False,
                model_kwargs={"dtype": dtype, "use_safetensors": True},
                config_kwargs=config_kwargs,
            )
            # The pinned pipeline normalizes before encode() returns the embeddings.
            def normalize_in_float32(module: Any, args: tuple) -> None:
                features = args[0]
                features["sentence_embedding"] = features["sentence_embedding"].float()

            if isinstance(model[-1], Normalize):
                model[-1].register_forward_pre_hook(normalize_in_float32)
            model.eval()
            tokenizer = model.tokenizer
            return model, tokenizer, dev

        try:
            model, tokenizer, dev = await asyncio.to_thread(build_model)
        except Exception as error:
            raise RuntimeError("Failed to load model") from error

        return cls(model, tokenizer, dev, build, max_length, modals)

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError(
                "This Gemma2Embedder instance is unloaded; calls after unload are not allowed"
            )

    def _check_modalities(self, item: Item) -> None:
        if item.images and "image" not in self.modalities:
            raise ValueError("image modality not loaded")
        if item.audio and "audio" not in self.modalities:
            raise ValueError("audio modality not loaded")
        if item.videos and "video" not in self.modalities:
            raise ValueError("video modality not loaded")

    @staticmethod
    def _prefix_text(text: str, instruction: str | None) -> str:
        if instruction is None:
            return f"title: none | text: {text}"
        return f"task: {instruction} | query: {text}"

    async def embed(
        self,
        inputs: Sequence[str | Item],
        *,
        instruction: str | None = None,
        dimensions: int = DIMENSIONS,
        batch_size: int = 8,
    ) -> EmbedResult:
        """Embed `inputs`, returning vectors in input order.

        A `str` input is treated as `Item(text=...)`. Text-only items are truncated and counted
        in `truncated`; items with media that do not fit in `max_length` raise `ValueError`.
        """
        self._check_open()
        _require_dimensions(dimensions)
        if isinstance(inputs, str) or not isinstance(inputs, Sequence) or len(inputs) == 0:
            raise ValueError("inputs must be a non-empty sequence of str or Item")
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
            raise ValueError("batch_size must be an int >= 1")

        async with self._lock:
            self._check_open()
            try:
                return await _in_thread(self._embed, inputs, instruction, dimensions, batch_size)
            except (ValueError, FileNotFoundError, RuntimeError):
                raise
            except Exception as error:
                raise RuntimeError("Gemma2 embedding failed") from error

    def _embed(
        self, inputs: Sequence[str | Item], instruction: str | None, dimensions: int, batch_size: int
    ) -> EmbedResult:
        import numpy as np
        import torch

        if instruction is not None and (not isinstance(instruction, str) or not instruction.strip()):
            raise ValueError("instruction must be a non-blank string or None")
        items: list[Item] = []
        for inp in inputs:
            if isinstance(inp, str):
                if not inp.strip():
                    raise ValueError("text must be a non-blank string")
                items.append(Item(text=inp))
            elif isinstance(inp, Item):
                if (
                    inp.text is None
                    and not inp.images
                    and not inp.audio
                    and not inp.videos
                ):
                    raise ValueError("an item must have text or media")
                if inp.text is not None and (not isinstance(inp.text, str) or not inp.text.strip()):
                    raise ValueError("text must be a non-blank string")
                items.append(inp)
            else:
                raise ValueError("inputs must be a sequence of str or Item")

        for item in items:
            self._check_modalities(item)

        truncated = 0
        total_tokens = 0
        all_vectors: list[np.ndarray] = []
        prepared: list[dict[str, Any]] = []
        for index, item in enumerate(items):
            st_input, tokens, was_truncated = self._prepare_item(item, instruction)
            total_tokens += tokens
            truncated += was_truncated
            prepared.append(st_input)
            if len(prepared) == batch_size or index == len(items) - 1:
                try:
                    with torch.inference_mode():
                        out = self.model.encode(
                            prepared,
                            batch_size=batch_size,
                            normalize_embeddings=False,
                            processing_kwargs={
                                "video": {"do_sample_frames": False},
                                "text": {"truncation": False},
                                # the feature extractor otherwise cuts audio at 30 s without saying so
                                "audio": {"truncation": False},
                            },
                        )
                    all_vectors.append(np.asarray(out, dtype=np.float32)[:, :dimensions])
                except Exception as error:
                    raise RuntimeError("Gemma2 model encoding failed") from error
                prepared.clear()

        if all_vectors:
            vectors_arr = np.concatenate(all_vectors, axis=0)
            # Re-normalise after dimension truncation (leading values kept, then L2 again).
            norms = np.linalg.norm(vectors_arr, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            vectors_arr = vectors_arr / norms
            vectors = vectors_arr.tolist()
        else:
            vectors = []

        return EmbedResult(vectors=vectors, tokens=total_tokens, truncated=truncated)

    def _prepare_item(self, item: Item, instruction: str | None) -> tuple[dict[str, Any], int, bool]:
        for values in (item.images, item.audio, item.videos):
            if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
                raise ValueError("each media field must be a sequence of media items")

        text = self._prefix_text(item.text, instruction) if item.text is not None else ""
        for placeholder, values in ((_IMAGE, item.images), (_AUDIO, item.audio), (_VIDEO, item.videos)):
            count = text.count(placeholder)
            if count and count != len(values):
                raise ValueError(f"{placeholder} placeholders do not match the number of media items")
            if not count and values:
                text += (" " if text else "") + " ".join([placeholder] * len(values))

        media_tokens = len(item.images) * IMAGE_TOKENS
        if media_tokens + len(item.audio) + len(item.videos) * VIDEO_TOKENS_PER_FRAME > self.max_length:
            raise ValueError("media does not fit in max_length")
        has_media = bool(item.images or item.audio or item.videos)
        text_tokens = len(self.tokenizer.encode(text, add_special_tokens=False))
        # Each marker is replaced by processor-generated media tokens.
        text_tokens -= len(item.images) + len(item.audio) + len(item.videos)
        if has_media and text_tokens + media_tokens > self.max_length:
            raise ValueError("text and media do not fit in max_length")

        st_input: dict[str, Any] = {"text": text}
        if item.images:
            st_input["image"] = [decode_image(source) for source in item.images]
        for source in item.audio:
            waveform = decode_audio(source, self.max_length - text_tokens - media_tokens - MEDIA_MARKERS)
            media_tokens += MEDIA_MARKERS
            media_tokens += (len(waveform) * AUDIO_TOKENS_PER_SECOND + 15999) // 16000
            st_input.setdefault("audio", []).append({"array": waveform, "sampling_rate": 16000})
        for source in item.videos:
            if self.max_length - text_tokens - media_tokens < VIDEO_TOKENS_PER_FRAME:
                raise ValueError("video does not fit in max_length")
            frames = decode_video(source)
            media_tokens += len(frames) * VIDEO_TOKENS_PER_FRAME
            if text_tokens + media_tokens > self.max_length:
                raise ValueError("text and media do not fit in max_length")
            st_input.setdefault("video", []).append({"array": frames, "video_metadata": None})

        limit = max(1, self.max_length - _TEXT_MARKERS)
        truncated = not has_media and text_tokens > limit
        if truncated:
            encoded = self.tokenizer.encode(text, add_special_tokens=False)[:limit]
            st_input["text"] = self.tokenizer.decode(encoded)
            text_tokens = len(encoded)
        return st_input, text_tokens + media_tokens, truncated

    async def unload(self) -> None:
        """Drop the model, free GPU memory and wait for a running call to finish.

        Calls after this raise `RuntimeError`. A cancelled call does not release the lock
        while its thread is still running.
        """
        async with self._lock:  # wait for a running embedding
            self._closed = True
            self.model = None
            self.tokenizer = None
            if self.device == "cuda":
                def empty_cache() -> None:
                    import torch

                    torch.cuda.empty_cache()

                await _in_thread(empty_cache)
