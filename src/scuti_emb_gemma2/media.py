"""Decode media files into objects the model can consume.

Images are decoded with Pillow (RGB). Audio is decoded with PyAV to mono 16 kHz
float32 samples. Video is decoded with PyAV to frames sampled at one per second,
at most 32 frames spread over the whole clip.

Strings are treated as local file paths only: nothing is ever fetched from a URL
and PyAV is opened from a local file or from in-memory bytes only.
"""

from __future__ import annotations

from io import BytesIO
import math
import warnings
from os import PathLike, fspath

Media = str | PathLike | bytes
"""A local file path or the file's raw bytes."""

# Budget accounting documented on the google/embeddinggemma-2 model card:
# text = 1 token per subword, image = 280 tokens, video frame = 140 tokens,
# audio = 25 tokens per second. All modalities share an 8,192 token window.
# The processor also wraps each image, frame and clip in a start and an end token.
AUDIO_TOKENS_PER_SECOND = 25
MEDIA_MARKERS = 2
IMAGE_TOKENS = 280 + MEDIA_MARKERS
VIDEO_TOKENS_PER_FRAME = 140 + MEDIA_MARKERS
MAX_VIDEO_FRAMES = 32


def _read_media(media: Media) -> tuple[bytes, str]:
    """Resolve a :class:`Media` value to raw bytes.

    A string is always a local file path (never a URL). Raises
    :class:`FileNotFoundError` when the file is missing.
    """
    from pathlib import Path

    if isinstance(media, bytes):
        return media, "<bytes>"
    if not isinstance(media, (str, PathLike)):
        raise ValueError("media must be a local file path or bytes")
    try:
        name = fspath(media)
    except TypeError as error:
        raise ValueError("media path must be a string") from error
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError("media path must be a non-empty string without NUL bytes")
    if "://" in name or name.replace("\\", "/").startswith("//"):
        raise ValueError("media URLs and UNC or device paths are not supported")
    path = Path(name)
    if not path.is_file():
        raise FileNotFoundError("Media file not found")
    return path.read_bytes(), "<file>"


def decode_image(media: Media) -> object:  # PIL.Image.Image in RGB mode
    """Decode an image file or bytes to a Pillow image in RGB mode.

    Raises :class:`FileNotFoundError` for a missing path and
    :class:`ValueError` when the file cannot be decoded or is a decompression
    bomb.
    """
    from PIL import Image

    data, source = _read_media(media)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data)) as image:
                return image.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ValueError(f"Image {source!r} is a decompression bomb") from exc
    except Image.DecompressionBombWarning as exc:
        raise ValueError(f"Image {source!r} is a decompression bomb") from exc
    except Exception as exc:  # UnidentifiedImageError, truncated/corrupt files
        raise ValueError(f"Cannot decode image {source!r}") from exc


def _deny_external_media(url: str, flags: int, options: dict) -> None:
    raise OSError("external media references are not supported")


def decode_audio(media: Media, max_tokens: int) -> object:  # numpy NDArray[np.float32]
    """Decode audio file or bytes to mono 16 kHz float32 samples.

    Stops decoding as soon as the audio exceeds ``max_tokens`` worth of audio
    (25 tokens per second) and raises :class:`ValueError`. Raises
    :class:`FileNotFoundError` for a missing path and :class:`ValueError` when
    the audio cannot be decoded.
    """
    import av
    import numpy as np

    SAMPLE_RATE = 16000
    max_samples = max_tokens * SAMPLE_RATE // AUDIO_TOKENS_PER_SECOND
    if max_samples <= 0:
        raise ValueError("audio does not fit in max_length")

    data, source = _read_media(media)
    try:
        container = av.open(BytesIO(data), io_open=_deny_external_media)
    except (av.error.FFmpegError, OSError) as exc:
        raise ValueError(f"Cannot decode audio {source!r}") from exc
    try:
        if not container.streams.audio:
            raise ValueError(f"Audio {source!r} holds no audio stream")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
        chunks: list = []
        samples = 0

        def collect(outputs) -> None:
            nonlocal samples
            for output in outputs:
                samples += output.samples
                if samples > max_samples:
                    raise ValueError("audio does not fit in max_length")
                if output.samples:
                    chunks.append(output.to_ndarray()[0])

        try:
            for frame in container.decode(audio=0):
                collect(resampler.resample(frame))
            collect(resampler.resample(None))
        except (av.error.FFmpegError, OSError) as exc:
            raise ValueError(f"Cannot decode audio {source!r}") from exc
    finally:
        container.close()
    if not chunks:
        raise ValueError(f"Audio {source!r} holds no frames")
    return np.concatenate(chunks)


def decode_video(media: Media, max_frames: int = MAX_VIDEO_FRAMES) -> list[object]:  # list[np.ndarray]
    """Decode a video file or bytes to frames sampled at 1 per second.

    At most ``max_frames`` frames are returned, spread over the whole clip when
    the clip is longer than ``max_frames`` seconds. Raises
    :class:`FileNotFoundError` for a missing path and :class:`ValueError` when
    the video cannot be decoded or holds no frames.
    """
    import av

    if not isinstance(max_frames, int) or isinstance(max_frames, bool) or not 1 <= max_frames <= MAX_VIDEO_FRAMES:
        raise ValueError("max_frames must be an integer between 1 and 32")
    data, source = _read_media(media)
    try:
        container = av.open(BytesIO(data), io_open=_deny_external_media)
    except (av.error.FFmpegError, OSError) as exc:
        raise ValueError(f"Cannot decode video {source!r}") from exc
    try:
        if not container.streams.video:
            raise ValueError(f"Video {source!r} holds no video stream")
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration and stream.time_base else 0.0
        if not duration and container.duration:
            duration = container.duration / av.time_base
        count = max(1, math.ceil(duration))
        spread = count > max_frames
        step = max(1.0, (count - 1) / max(1, max_frames - 1)) if spread else 1.0
        target = min(count, max_frames) if duration > 0 else max_frames

        frames: list[object] = []
        origin = None
        last_frame = None
        last_sampled = None
        next_time = 0.0
        try:
            for frame in container.decode(video=0):
                if frame.time is None:
                    raise ValueError("Video frames must have timestamps")
                if origin is None:
                    origin = frame.time
                elapsed = frame.time - origin
                last_frame = frame
                if elapsed >= next_time:
                    frames.append(frame.to_ndarray(format="rgb24"))
                    last_sampled = frame
                    next_time = (math.floor(elapsed / step) + 1) * step
                    if len(frames) >= target:
                        break
            if spread and len(frames) < target and last_frame is not None and last_frame is not last_sampled:
                frames.append(last_frame.to_ndarray(format="rgb24"))
        except (av.error.FFmpegError, OSError) as exc:
            raise ValueError(f"Cannot decode video {source!r}") from exc
        if not frames:
            raise ValueError(f"Video {source!r} holds no frames")
        return frames[:target]
    finally:
        container.close()
