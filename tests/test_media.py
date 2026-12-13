import io
import wave

import pytest

np = pytest.importorskip("numpy")
av = pytest.importorskip("av")
Image = pytest.importorskip("PIL.Image")

from scuti_emb_gemma2 import decode_audio, decode_image, decode_video


def wav(seconds, rate=8000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(b"\x00\x00" * int(seconds * rate))
    return buffer.getvalue()


def video(seconds, fps=2):
    buffer = io.BytesIO()
    with av.open(buffer, "w", format="mp4") as out:
        stream = out.add_stream("mpeg4", rate=fps)
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for _ in range(seconds * fps):
            frame = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), np.uint8), format="rgb24")
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return buffer.getvalue()


def test_image(tmp_path):
    path = tmp_path / "a.png"
    Image.new("L", (4, 3)).save(path)
    assert decode_image(path).mode == "RGB" and decode_image(path.read_bytes()).size == (4, 3)
    with pytest.raises(ValueError):
        decode_image(b"not an image")


def test_audio_is_resampled_and_limited():
    samples = decode_audio(wav(2), 100)
    assert samples.dtype == np.float32 and len(samples) == pytest.approx(32000, abs=200)
    with pytest.raises(ValueError):
        decode_audio(wav(5), 100)  # 100 tokens is 4 s


def test_video_is_sampled_once_a_second_and_capped():
    assert len(decode_video(video(5))) == 5
    assert len(decode_video(video(100))) == 32


def test_strings_are_local_files_only():
    with pytest.raises(ValueError):
        decode_image("http://example.com/a.png")
    with pytest.raises(FileNotFoundError):
        decode_audio("missing.wav", 100)
