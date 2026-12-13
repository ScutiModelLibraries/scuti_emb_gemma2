import asyncio
import re
import sys
import types

import numpy as np
import pytest

from scuti_emb_gemma2 import Gemma2Embedder, Item, gemma2

FILES = (
    "config.json", "config_sentence_transformers.json", "modules.json", "sentence_bert_config.json",
    "processor_config.json", "chat_template.jinja", "1_Pooling/config.json", "tokenizer_config.json",
    "tokenizer.json", "model.safetensors",
)


class Tokenizer:
    """One token per character; a media placeholder is one token."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) if len(c) == 1 else 0 for c in re.findall(r"<\|\w+\|>|.", text)]

    def decode(self, ids):
        return "".join(map(chr, ids))


class Model:
    """Embeds an input as (length of its text, 0, ..., 0, 1) over 768 numbers."""

    calls: list = []
    loaded: dict = {}
    fail = False

    def __init__(self, path, **kwargs):
        assert kwargs["local_files_only"] and not kwargs["trust_remote_code"]
        Model.loaded = kwargs
        self.tokenizer = Tokenizer()

    def __getitem__(self, index):
        return None

    def eval(self):
        return self

    def encode(self, inputs, *, batch_size, normalize_embeddings, processing_kwargs):
        if Model.fail:
            raise KeyError("engine")
        Model.calls.append((list(inputs), processing_kwargs))
        out = np.zeros((len(inputs), 768), dtype=np.float32)
        out[:, 0] = [len(i["text"]) for i in inputs]
        out[:, -1] = 1
        return out


@pytest.fixture(autouse=True)
def fakes(monkeypatch, tmp_path):
    Model.calls, Model.loaded, Model.fail = [], {}, False
    normalize = types.SimpleNamespace(Normalize=type("Normalize", (), {}))
    for name, module in (
        ("sentence_transformers", types.SimpleNamespace(SentenceTransformer=Model)),
        ("sentence_transformers.base", types.SimpleNamespace()),
        ("sentence_transformers.base.modules", types.SimpleNamespace()),
        ("sentence_transformers.base.modules.normalize", normalize),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(gemma2, "decode_image", lambda source: "image")
    monkeypatch.setattr(gemma2, "decode_audio", lambda source, max_tokens: np.zeros(16000, np.float32))
    monkeypatch.setattr(gemma2, "decode_video", lambda source: ["frame", "frame"])
    for name in FILES:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text("x")


def sent():
    return [item for inputs, _ in Model.calls for item in inputs]


def test_prefixes_placeholders_and_media_tokens(tmp_path):
    async def run():
        model = await Gemma2Embedder.load(tmp_path, device="cpu")
        await model.embed(["doc"])
        await model.embed(["q"], instruction="search result")
        assert [i["text"] for i in sent()] == ["title: none | text: doc", "task: search result | query: q"]

        Model.calls = []
        out = await model.embed([Item(images=("a", "b")), Item(audio=("a",)), Item(videos=("v",))])
        assert [i["text"] for i in sent()] == ["<|image|> <|image|>", "<|audio|>", "<|video|>"]
        assert sent()[1]["audio"][0]["sampling_rate"] == 16000
        assert sent()[2]["video"][0]["array"] == ["frame", "frame"]
        assert out.tokens == 2 * 282 + (25 + 2) + 2 * 142 + 1 and out.truncated == 0

        kwargs = Model.calls[0][1]
        assert kwargs["audio"] == {"truncation": False}  # no silent 30 s cut
        assert kwargs["text"] == {"truncation": False}
        with pytest.raises(ValueError):
            await model.embed([Item(text="<|image|> <|image|>", images=("a",))])

    asyncio.run(run())


def test_batches_dimensions_and_limits(tmp_path):
    async def run():
        model = await Gemma2Embedder.load(tmp_path, device="cpu", max_length=1000)
        out = await model.embed(["a", "bbb", "c" * 2000], batch_size=2, dimensions=128)
        assert [len(inputs) for inputs, _ in Model.calls] == [2, 1]
        assert len(out.vectors[0]) == 128 and out.truncated == 1
        assert len(sent()[2]["text"]) == 998  # room left for start and end tokens
        assert all(np.linalg.norm(v) == pytest.approx(1, abs=1e-6) for v in out.vectors)
        with pytest.raises(ValueError):
            await model.embed([Item(images=("a",) * 4)])  # 1,128 media tokens do not fit
        with pytest.raises(ValueError):
            await model.embed([Item(text="t" * 900, images=("a",))])

    asyncio.run(run())


def test_load_errors_and_unload(tmp_path):
    async def run():
        with pytest.raises(FileNotFoundError):
            await Gemma2Embedder.load(tmp_path / "none", device="cpu")
        for bad in ({"device": "gpu"}, {"max_length": 9000}, {"modalities": ("image",)}, {"build": "float16"}):
            with pytest.raises(ValueError):
                await Gemma2Embedder.load(tmp_path, **bad)
        model = await Gemma2Embedder.load(tmp_path, device="cpu", modalities=("text",))
        assert Model.loaded["config_kwargs"] == {"vision_config": None, "audio_config": None}
        for bad in ("text", [], [" "], [Item()], [Item(images=("a",))], [5]):
            with pytest.raises(ValueError):
                await model.embed(bad)
        for extra in ({"dimensions": 100}, {"batch_size": 0}, {"instruction": " "}):
            with pytest.raises(ValueError):
                await model.embed(["a"], **extra)
        Model.fail = True
        with pytest.raises(RuntimeError):
            await model.embed(["a"])
        await model.unload()
        with pytest.raises(RuntimeError):
            await model.embed(["a"])

    asyncio.run(run())
