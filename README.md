# scuti_emb_gemma2

Embeddings of text, images, audio and video with Google [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) (Apache 2.0), run in your own process with `sentence-transformers`. It gives up to 768 numbers per input, normalised to length 1, all in one space, so a text query can find an image.

Run against the real model on 2026-12-13 (Windows 11, RTX 4050 Laptop 6 GB): text, images, audio and video all matched the right queries, and speech after 40 s of silence was picked up. It used up to 3.8 GB of GPU memory. Its Filipino match was weak: barely level with an unrelated English sentence. The unit tests use stand-ins.

## Install

```bash
uv add "scuti-emb-gemma2 @ git+https://github.com/ScutiModelLibraries/scuti_emb_gemma2.git"
```

For the CUDA build of `torch`, add this to **your** project's `pyproject.toml` (index settings do not carry over from a library). Without it, Windows gets a CPU-only `torch`.

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux' or sys_platform == 'win32'" }]
torchvision = [{ index = "pytorch-cu126", marker = "sys_platform == 'linux' or sys_platform == 'win32'" }]

[[tool.uv.index]]
name = "pytorch-cu126"
url = "https://download.pytorch.org/whl/cu126"
explicit = true
```

## Example

```python
import asyncio

from scuti_emb_gemma2 import DEFAULT_INSTRUCTION, Gemma2Embedder, Item, download


async def main() -> None:
    folder = await download("weights/embeddinggemma-2")  # about 1.5 GB, once
    model = await Gemma2Embedder.load(folder)

    docs = await model.embed([
        "Paris is the capital of France.",
        Item(images=["photo.jpg"]),
        Item(text="Meeting notes", audio=["meeting.wav"]),
    ])
    query = await model.embed(["a photo of a tower"], instruction=DEFAULT_INSTRUCTION)

    for vector in docs.vectors:
        print(sum(q * d for q, d in zip(query.vectors[0], vector)))

    await model.unload()


asyncio.run(main())
```

## Details

- `load(folder, build="bfloat16", device="auto", max_length=8192, modalities=("text", "image", "audio", "video"))`: leave out modalities you do not need to save memory. `float16` is not offered, because this model breaks in it.
- `embed(inputs, instruction=None, dimensions=768, batch_size=8)`: without an instruction, text is embedded as a document; with one, as a query. `dimensions` can be 768, 512, 256 or 128. Queries and documents must use the same.
- Media are local file paths or `bytes`. A string is opened as a file on this machine, so **a server must never pass a client's string here**; pass the uploaded bytes.
- Video is sampled at one frame a second, at most 32 frames over the whole clip. Its sound is not used.
- All of one input shares `max_length` tokens: about 282 per image, 142 per video frame and 25 per second of audio. Media that do not fit raise `ValueError`; long text is cut and counted in `truncated`.
- A media file is read whole into memory before it is checked, so limit upload sizes where you accept them.
- One call runs at a time per instance.
- Errors: `ValueError` bad input, `FileNotFoundError` missing weights or media file, `RuntimeError` the model failed or was unloaded.
