# scuti_emb_gemma2

Multimodal embeddings with `google/embeddinggemma-2` via `sentence-transformers`. It is a library,
not a service: no web server, admin page, tokens, settings files, or Docker. Other projects install
it and call it.

## Layout

- `pyproject.toml` — hatchling, `requires-python = ">=3.12"`, version `0.1.0`, src layout,
  `packages = ["src/scuti_emb_gemma2"]`.
- `src/scuti_emb_gemma2/__init__.py` — exports the public names (`__all__`).
- `src/scuti_emb_gemma2/types.py` — `Item` and `EmbedResult` frozen dataclasses.
- `src/scuti_emb_gemma2/media.py` — decoding of images (Pillow), audio (PyAV) and video (PyAV).
- `src/scuti_emb_gemma2/gemma2.py` — `download()`, `Gemma2Embedder` (load/embed/unload).

## Rules

- Public calls that load, infer or download are `async`. Blocking work runs with `asyncio.to_thread`.
- The `Gemma2Embedder` instance guards inference with one `asyncio.Lock`, so calls on it run one at a time.
- Heavy model packages (`torch`, `transformers`, `sentence_transformers`, `PIL`, `av`, `numpy`) are imported inside functions, so importing the package stays fast.
- Errors are standard: `ValueError` bad input, `FileNotFoundError` missing weights, `RuntimeError` engine/download failure; messages hold no secrets and chain the cause.
- No shared base package and no imports from LocalRouter. Copying a small helper is fine.
- Torch comes from the CUDA 12.6 index (`https://download.pytorch.org/whl/cu126`) via `[tool.uv.sources]` / `[[tool.uv.index]]` on Linux and Windows.

## Commands

- Install: `uv sync`
- Test: `uv run --with pytest python -m pytest -q tests` (stand-ins, no weights)
