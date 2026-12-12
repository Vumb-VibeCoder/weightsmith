---
name: build-tokenizer
description: Build deterministic tokenizers (SchemaTokenizer for domain symbols and ByteBPETokenizer for zero-OOV UTF-8 text) and bundle tokenizer + weights into a single self-contained .safetensors file.
---
NumPy + Python stdlib only. Run from repo root. Code: `weightsmith/tokenizer.py`; benchmark: `python3 examples/full_stack_benchmark.py`.

## When to use
Use whenever a rule-written or hybrid model must accept human-readable strings/domain symbols instead of raw integer token IDs `0..V-1`, and must ship its I/O contract inside the `.safetensors` file.

## API
- `SchemaTokenizer(vocab, max_len, on_unknown="error"|"unk", truncate=False)`:
  - Maps domain strings (e.g. `["P0", "P1", ..., "P5"]`) to `0..V-1`.
  - Raises `ValueError` on unknown symbols (`on_unknown="error"`) or sequences longer than `max_len` (`truncate=False`).
  - `encode(items) -> list[int]`, `decode(ids) -> list[str]` (maps `-1` to `"<REFUSE>"`).
- `ByteBPETokenizer.train(texts, vocab_size=320, min_freq=2)`:
  - Deterministic byte-level BPE (256 base byte tokens + learned merges with lexicographic tie-breaking).
  - Zero OOV on any valid UTF-8 text (ASCII, Vietnamese diacritics, CJK, emojis, math symbols); lossless `decode(encode(s)) == s`.
- `TokenizedNet(net, tokenizer, out_labels=None)`:
  - Wraps a `weightsmith.tfm.Net` + `SchemaTokenizer` + optional output label map (e.g. `["NO", "MAX"]`).
  - `save(path)` / `TokenizedNet.load(path)`: stores both weights AND tokenizer/label JSON contract in ONE `.safetensors` file.

## Measured (examples/full_stack_benchmark.py)
- `TokenizedNet` (`max_model(6,5)` + `SchemaTokenizer(["P0".."P5"])` -> `["NO","MAX"]`):
  - Single-file size: **13,928 bytes**.
  - Exhaustive 7,776 string sequences: **0 wrong**, **~11,000 seq/s**.
  - Rejects unknown symbol (`"P9"`) and length overflow (`len=6`) with `ValueError`.
- `ByteBPETokenizer` (vocab 320, 64 merges, EN+VI corpus):
  - Deterministic across repeated training runs (`merges` identical).
  - **4/4 lossless round-trip** across Vietnamese diacritics, CJK, emojis, unseen symbols (0 OOV).
  - Compression `225 B -> 181 tokens` (`1.24 B/tok`), speed `0.36 MB/s` pure Python.

## Limits
`TokenizedNet` pairs with fixed-`V` one-hot `tfm.Net` via `SchemaTokenizer`; `ByteBPETokenizer` (`vocab_size >= 256`) is intended for larger embedding/trained models rather than small one-hot `tfm.Net` (`V <= 12`). Pure-Python BPE training is suitable for small/medium corpora, not multi-GB datasets.
