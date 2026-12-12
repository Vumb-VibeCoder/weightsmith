---
name: export-weights
description: Save and reload model weights in the safetensors format with metadata, and verify the round trip. Use when delivering or checkpointing weights.
---

# Export weights

- `weightsmith.export.save(params, path, meta)` writes `.safetensors` (u64 header length | JSON header | raw F32 bytes). No dependencies.
- `weightsmith.export.load(path)` reads it back.
- Always verify: reload, `np.allclose` against the original, and re-run the task accuracy on the reloaded copy.
- Put in `meta`: task name, accuracy, seed, steps, git commit. Ship a short model card with the file.
- For Hugging Face: the same file loads with `safetensors.torch.load_file`; add `config.json` describing architecture.
