---
name: runtime-app-shell
description: Mount and serve any Weightsmith model (.safetensors or .onnx) through a unified Runtime Plug-in Registry, Small-Model -> LLM Fallback Cascade, HTTP JSON API, Web Playground, and CLI REPL — zero external dependencies.
---
Python stdlib + NumPy only. Run from repo root. Code: `weightsmith/runtime.py` and `weightsmith/app.py`; test/benchmark: `python3 examples/app_shell_benchmark.py`.

## Supported Built-in Plug-in Formats (auto-detected from `.safetensors` metadata)
- `weightsmith-transformer-v1` (`weightsmith.tfm.Net`)
- `weightsmith-tokenized-transformer-v1` (`weightsmith.tokenizer.TokenizedNet`)
- `weightsmith-emotion-v2` / `v1` (`weightsmith.emotion.EmotionNet`)
- `weightsmith-hybrid-v1` (`weightsmith.hybrid.HybridFrozenNet`)
- `weightsmith-bow-v1` (`weightsmith.fuzzy.Sentiment`)
- `weightsmith-facts-v1` (`weightsmith.fuzzy.Facts`)
- `.onnx` (`OnnxPlugin`, optional if `onnxruntime` is installed)
- Custom user formats: decorate a `PluginModel` subclass with `@register_plugin("my-format-v1")`.

## Python API
```python
from weightsmith.runtime import PluginHost

host = PluginHost()
host.mount("extremum", "release_extremum_triage/extremum_triage.tokenized.safetensors")
host.mount("emotion", "emotion_vi_en.safetensors")

# Direct local inference
host.predict("extremum", "P1 P5 P3 P5 P0")

# Small-Model -> Large-LLM Cascade (escalates ONLY when refused=True)
host.predict("emotion", "My phone rang at 3 AM from the emergency room", fallback=call_large_llm)
```

## App Shell CLI
```bash
# 1. Start HTTP JSON API + Interactive Web Playground (http://127.0.0.1:8080/)
python3 -m weightsmith.app serve \
  --model extremum=release_extremum_triage/extremum_triage.tokenized.safetensors \
  --model emotion=emotion_vi_en.safetensors \
  --port 8080

# 2. Interactive terminal REPL (:use <name>, :quit)
python3 -m weightsmith.app repl --model extremum=release_extremum_triage/extremum_triage.tokenized.safetensors

# 3. Inspect any model's embedded contract & plugin metadata
python3 -m weightsmith.app inspect release_extremum_triage/extremum_triage.tokenized.safetensors
```

## HTTP Endpoints
- `GET /` — Built-in single-page Web Playground UI
- `GET /health` — Server status, uptime, mounted models, registered plugin formats
- `GET /models` — Full metadata catalog of all mounted plugins
- `POST /predict` — `{"model": "<name>", "input": ...}` -> `{"output": ..., "refused": bool, "latency_ms": float, ...}`
- `POST /batch` — `{"model": "<name>", "inputs": [...]}` -> batch predictions

## Handoff from upstream skills
Mount outputs directly from `compile-transformer`, `emotion-nlp`, `hybrid-freeze-finetune`, `build-tokenizer`, `compile-from-data`, or `export-runtime` without writing glue code.
