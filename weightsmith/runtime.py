"""Extensible Runtime Plug-in Registry for Weightsmith models.

Auto-detects any `.safetensors` (or `.onnx`) model produced by Weightsmith skills via file metadata
and exposes a uniform `.info()` / `.predict()` / `.batch_predict()` interface, plus a
Small-Model -> Fallback Cascade runner for selective-refusal models.

Register custom runtimes via `@register_plugin("my-format-v1")`.
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .emotion import EmotionNet
from .fuzzy import Facts, Sentiment
from .genlm import CompiledCausalLM
from .hybrid import HybridFrozenNet
from .nkmem import NeuralKnowledgeReasoner
from .synth import AnalyticDeepNet
from .tfm import Net
from .tokenizer import TokenizedNet

_REGISTRY: dict[str, Callable[[str, dict], "PluginModel"]] = {}


def register_plugin(format_id: str):
    """Decorator registering a loader for a safetensors `__metadata__['format']` identifier."""
    def _wrap(fn: Callable[[str, dict], "PluginModel"]):
        _REGISTRY[format_id] = fn
        return fn
    return _wrap


def list_registered_formats() -> list[str]:
    return sorted(_REGISTRY.keys())


def read_safetensors_meta(path: str) -> dict:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    return hdr.get("__metadata__", {})


class PluginModel:
    """Uniform runtime contract for every Weightsmith model plugin."""

    format_id: str = "unknown"

    def __init__(self, path: str, meta: dict):
        self.path = str(path)
        self.meta = dict(meta)
        self.file_bytes = Path(path).stat().st_size

    def info(self) -> dict:
        return {
            "format": self.format_id,
            "path": self.path,
            "bytes": self.file_bytes,
            "meta_keys": sorted(self.meta.keys()),
        }

    def predict(self, payload: Any) -> dict:
        raise NotImplementedError

    def batch_predict(self, payloads: list[Any]) -> list[dict]:
        return [self.predict(p) for p in payloads]


@register_plugin("weightsmith-transformer-v1")
class TransformerPlugin(PluginModel):
    format_id = "weightsmith-transformer-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.net = Net.load(path)

    def info(self) -> dict:
        d = super().info()
        d.update({"V": self.net.V, "L": self.net.L, "causal": self.net.causal, "d_model": self.net.lay.d})
        return d

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        seq = [int(x) for x in payload.split()] if isinstance(payload, str) else [int(x) for x in payload]
        pred = self.net(seq).tolist()
        return {
            "output": pred,
            "refused": any(x == -1 for x in pred),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


@register_plugin("weightsmith-tokenized-transformer-v1")
class TokenizedTransformerPlugin(PluginModel):
    format_id = "weightsmith-tokenized-transformer-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.tnet = TokenizedNet.load(path)

    def info(self) -> dict:
        d = super().info()
        d.update({
            "V": self.tnet.net.V,
            "L": self.tnet.net.L,
            "vocab": self.tnet.tokenizer.vocab,
            "out_labels": self.tnet.out_labels,
        })
        return d

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        out = self.tnet(payload)
        return {
            "output": out,
            "refused": any(x in (-1, "<REFUSE>") for x in out),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


@register_plugin("weightsmith-emotion-v2")
@register_plugin("weightsmith-emotion-v1")
class EmotionPlugin(PluginModel):
    format_id = "weightsmith-emotion-v2"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.net = EmotionNet.load(path)

    def info(self) -> dict:
        d = super().info()
        d.update({
            "emotions": json.loads(self.meta.get("emotions", "[]")),
            "vocab_size": len(self.net.vocab),
            "tau": self.net.tau,
            "min_known_ratio": self.net.min_known_ratio,
        })
        return d

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        allow_refuse = True
        text = payload
        if isinstance(payload, dict):
            text = payload["text"]
            allow_refuse = bool(payload.get("allow_refuse", True))
        res = self.net.predict_one(str(text), allow_refuse=allow_refuse)
        return {
            "output": res["label"],
            "confidence": round(res["confidence"], 4),
            "margin": round(res["margin"], 4),
            "probs": res["probs"],
            "refused": res["label"] is None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


@register_plugin("weightsmith-bow-v1")
class SentimentBowPlugin(PluginModel):
    format_id = "weightsmith-bow-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.model = Sentiment(path)

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        out = self.model(str(payload))
        score, known = self.model.score(str(payload))
        return {
            "output": out,
            "score": round(float(score), 4),
            "known_ratio": round(float(known), 4),
            "refused": out is None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


@register_plugin("weightsmith-facts-v1")
class FactsPlugin(PluginModel):
    format_id = "weightsmith-facts-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.model = Facts(path)

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        out = self.model(str(payload))
        return {
            "output": out,
            "refused": out is None,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


@register_plugin("weightsmith-hybrid-v1")
class HybridPlugin(PluginModel):
    format_id = "weightsmith-hybrid-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.model = HybridFrozenNet.load(path)

    def info(self) -> dict:
        d = super().info()
        d.update({
            "V": self.model.backbone.V,
            "L": self.model.backbone.L,
            "fuzzy_dim": self.model.fuzzy_dim,
            "num_classes": self.model.num_classes,
        })
        return d

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        if not isinstance(payload, dict) or "seq" not in payload or "fuzzy" not in payload:
            raise ValueError("HybridPlugin expects {'seq': [...], 'fuzzy': [...]}")
        X = self.model.extract_features([payload["seq"]], np.asarray([payload["fuzzy"]], dtype=np.float64))
        probs = self.model.predict_proba(X)[0]
        cls_id = int(probs.argmax())
        return {
            "output": cls_id,
            "confidence": round(float(probs[cls_id]), 4),
            "refused": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


@register_plugin("weightsmith-nkmem-v1")
class NkmemPlugin(PluginModel):
    format_id = "weightsmith-nkmem-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.kg = NeuralKnowledgeReasoner.load(path)

    def info(self) -> dict:
        d = super().info()
        d.update({
            "entities": len(self.kg.entities),
            "relations": len(self.kg.relations),
            "intents": len(self.kg.intent_to_chain),
        })
        return d

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        res = self.kg.answer(str(payload))
        return {
            "output": res["answer"],
            "entity": res.get("entity"),
            "chain": res.get("chain", []),
            "hops": res.get("hops", 0),
            "refused": res["refused"],
            "reason": res.get("reason"),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


@register_plugin("weightsmith-genlm-v1")
class GenLMPlugin(PluginModel):
    format_id = "weightsmith-genlm-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.lm = CompiledCausalLM.load(path)

    def info(self) -> dict:
        d = super().info()
        d.update({
            "vocab_size": len(self.lm.vocab),
            "skills": self.lm.K,
            "d_model": self.lm.d,
            "max_reply_tokens": self.lm.S_max,
            "params": self.lm.param_count,
        })
        return d

    def predict(self, payload: Any) -> dict:
        res = self.lm.generate(str(payload))
        return {
            "output": res["reply"],
            "skill": res.get("skill"),
            "tokens_generated": res["tokens_generated"],
            "score": res["score"],
            "refused": res["refused"],
            "latency_ms": res["latency_ms"],
        }


@register_plugin("weightsmith-synth-v1")
class SynthPlugin(PluginModel):
    format_id = "weightsmith-synth-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        self.net = AnalyticDeepNet.load(path)

    def info(self) -> dict:
        d = super().info()
        d.update({
            "layers": len(self.net.layers),
            "widths": json.loads(self.meta.get("widths", "[]")),
            "num_classes": self.net.num_classes,
            "params": self.net.param_count,
        })
        return d

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        vec = [float(x) for x in payload.split()] if isinstance(payload, str) else [float(x) for x in payload]
        X = np.asarray([vec], dtype=np.float64)
        logits = self.net.forward(X)[0]
        cls_id = int(np.argmax(logits))
        return {
            "output": cls_id,
            "logits": [round(float(v), 4) for v in logits],
            "refused": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


class OnnxPlugin(PluginModel):
    """Optional ONNX Runtime plugin for `.onnx` models exported by `weightsmith.runtime_export`."""

    format_id = "weightsmith-onnx-v1"

    def __init__(self, path: str, meta: dict):
        super().__init__(path, meta)
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError("OnnxPlugin requires `onnxruntime` (`pip install onnxruntime`)") from e
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def predict(self, payload: Any) -> dict:
        t0 = time.perf_counter()
        seq = [int(x) for x in payload.split()] if isinstance(payload, str) else [int(x) for x in payload]
        _, pred = self.sess.run(None, {"tokens": np.array(seq, dtype=np.int64)})
        out = pred.tolist()
        return {
            "output": out,
            "refused": any(x == -1 for x in out),
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }


def load_plugin(path: str) -> PluginModel:
    """Auto-detect model format and instantiate the matching runtime plugin."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    if p.suffix == ".onnx":
        return OnnxPlugin(str(p), {"format": "weightsmith-onnx-v1"})
    meta = read_safetensors_meta(str(p))
    fmt = meta.get("format")
    if fmt not in _REGISTRY:
        raise ValueError(f"Unsupported format {fmt!r} in {path}. Registered: {list_registered_formats()}")
    return _REGISTRY[fmt](str(p), meta)


class PluginHost:
    """Multi-model runtime host managing named plugins + optional fallback cascade."""

    def __init__(self):
        self.models: dict[str, PluginModel] = {}

    def mount(self, name: str, path: str) -> PluginModel:
        plugin = load_plugin(path)
        self.models[name] = plugin
        return plugin

    def unmount(self, name: str) -> None:
        self.models.pop(name, None)

    def catalog(self) -> dict[str, dict]:
        return {k: m.info() for k, m in self.models.items()}

    def predict(self, name: str, payload: Any, fallback: Callable[[Any], Any] | None = None) -> dict:
        if name not in self.models:
            raise KeyError(f"Model {name!r} not mounted. Available: {sorted(self.models)}")
        res = self.models[name].predict(payload)
        res["model"] = name
        res["handled_by"] = "local_plugin"
        if res.get("refused") and fallback is not None:
            fb_out = fallback(payload)
            res["output"] = fb_out
            res["handled_by"] = "fallback_cascade"
            res["refused"] = False
        return res
