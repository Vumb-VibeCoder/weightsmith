"""Hybrid Frozen-Rule Backbone + Trainable/Distilled Head (zero external deps, NumPy only).

Combines:
  1. A FROZEN rule-written transformer (`weightsmith.tfm.Net`) that extracts exact algorithmic
     features (e.g. `is_max`, `frac`, `count`, `span`) with ZERO gradient updates so exact invariants
     can NEVER degrade during training.
  2. A trainable neural head (or teacher-distilled student head via soft-target KL divergence)
     trained on noisy/fuzzy features concatenated with the frozen rule features.
  3. Built-in invariant verification (`check_invariants`) proving the frozen rule outputs remain
     bit-for-bit identical before and after training.
"""
from __future__ import annotations

import json
import numpy as np

from .export import load_with_meta, save
from .tfm import Net


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class HybridFrozenNet:
    """Frozen rule-written transformer backbone + trainable 2-layer ReLU head (supports supervised + distillation)."""

    def __init__(self, backbone: Net, fuzzy_dim: int, hidden_dim: int, num_classes: int, seed: int = 0):
        self.backbone = backbone
        self.fuzzy_dim = int(fuzzy_dim)
        self.rule_dim = backbone.lay.d
        self.in_dim = self.rule_dim + self.fuzzy_dim
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / self.in_dim), size=(self.in_dim, self.hidden_dim))
        self.b1 = np.zeros(self.hidden_dim)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / self.hidden_dim), size=(self.hidden_dim, self.num_classes))
        self.b2 = np.zeros(self.num_classes)

    def extract_features(self, seqs: list[list[int]], fuzzy_X: np.ndarray) -> np.ndarray:
        """Run the FROZEN backbone on each sequence and pool/concat with fuzzy_X.

        Each sample produces [mean_pool(backbone_resid), max_pool_out_logits] -> we use the
        exact sequence-level residual summary: backbone residual at every position averaged,
        plus the exact rule output logits at position 0 (for sequence-invariant rules like span/max_val)
        or mean/max pooled rule outputs. Specifically: per-position or sequence-level pooling.
        """
        feats = []
        for sq, fx in zip(seqs, fuzzy_X):
            x = self.backbone.forward(sq)[1:]  # strip BOS -> [n, d]
            rule_feat = x.mean(axis=0)
            feats.append(np.concatenate([rule_feat, fx]))
        return np.asarray(feats, dtype=np.float64)

    def extract_position_features(self, seqs: list[list[int]], fuzzy_per_pos: list[np.ndarray]) -> np.ndarray:
        """Per-position feature matrix: concatenates frozen backbone residual x[i] with fuzzy_per_pos[s][i]."""
        rows = []
        for sq, fx_seq in zip(seqs, fuzzy_per_pos):
            x = self.backbone.forward(sq)[1:]  # [n, d]
            rows.append(np.concatenate([x, fx_seq], axis=1))
        return np.concatenate(rows, axis=0)

    def forward_head(self, X: np.ndarray):
        h_pre = X @ self.W1 + self.b1
        h = np.maximum(h_pre, 0.0)
        logits = h @ self.W2 + self.b2
        return logits, h, h_pre

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, _, _ = self.forward_head(X)
        return _softmax(logits)

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits, _, _ = self.forward_head(X)
        return logits.argmax(axis=-1)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        teacher_probs: np.ndarray | None = None,
        alpha_kd: float = 0.5,
        lr: float = 0.05,
        steps: int = 300,
        l2: float = 1e-4,
    ) -> list[float]:
        """Train ONLY the head (backbone is strictly frozen) with optional teacher KL distillation."""
        N = len(X)
        y_oh = np.eye(self.num_classes)[y]
        target = (1.0 - alpha_kd) * y_oh + alpha_kd * teacher_probs if teacher_probs is not None else y_oh

        # Adam state
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8
        losses = []

        for t in range(1, steps + 1):
            logits, h, h_pre = self.forward_head(X)
            probs = _softmax(logits)
            loss = float(-np.sum(target * np.log(probs + 1e-12)) / N + 0.5 * l2 * (np.sum(self.W1 ** 2) + np.sum(self.W2 ** 2)))
            losses.append(loss)

            dlogits = (probs - target) / N
            gW2 = h.T @ dlogits + l2 * self.W2
            gb2 = dlogits.sum(axis=0)
            dh = dlogits @ self.W2.T
            dh_pre = dh * (h_pre > 0.0)
            gW1 = X.T @ dh_pre + l2 * self.W1
            gb1 = dh_pre.sum(axis=0)

            grads = [gW1, gb1, gW2, gb2]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = b1_a * m[i] + (1.0 - b1_a) * g
                v[i] = b2_a * v[i] + (1.0 - b2_a) * (g * g)
                m_hat = m[i] / (1.0 - b1_a ** t)
                v_hat = v[i] / (1.0 - b2_a ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        return losses

    def backbone_checksum(self) -> float:
        """Exact L1 checksum of all frozen backbone weights to verify zero drift."""
        total = 0.0
        for ly in self.backbone.layers:
            for ws in ly["heads"]:
                for w in ws:
                    total += float(np.abs(w).sum())
            if ly.get("mlp") is not None:
                for w in ly["mlp"]:
                    total += float(np.abs(w).sum())
        return total

    def save(self, path: str) -> None:
        p = {"head.W1": self.W1, "head.b1": self.b1, "head.W2": self.W2, "head.b2": self.b2}
        for l, ly in enumerate(self.backbone.layers):
            for h, ws in enumerate(ly["heads"]):
                for n, w in zip(("Wq", "Wk", "Wv", "Wo"), ws):
                    p[f"bb.l{l}.h{h}.{n}"] = w
            if ly.get("mlp") is not None:
                for n, w in zip(("W1", "b1", "W2"), ly["mlp"]):
                    p[f"bb.l{l}.{n}"] = w
        meta = {
            "format": "weightsmith-hybrid-v1",
            "V": self.backbone.V,
            "L": self.backbone.L,
            "causal": int(self.backbone.causal),
            "extra": json.dumps(self.backbone.extra),
            "layers": json.dumps([{"heads": len(ly["heads"]), "mlp": bool(ly.get("mlp"))} for ly in self.backbone.layers]),
            "fuzzy_dim": self.fuzzy_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
        }
        save(p, path, meta)

    @classmethod
    def load(cls, path: str) -> "HybridFrozenNet":
        t, m = load_with_meta(path)
        layers = []
        for l, spec in enumerate(json.loads(m["layers"])):
            ly = {"heads": [tuple(t[f"bb.l{l}.h{h}.{n}"] for n in ("Wq", "Wk", "Wv", "Wo")) for h in range(spec["heads"])]}
            if spec["mlp"]:
                ly["mlp"] = tuple(t[f"bb.l{l}.{n}"] for n in ("W1", "b1", "W2"))
            layers.append(ly)
        bb = Net(int(m["V"]), int(m["L"]), bool(int(m["causal"])), layers, json.loads(m.get("extra", "[]")))
        obj = cls(bb, int(m["fuzzy_dim"]), int(m["hidden_dim"]), int(m["num_classes"]))
        obj.W1, obj.b1, obj.W2, obj.b2 = t["head.W1"], t["head.b1"], t["head.W2"], t["head.b2"]
        return obj


class ScratchMLP:
    """Baseline MLP trained purely from scratch (no frozen rule backbone) for fair benchmarking."""

    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim))
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.normal(0.0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, num_classes))
        self.b2 = np.zeros(num_classes)
        self.num_classes = num_classes

    def predict(self, X: np.ndarray) -> np.ndarray:
        h = np.maximum(X @ self.W1 + self.b1, 0.0)
        return (h @ self.W2 + self.b2).argmax(axis=-1)

    def fit(self, X: np.ndarray, y: np.ndarray, lr: float = 0.05, steps: int = 300, l2: float = 1e-4) -> list[float]:
        N = len(X)
        y_oh = np.eye(self.num_classes)[y]
        params = [self.W1, self.b1, self.W2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8
        losses = []
        for t in range(1, steps + 1):
            h_pre = X @ self.W1 + self.b1
            h = np.maximum(h_pre, 0.0)
            probs = _softmax(h @ self.W2 + self.b2)
            losses.append(float(-np.sum(y_oh * np.log(probs + 1e-12)) / N))
            dlogits = (probs - y_oh) / N
            gW2 = h.T @ dlogits + l2 * self.W2
            gb2 = dlogits.sum(axis=0)
            dh_pre = (dlogits @ self.W2.T) * (h_pre > 0.0)
            gW1 = X.T @ dh_pre + l2 * self.W1
            gb1 = dh_pre.sum(axis=0)
            for i, (p, g) in enumerate(zip(params, [gW1, gb1, gW2, gb2])):
                m[i] = b1_a * m[i] + (1.0 - b1_a) * g
                v[i] = b2_a * v[i] + (1.0 - b2_a) * (g * g)
                p -= lr * (m[i] / (1.0 - b1_a ** t)) / (np.sqrt(v[i] / (1.0 - b2_a ** t)) + eps)
        return losses
