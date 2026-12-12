"""Deterministic tokenizers and self-contained TokenizedNet bundles for weightsmith.

Zero external dependencies (Python stdlib + NumPy).
Supports:
  - SchemaTokenizer: maps explicit domain symbols (e.g. priorities, grades, digits) to 0..V-1
                     with strict unknown handling ("error" | "unk") and max_len truncation policy.
  - ByteBPETokenizer: deterministic trainable byte-level BPE (256 base bytes + learned merges);
                      zero OOV on arbitrary UTF-8 text (including Vietnamese/Unicode) and lossless round trip.
  - TokenizedNet: bundles a tokenizer contract + weightsmith.tfm.Net into ONE .safetensors file.
"""
from __future__ import annotations

import json
from collections import Counter

from .export import load_with_meta, save
from .tfm import Net


class SchemaTokenizer:
    """Explicit vocabulary mapping for structured/algorithmic sequences."""

    kind = "schema"

    def __init__(self, vocab: list[str], max_len: int, on_unknown: str = "error", truncate: bool = False):
        if len(vocab) != len(set(vocab)):
            raise ValueError("vocab must contain unique symbols")
        if on_unknown not in ("error", "unk"):
            raise ValueError("on_unknown must be 'error' or 'unk'")
        if on_unknown == "unk" and "<unk>" not in vocab:
            raise ValueError("on_unknown='unk' requires '<unk>' in vocab")
        self.vocab = list(vocab)
        self.sym2id = {s: i for i, s in enumerate(self.vocab)}
        self.max_len = int(max_len)
        self.on_unknown = on_unknown
        self.truncate = bool(truncate)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, items: str | list[str]) -> list[int]:
        syms = items.split() if isinstance(items, str) else list(items)
        if len(syms) > self.max_len:
            if self.truncate:
                syms = syms[:self.max_len]
            else:
                raise ValueError(f"input length {len(syms)} exceeds max_len={self.max_len}")
        ids = []
        for s in syms:
            if s in self.sym2id:
                ids.append(self.sym2id[s])
            elif self.on_unknown == "unk":
                ids.append(self.sym2id["<unk>"])
            else:
                raise ValueError(f"unknown symbol {s!r}; allowed={self.vocab}")
        return ids

    def decode(self, ids: list[int]) -> list[str]:
        return ["<REFUSE>" if int(i) == -1 else self.vocab[int(i)] for i in ids]

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "vocab": self.vocab,
            "max_len": self.max_len,
            "on_unknown": self.on_unknown,
            "truncate": self.truncate,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SchemaTokenizer":
        return cls(d["vocab"], d["max_len"], d.get("on_unknown", "error"), d.get("truncate", False))


class ByteBPETokenizer:
    """Deterministic byte-level BPE tokenizer (zero OOV on any UTF-8 string, lossless decode)."""

    kind = "byte_bpe"

    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.merges: list[tuple[int, int]] = [tuple(m) for m in (merges or [])]
        self.merge_rank: dict[tuple[int, int], int] = {m: 256 + i for i, m in enumerate(self.merges)}
        self.id2bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.id2bytes[256 + i] = self.id2bytes[a] + self.id2bytes[b]

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 320, min_freq: int = 2) -> "ByteBPETokenizer":
        if vocab_size < 256:
            raise ValueError("ByteBPETokenizer requires vocab_size >= 256")
        seqs = [list(t.encode("utf-8")) for t in texts]
        merges: list[tuple[int, int]] = []
        n_merges = vocab_size - 256
        for step in range(n_merges):
            counts: Counter[tuple[int, int]] = Counter()
            for s in seqs:
                for i in range(len(s) - 1):
                    counts[(s[i], s[i + 1])] += 1
            if not counts:
                break
            # Deterministic tie-breaking: highest frequency, then lexicographically smallest pair.
            best_pair, best_freq = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            if best_freq < min_freq:
                break
            new_id = 256 + step
            merges.append(best_pair)
            a, b = best_pair
            new_seqs = []
            for s in seqs:
                out, i, n = [], 0, len(s)
                while i < n:
                    if i + 1 < n and s[i] == a and s[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(s[i])
                        i += 1
                new_seqs.append(out)
            seqs = new_seqs
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                r = self.merge_rank.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            out, i, n = [], 0, len(ids)
            while i < n:
                if i + 1 < n and ids[i] == a and ids[i + 1] == b:
                    out.append(best_rank)
                    i += 2
                else:
                    out.append(ids[i])
                    i += 1
            ids = out
        return ids

    def decode(self, ids: list[int]) -> str:
        raw = b"".join(self.id2bytes[int(i)] for i in ids)
        return raw.decode("utf-8", errors="replace")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "merges": [list(m) for m in self.merges]}

    @classmethod
    def from_dict(cls, d: dict) -> "ByteBPETokenizer":
        return cls([tuple(m) for m in d["merges"]])


def tokenizer_from_dict(d: dict):
    if d["kind"] == "schema":
        return SchemaTokenizer.from_dict(d)
    if d["kind"] == "byte_bpe":
        return ByteBPETokenizer.from_dict(d)
    raise ValueError(f"Unknown tokenizer kind: {d['kind']!r}")


class TokenizedNet:
    """Self-contained bundle of (tokenizer, output_labels, Net) serialized into one .safetensors file."""

    def __init__(self, net: Net, tokenizer: SchemaTokenizer, out_labels: list[str] | None = None):
        if tokenizer.vocab_size != net.V:
            raise ValueError(f"tokenizer.vocab_size ({tokenizer.vocab_size}) != net.V ({net.V})")
        if tokenizer.max_len > net.L:
            raise ValueError(f"tokenizer.max_len ({tokenizer.max_len}) > net.L ({net.L})")
        self.net = net
        self.tokenizer = tokenizer
        self.out_labels = list(out_labels) if out_labels is not None else None

    def predict_ids(self, items: str | list[str]) -> list[int]:
        ids = self.tokenizer.encode(items)
        return self.net(ids).tolist()

    def __call__(self, items: str | list[str]) -> list[str] | list[int]:
        pred = self.predict_ids(items)
        if self.out_labels is not None:
            return ["<REFUSE>" if p == -1 else self.out_labels[p] for p in pred]
        return pred

    def save(self, path: str) -> None:
        p = {}
        for l, ly in enumerate(self.net.layers):
            for h, ws in enumerate(ly["heads"]):
                for n, w in zip(("Wq", "Wk", "Wv", "Wo"), ws):
                    p[f"l{l}.h{h}.{n}"] = w
            if ly.get("mlp") is not None:
                for n, w in zip(("W1", "b1", "W2"), ly["mlp"]):
                    p[f"l{l}.{n}"] = w
        meta = {
            "format": "weightsmith-tokenized-transformer-v1",
            "V": self.net.V,
            "L": self.net.L,
            "causal": int(self.net.causal),
            "extra": json.dumps(self.net.extra),
            "layers": json.dumps([{"heads": len(ly["heads"]), "mlp": bool(ly.get("mlp"))} for ly in self.net.layers]),
            "tokenizer": json.dumps(self.tokenizer.to_dict()),
            "out_labels": json.dumps(self.out_labels),
        }
        save(p, path, meta)

    @classmethod
    def load(cls, path: str) -> "TokenizedNet":
        t, m = load_with_meta(path)
        layers = []
        for l, spec in enumerate(json.loads(m["layers"])):
            ly = {"heads": [tuple(t[f"l{l}.h{h}.{n}"] for n in ("Wq", "Wk", "Wv", "Wo")) for h in range(spec["heads"])]}
            if spec["mlp"]:
                ly["mlp"] = tuple(t[f"l{l}.{n}"] for n in ("W1", "b1", "W2"))
            layers.append(ly)
        net = Net(int(m["V"]), int(m["L"]), bool(int(m["causal"])), layers, json.loads(m.get("extra", "[]")))
        tok = tokenizer_from_dict(json.loads(m["tokenizer"]))
        out_labels = json.loads(m.get("out_labels", "null"))
        return cls(net, tok, out_labels)
