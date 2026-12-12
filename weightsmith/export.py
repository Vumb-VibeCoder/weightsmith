"""Dependency-free safetensors writer/reader (format: u64 header_len | JSON header | raw bytes)."""
import json
import struct
import numpy as np


def save(p, path, meta=None):
    hdr, blobs, off = {}, [], 0
    for k, v in p.items():
        raw = np.ascontiguousarray(v, dtype="<f4").tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    if meta:
        hdr["__metadata__"] = {k: str(x) for k, x in meta.items()}
    h = json.dumps(hdr).encode()
    h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))


def load_with_meta(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        data = f.read()
    t = {k: np.frombuffer(data[v["data_offsets"][0]:v["data_offsets"][1]], "<f4").reshape(v["shape"]).astype(np.float64)
         for k, v in hdr.items() if k != "__metadata__"}
    return t, hdr.get("__metadata__", {})


def load(path):
    return load_with_meta(path)[0]
