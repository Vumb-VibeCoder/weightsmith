"""End-to-end: init from random -> train -> deliberately under-train -> self-improve by gated edits -> export."""
import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weightsmith.train import make_pairs, train, accuracy
from weightsmith.loop import improve
from weightsmith.export import save, load
from weightsmith.edit import diff_stats

pairs = make_pairs()
print("== 1. train from random init (under-trained on purpose)")
p0 = train(pairs, steps=int(os.environ.get("STEPS", 220)), log=100)
a0 = accuracy(p0, pairs)
print(f"accuracy after training: {a0:.2f}")

print("== 2. gradient-free self-improvement (rank-one edits + eval gate)")
p1, acc, rej = improve(p0, pairs, log=False)
a1 = accuracy(p1, pairs)
print(f"edits kept {acc}, rolled back {rej}; accuracy {a0:.2f} -> {a1:.2f}")
print("changed tensors (L2 of diff):", {k: round(v, 3) for k, v in diff_stats(p0, p1).items()})

print("== 3. export / reload")
path = os.path.join(tempfile.mkdtemp(), "model.safetensors")
save(p1, path, {"task": "addition", "acc": a1})
p2 = load(path)
assert all(np.allclose(p1[k], p2[k], atol=1e-6) for k in p1), "roundtrip mismatch"
print("roundtrip OK:", path, os.path.getsize(path), "bytes; accuracy", f"{accuracy(p2, pairs):.2f}")
