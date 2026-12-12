"""Law-based weights vs random-init SGD: determinism, exactness, cost, and (honest) generalization."""
import os
import sys
import tempfile
import time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weightsmith.train import make_pairs, make_data, train, accuracy
from weightsmith.compile import compile_weights, weight_hash, min_margin
from weightsmith.export import save, load

pairs = make_pairs()
X, Y = make_data(pairs, True)

print("== 1. determinism")
t = time.time(); c1 = compile_weights(X, Y); tc = time.time() - t
c2 = compile_weights(X, Y)
print(f"compile x2 -> hashes {weight_hash(c1)} {weight_hash(c2)}  identical={weight_hash(c1) == weight_hash(c2)}  ({tc * 1000:.0f} ms)")
t = time.time(); s0 = train(pairs, steps=400, seed=0, log=0, answer_only=True); ts = time.time() - t
s1 = train(pairs, steps=400, seed=1, log=0, answer_only=True)
print(f"SGD seeds 0/1  -> hashes {weight_hash(s0)} {weight_hash(s1)}  identical={weight_hash(s0) == weight_hash(s1)}  ({ts * 1000:.0f} ms each)")
print(f"SGD seed0 vs seed1 embedding L2 distance: {np.linalg.norm(s0['E'] - s1['E']):.2f}")

print("== 2. exactness on the whole spec")
print(f"compiled: acc {accuracy(c1, pairs):.2f}, min logit margin {min_margin(c1, X, Y):.2f}, hidden units {c1['W1'].shape[1]}")
print(f"SGD     : acc {accuracy(s0, pairs):.2f}, min logit margin {min_margin(s0, X, Y):.2f}, hidden units {s0['W1'].shape[1]}")

print("== 3. held-out generalization (20 of 100 pairs unseen) -- honest check")
held = [pq for i, pq in enumerate(pairs) if i % 5 == 0]
seen = [pq for i, pq in enumerate(pairs) if i % 5 != 0]
Xs, Ys = make_data(seen, True)
cs = compile_weights(Xs, Ys)
ss = train(seen, steps=400, seed=0, log=0, answer_only=True)
print(f"compiled: seen {accuracy(cs, seen):.2f}  held-out {accuracy(cs, held):.2f}")
print(f"SGD     : seen {accuracy(ss, seen):.2f}  held-out {accuracy(ss, held):.2f}")

print("== 4. export / reload compiled weights")
path = os.path.join(tempfile.mkdtemp(), "compiled.safetensors")
save(c1, path, {"law": "rule-units", "hash": weight_hash(c1)})
r = load(path)
print(f"roundtrip acc {accuracy(r, pairs):.2f}, hash after reload {weight_hash(r)}")

print("== 5. algorithm-compiled weights (law = the addition algorithm, zero data)")
from weightsmith.laws import compile_add
a1, a2 = compile_add(), compile_add()
print(f"hash {weight_hash(a1)} / {weight_hash(a2)} identical={weight_hash(a1) == weight_hash(a2)}; hidden units {a1['W1'].shape[1]}")
print(f"all 100 pairs: acc {accuracy(a1, pairs):.2f}, min margin on answer positions {min_margin(a1, X, Y):.2f}")
print(f"held-out 20 pairs (never used, nothing was fit): acc {accuracy(a1, held):.2f}")
save(a1, path, {"law": "addition-algorithm", "hash": weight_hash(a1)})
print(f"export/reload acc {accuracy(load(path), pairs):.2f}")
