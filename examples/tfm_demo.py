"""python examples/tfm_demo.py : transformer matrices written by rule, verified exhaustively, tamper-tested, byte-reproducible."""
import sys, itertools, hashlib, numpy as np; sys.path.insert(0, ".")
from weightsmith.tfm import *
def check(name, net, seqs, ref, pos):
    c = bad = 0
    for s in seqs:
        p = net(s)
        for i in pos(len(s)): c += 1; bad += int(p[i] != ref(s, i))
    print(f"{name:10s} sequences {len(seqs):6d} cases {c:6d} wrong {bad}"); return bad
V, L = 4, 6; allseq = list(itertools.product(range(V), repeat=L))
check("shift", shift_model(V, L), allseq, lambda s, i: s[i - 1] if i else V, lambda n: range(1, n))      # position 0's prev is BOS -> skip i=0
check("reverse", reverse_model(V, L), allseq, lambda s, i: s[L - 1 - i], lambda n: range(n))
V5 = 5; a5 = list(itertools.product(range(V5), repeat=5))
check("addmod", addmod_model(V5, 5), a5, lambda s, i: (s[i] + s[i - 1]) % V5, lambda n: range(1, n))
def ind_seqs(V, k, n, rng=None):
    perms = itertools.permutations(range(V), k) if rng is None else (tuple(rng.permutation(V)[:k]) for _ in range(n))
    return [p + p for p in perms]
ind = lambda s, i: s[i + 1]
q = lambda k: (lambda n: range(k, n - 1))                      # queries inside the repeated half, except the last token
check("induction", induction_model(5, 8), ind_seqs(5, 4, 0), ind, q(4))
check("induct V=12", induction_model(12, 16), ind_seqs(12, 8, 3000, np.random.default_rng(0)), ind, q(8))
# --- upgrades: 3-token function (2 heads in one layer) and sorting (3-step composition) ---
V3 = 4; check("lag2", lag2_model(V3, 6), allseq, lambda s, i: (s[i] * s[i - 1] + s[i - 2]) % V3, lambda n: range(2, n))
srt = lambda s, i: sorted(s)[i]
check("sort V=8 L=6", sort_model(8, 6), list(itertools.permutations(range(8), 6)), srt, lambda n: range(n))
check("sort V=8 L=3", sort_model(8, 3), list(itertools.permutations(range(8), 3)), srt, lambda n: range(n))
net = sort_model(10, 10); rng = np.random.default_rng(1); S = [tuple(rng.permutation(10)) for _ in range(3000)]
check("sort V=L=10", net, S, srt, lambda n: range(n))
dup = list(itertools.product(range(4), repeat=5)); dup = [s for s in dup if len(set(s)) < 5]; n = bad = ref = 0   # duplicates: NOT supported -> must refuse, not lie
nets = sort_model(4, 5)
for s in dup:
    for i, p in enumerate(nets(s)): n += 1; ref += p == -1; bad += (p != -1) and p != sorted(s)[i]
print(f"sort with duplicates (unsupported): {n} outputs, refused {ref}, confidently wrong {bad}, correct {n - ref - bad}")
cnt = lambda s, i: s.count(s[i]); c6 = list(itertools.product(range(6), repeat=5))
check("count", count_model(6, 5), c6, cnt, lambda n: range(n))
check("count len1-4", count_model(6, 5), [s for k in range(1, 5) for s in itertools.product(range(6), repeat=k)], cnt, lambda n: range(n))
print("count mutation (caught, total, missed):", mutation_test(lambda: count_model(6, 5), c6, cnt, lambda n: range(n)))
mx = lambda s, i: int(s[i] == max(s))
check("max", max_model(6, 5), c6, mx, lambda n: range(n))
check("max len1-4", max_model(6, 5), [s for k in range(1, 5) for s in itertools.product(range(6), repeat=k)], mx, lambda n: range(n))
print("max mutation (caught, total, missed):", mutation_test(lambda: max_model(6, 5), c6, mx, lambda n: range(n)))
for bad_in in ([0] * 6, [5, 6]):                       # out-of-range input must raise, not return garbage
    try: max_model(6, 5)(bad_in); print("NO ERROR for", bad_in)
    except ValueError as e: print("rejected:", e)
# mutation test: zero each non-zero weight of every head, one at a time; the check must notice (entries tied only to BOS are never queried)
def mutate(nm, mk, seqs, ref, pos):
    base = mk(); caught = tot = 0; missed = set()
    for l, ly in enumerate(base.layers):
        for h, ws in enumerate(ly["heads"]):
            for n, w in enumerate(ws):
                for j in np.argwhere(w != 0):
                    net = mk(); m = net.layers[l]["heads"][h][n]; m[tuple(j)] = 0; tot += 1
                    if any(net(sq)[i] != ref(sq, i) for sq in seqs for i in pos(len(sq))): caught += 1
                    else: missed.add((l, h, "QKVO"[n], tuple(int(x) for x in j)))
    print(f"mutation {nm}: caught {caught}/{tot}; missed entries:", sorted(missed)[:6], "..." if len(missed) > 6 else "")
mutate("reverse", lambda: reverse_model(V, L), allseq, lambda s, i: s[L - 1 - i], lambda n: range(n))
mutate("induction", lambda: induction_model(5, 8), ind_seqs(5, 4, 0), ind, q(4))
mutate("sort", lambda: sort_model(4, 4), list(itertools.permutations(range(4), 4)), srt, lambda n: range(n))
mutate("addmod", lambda: addmod_model(3, 4), list(itertools.product(range(3), repeat=4)), lambda s, i: (s[i] + s[i - 1]) % 3, lambda n: range(1, n))
# reproducibility + save/load round trip
net = induction_model(5, 8); net.save("/tmp/i1.safetensors"); induction_model(5, 8).save("/tmp/i2.safetensors")
h = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()
print("same bytes:", h("/tmp/i1.safetensors") == h("/tmp/i2.safetensors"), "| params:", sum(v.size for ly in net.layers for hd in ly["heads"] for v in hd))
print("reloaded equals original:", all((Net.load("/tmp/i1.safetensors")(s) == net(s)).all() for s in ind_seqs(5, 4, 0)))
