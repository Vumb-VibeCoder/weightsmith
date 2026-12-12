"""IR -> deep threshold net, with structural-induction proof for large n and sabotage tests."""
import os
import sys
import time
import copy
import random
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from weightsmith.ir import parse, build, evaluate, prove
from weightsmith.logic import run

prog = lambda n, k: f"""
input a {n}
input b {n}
s = ADD a b
g = GE s {k}
output s g
"""

print("== 1. small program, exhaustive cross-check (8-bit add, s>=200)")
P = parse(prog(8, 200)); net = build(P)
bad = sum(evaluate(P, net, a=a, b=b) != {"s": a + b, "g": int(a + b >= 200)} for a in range(256) for b in range(256))
print(f"units {net['n_units']} depth {net['depth']} wrong {bad}/65536 proofs {prove(P, net)}")

print("== 2. big n: proof by structure + random/edge samples (no enumeration)")
for n in (16, 64, 128):
    t = time.time(); P = parse(prog(n, 2 ** n - 5)); net = build(P); pr = prove(P, net); tc = time.time() - t
    rnd = random.Random(n)
    cases = [(0, 0), (2 ** n - 1, 1), (2 ** n - 1, 2 ** n - 1), (2 ** (n - 1), 2 ** (n - 1))] + [(rnd.getrandbits(n), rnd.getrandbits(n)) for _ in range(150)]
    bad = sum(evaluate(P, net, a=a, b=b) != {"s": a + b, "g": int(a + b >= 2 ** n - 5)} for a, b in cases)
    print(f"n={n:3d}: units {net['n_units']:5d} depth {net['depth']:3d} all proofs {all(pr.values())} | samples wrong {bad}/{len(cases)} | {tc:.1f}s")

print("== 3. branching rule via QM inside the IR")
P = parse("""input v 6
bit f = (v[0] & v[1] & ~v[2]) | (v[3] & ~v[4]) | (v[0] & v[4] & v[5])
output f""")
net = build(P)
tt = lambda x: ((x & 1) & (x >> 1 & 1) & (1 - (x >> 2 & 1))) | ((x >> 3 & 1) & (1 - (x >> 4 & 1))) | ((x & 1) & (x >> 4 & 1) & (x >> 5 & 1))
print(f"units {net['n_units']}, wrong {sum(evaluate(P, net, v=x)['f'] != tt(x) for x in range(64))}/64")

print("== 4. sabotage: the checker must FAIL on broken circuits (n=32)")
def fresh(): P = parse(prog(32, 1000)); return P
P = fresh(); P.adds[0]["inst"][10]["ports"][2]  # wrong carry wiring
g = P.adds[0]["inst"][10]; wrong_c = P.adds[0]["inst"][5]["cout"]
ids = range(g["g0"], g["g0"] + g["n"])
for j in ids[:3]:
    srcs, t = P.c.gates[j]; P.c.gates[j] = ([(wrong_c, w) if s == g["ports"][2] else (s, w) for s, w in srcs], t)
print("wrong carry source     ->", {k: v for k, v in prove(P, build(P)).items() if not v})
P = fresh(); j = P.adds[0]["inst"][7]["g0"] + 2; srcs, t = P.c.gates[j]; P.c.gates[j] = (srcs, t - 1)
print("wrong gadget threshold ->", {k: v for k, v in prove(P, build(P)).items() if not v})
P = fresh(); net = build(P); W = net["layers"][3][0]; r, k = np.argwhere(W)[0]; W[r, k] *= 1.5
print("tampered weight matrix ->", {k: v for k, v in prove(P, net).items() if not v})
# consistent mis-wiring: instance 10 takes carry from instance 5 (gadget stays intact, only the wiring is wrong)
P = fresh(); I = P.adds[0]["inst"]; old, new = I[10]["ports"][2], I[5]["cout"]
for j in range(I[10]["g0"], I[10]["g0"] + I[10]["n"]):
    srcs, t = P.c.gates[j]; P.c.gates[j] = ([(new if s == old else s, w) for s, w in srcs], t)
I[10]["ports"][2] = new
net = build(P); bad = sum(evaluate(P, net, a=a, b=b)["s"] != a + b for a, b in [(random.getrandbits(32), random.getrandbits(32)) for _ in range(200)])
print("consistent mis-wiring  ->", {k: v for k, v in prove(P, net).items() if not v}, f"| samples wrong {bad}/200")
