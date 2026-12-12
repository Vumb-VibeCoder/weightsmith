"""Train a tiny char model from random weights to write 2-argument functions; EXECUTE what it writes on held-out tasks."""
import time, numpy as np
OPS = {"add": "+", "sub": "-", "mul": "*", "mod": "%"}
L = "abcdmnpqxy"
tasks = [(o, a, b) for o in OPS for a in L for b in L if a != b]
rng = np.random.default_rng(0); rng.shuffle(tasks)
test, train = tasks[:72], tasks[72:]
head = lambda o, a, b: f"#{o} {a} {b}\n"
prog = lambda o, a, b: head(o, a, b) + f"def {o}({a}, {b}):\n    return {a} {OPS[o]} {b}\n$"
V = sorted({c for t in tasks for c in prog(*t)} | {"^"}); I = {c: i for i, c in enumerate(V)}
C, D, H, n = 48, 16, 384, len(V)
X, Y = [], []
for t in train:
    s = "^" * C + prog(*t)
    for i in range(C, len(s)):
        X.append([I[c] for c in s[i - C:i]]); Y.append(I[s[i]])
X, Y = np.array(X), np.array(Y)
P = [rng.normal(0, .3, (n, D)), rng.normal(0, 1 / (C * D) ** .5, (C * D, H)), np.zeros(H), rng.normal(0, .02, (H, n)), np.zeros(n)]
M = [np.zeros_like(p) for p in P]; S = [np.zeros_like(p) for p in P]
def forward(x):
    E, W, b, U, c = P
    e = E[x].reshape(len(x), -1).astype(np.float32); h = np.tanh(e @ W + b)
    return e, h, h @ U + c
P = [p.astype(np.float32) for p in P]
t0, k = time.time(), 0
while time.time() - t0 < 220 and k < 12000:
    k += 1
    i = rng.integers(0, len(X), 128); x, y = X[i], Y[i]
    e, h, z = forward(x)
    q = np.exp(z - z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); q[np.arange(128), y] -= 1; q /= 128
    E, W, b, U, c = P
    dh = (q @ U.T) * (1 - h * h); de = (dh @ W.T).reshape(128, C, D)
    gE = np.zeros_like(E); np.add.at(gE, x, de)
    lr = 3e-3 if k < 8000 else 1e-3
    for j, g in enumerate([gE, e.T @ dh, dh.sum(0), h.T @ q, q.sum(0)]):
        M[j] = .9 * M[j] + .1 * g; S[j] = .99 * S[j] + .01 * g * g
        P[j] -= lr * (M[j] / (1 - .9 ** k)) / (np.sqrt(S[j] / (1 - .99 ** k)) + 1e-8)
def write(o, a, b):
    s = "^" * C + head(o, a, b)
    while len(s) < C + 70 and s[-1] != "$":
        s += V[int(forward(np.array([[I[c] for c in s[-C:]]]))[2].argmax())]
    return s[C:].rstrip("$")
def works(code, o, a, b):
    env = {}
    try:
        exec(code, {"__builtins__": {}}, env)
        return all(env[o](u, v) == eval(f"u {OPS[o]} v") for u, v in [(7, 3), (20, 6), (5, 9)])
    except Exception:
        return False
print("steps", k, "params", sum(p.size for p in P))
for name, ts in (("seen", train[:72]), ("held-out", test)):
    out = [(t, write(*t)) for t in ts]
    print(name, "correct", sum(works(c, *t) for t, c in out), "/", len(ts))
print(write(*test[0]))
bad = [c for t, c in out if not works(c, *t)]
if bad: print("--- a failure ---\n" + bad[0])
