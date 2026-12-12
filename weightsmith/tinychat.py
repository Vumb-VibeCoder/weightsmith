"""NumPy-only: PPMI-SVD embeddings (closed form) + a small causal transformer trained from random weights.
python -m weightsmith.tinychat train DATA_DIR model.safetensors SECONDS | chat model.safetensors "hi"
SECONDS is wall-clock training time (float); use steps=N instead for a fixed, reproducible number of steps. Needs only NumPy. Run from the repo root (or set PYTHONPATH to it).
chat prints the reply, or "(declined: ...)" when the input is mostly out-of-vocabulary. Chat(path)(text) returns None then.""" 
import glob, json, re, sys, time
import numpy as np
from .export import save, load_with_meta

PAT = r"[a-z0-9']+|[^\sa-z0-9']"
tok = lambda s: re.findall(PAT, s.lower())
L, D, H, NL = 32, 96, 4, 2

def read_pairs(d):
    pairs = []
    for f in sorted(glob.glob(d + "/*.yml")):
        q = None
        for line in open(f, encoding="utf8"):
            if line.startswith("- - "): q = line[4:].strip().strip('"')
            elif line.startswith("  - ") and q:
                pairs.append((q, line[4:].strip().strip('"'))); q = None
    return [(q, a) for q, a in pairs if len(tok(q)) + len(tok(a)) + 2 <= L]

def embeddings(seqs, V):
    C = np.zeros((V, V))
    for s in seqs:
        for i, a in enumerate(s):
            for b in s[max(0, i - 3):i]: C[a, b] += 1; C[b, a] += 1
    P = C * C.sum() / np.maximum(np.outer(C.sum(1), C.sum(0)), 1)
    U, S, _ = np.linalg.svd(np.log(np.maximum(P, 1)))
    E = U[:, :D] * np.sqrt(S[:D])
    return (E / (E.std() + 1e-9) * 0.1).astype(np.float32)

def init(E, rng):
    V = len(E); r = lambda *s, k=0.02: (rng.standard_normal(s) * k).astype(np.float32)
    p = {"E": E, "P": r(L, D)}
    for l in range(NL):
        p.update({f"a{l}": r(D, 3 * D), f"o{l}": r(D, D), f"u{l}": r(D, 4 * D), f"d{l}": r(4 * D, D)})
    return p

def norm(x):
    m = x.mean(-1, keepdims=True); s = np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-5)
    return (x - m) / s, ((x - m) / s, s)

def dnorm(g, c):
    y, s = c
    return (g - g.mean(-1, keepdims=True) - y * (g * y).mean(-1, keepdims=True)) / s

def forward(p, x):
    B, T = x.shape; h = p["E"][x] + p["P"][:T]; caches = []
    mask = np.triu(np.full((T, T), -1e9, np.float32), 1)
    for l in range(NL):
        n1, c1 = norm(h)
        q, k, v = (n1 @ p[f"a{l}"]).reshape(B, T, 3, H, D // H).transpose(2, 0, 3, 1, 4)
        z = q @ k.swapaxes(-1, -2) / np.sqrt(D // H) + mask
        A = np.exp(z - z.max(-1, keepdims=True)); A /= A.sum(-1, keepdims=True)
        o = (A @ v).transpose(0, 2, 1, 3).reshape(B, T, D); h = h + o @ p[f"o{l}"]
        n2, c2 = norm(h); m = np.maximum(n2 @ p[f"u{l}"], 0); h = h + m @ p[f"d{l}"]
        caches.append((n1, c1, q, k, v, A, o, n2, c2, m))
    nf, cf = norm(h)
    return nf @ p["E"].T * (D ** -0.5) * 4, (caches, nf, cf)     # tied output weights

def backward(p, x, cache, dz):
    B, T = x.shape; caches, nf, cf = cache; g = {k: np.zeros_like(v) for k, v in p.items()}
    k4 = 4 * D ** -0.5
    g["E"] += dz.reshape(-1, dz.shape[-1]).T @ nf.reshape(-1, D) * k4
    dh = dnorm(dz @ p["E"] * k4, cf)
    mm = lambda a, b: a.reshape(-1, a.shape[-1]).T @ b.reshape(-1, b.shape[-1])
    for l in reversed(range(NL)):
        n1, c1, q, k, v, A, o, n2, c2, m = caches[l]
        g[f"d{l}"] = mm(m, dh); dm = (dh @ p[f"d{l}"].T) * (m > 0)
        g[f"u{l}"] = mm(n2, dm); dh = dh + dnorm(dm @ p[f"u{l}"].T, c2)
        g[f"o{l}"] = mm(o, dh)
        do = (dh @ p[f"o{l}"].T).reshape(B, T, H, D // H).transpose(0, 2, 1, 3)
        dv = A.swapaxes(-1, -2) @ do; dA = do @ v.swapaxes(-1, -2)
        dzz = A * (dA - (dA * A).sum(-1, keepdims=True)) / np.sqrt(D // H)
        dq = dzz @ k; dk = dzz.swapaxes(-1, -2) @ q
        dqkv = np.stack([dq, dk, dv]).transpose(1, 3, 0, 2, 4).reshape(B, T, 3 * D)
        g[f"a{l}"] = mm(n1, dqkv); dh = dh + dnorm(dqkv @ p[f"a{l}"].T, c1)
    np.add.at(g["E"], x, dh); g["P"][:T] += dh.sum(0)
    return g

def train(data, out, seconds, steps=None):
    pairs = read_pairs(data)
    vocab = ["<pad>", "<unk>", "<sep>", "<end>"] + sorted({w for q, a in pairs for w in tok(q) + tok(a)})
    ix = {w: i for i, w in enumerate(vocab)}
    seqs = [[ix[w] for w in tok(q)] + [2] + [ix[w] for w in tok(a)] + [3] for q, a in pairs]
    S = np.zeros((len(seqs), L), int); Y = np.zeros((len(seqs), L), int)
    for i, s in enumerate(seqs):
        S[i, :len(s) - 1] = s[:-1]
        cut = s.index(2); Y[i, cut:len(s) - 1] = s[cut + 1:]          # learn replies only
    rng = np.random.default_rng(0)
    try:
        t, m = load_with_meta(out); p = {k: v.astype(np.float32) for k, v in t.items()}
    except FileNotFoundError:
        p = init(embeddings(seqs, len(vocab)), rng)
    M = {k: 0 for k in p}; V2 = {k: 0 for k in p}; t0 = time.time(); step = 0; order = []
    while (step < steps) if steps else (time.time() - t0 < seconds):
        if len(order) < 24: order = list(rng.permutation(len(S)))
        ids, order = order[:24], order[24:]; step += 1
        if step % 200 == 0: print(f"step {step} {time.time()-t0:.0f}s", file=sys.stderr, flush=True)
        T = int(max(len(seqs[i]) for i in ids)) - 1
        x, y = S[ids, :T], Y[ids, :T]
        z, c = forward(p, x)
        pr = np.exp(z - z.max(-1, keepdims=True)); pr /= pr.sum(-1, keepdims=True)
        use = y > 0; n = use.sum(); loss = -np.log(pr[use, y[use]] + 1e-9).mean()
        pr[use, y[use]] -= 1; pr *= use[..., None] / n
        g = backward(p, x, c, pr.astype(np.float32))
        for k in p:
            M[k] = .9 * M[k] + .1 * g[k]; V2[k] = .99 * V2[k] + .01 * g[k] ** 2
            p[k] -= 2e-3 * (M[k] / (1 - .9 ** step)) / (np.sqrt(V2[k] / (1 - .99 ** step)) + 1e-8)
    save(p, out, {"format": "weightsmith-tinychat-v1", "pattern": PAT, "vocab": json.dumps(vocab), "ctx": L})
    print(f"pairs {len(pairs)} vocab {len(vocab)} params {sum(v.size for v in p.values())} steps {step} loss {loss:.3f}")

class Chat:
    def __init__(self, path):
        t, m = load_with_meta(path); self.p = {k: v.astype(np.float32) for k, v in t.items()}
        self.vocab = json.loads(m["vocab"]); self.ix = {w: i for i, w in enumerate(self.vocab)}; self.pat = m["pattern"]

    def __call__(self, text, guard=True):
        w = re.findall(self.pat, text.lower())
        if not w or len(w) > L - 4 or sum(x in self.ix for x in w) / len(w) < 0.6: return None
        s = [self.ix.get(x, 1) for x in w] + [2]; out = []
        while len(s) < L:
            n = int(forward(self.p, np.array([s]))[0][0, -1, 3:].argmax()) + 3
            if n == 3: break
            s.append(n); out.append(self.vocab[n])
            if guard and len(out) >= 6 and any(out[i:i+3] == out[-3:] for i in range(len(out) - 6)): out = out[:-3]; break   # stop repeated 3-grams
            if guard and len(out) >= 3 and out[-1] == out[-2] == out[-3]: out = out[:-2]; break
        return " ".join(out)

if __name__ == "__main__":
    if sys.argv[1] == "train":
        a4 = sys.argv[4]; train(sys.argv[2], sys.argv[3], 0 if a4.startswith("steps=") else float(a4), int(a4[6:]) if a4.startswith("steps=") else None)
    else:
        r = Chat(sys.argv[2])(sys.argv[3])
        print(r if r is not None else "(declined: input mostly out-of-vocabulary or too long)")
