"""Rules (compiled) vs trained head vs both, on UD English EWT gold annotation.
Usage: python examples/hybrid_ud.py DATA_DIR dev|test"""
import re, sys, zlib, contextlib, io
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "examples")
with contextlib.redirect_stdout(io.StringIO()):
    import english_demo as E
from weightsmith.export import save

def read(path):
    text, rows = None, []
    for line in open(path, encoding="utf8"):
        if line.startswith("# text = "): text = line[9:].strip()
        elif line.strip() and line[0] != "#":
            c = line.split("\t")
            if c[0].isdigit(): rows.append(c)
        elif not line.strip() and rows:
            rel = {c[0]: c[7] for c in rows}
            y = (text.rstrip().endswith("?"),
                 any("Polarity=Neg" in c[5] or "PronType=Neg" in c[5] or c[2].lower() in ("not", "never") for c in rows),
                 any(c[2].lower() in ("if", "unless") and c[7] == "mark" and rel.get(c[6], "").startswith("advcl") for c in rows),
                 any(":pass" in c[7] for c in rows))
            yield text, [int(v) for v in y]
            rows = []

N = 1 << 17
def feats(text, compiled):
    w = ["<s>"] + re.findall(r"[a-z']+|[?.!,]", text.lower().replace("’", "'")) + ["</s>"]
    f = ["bias"] + w + [a + "_" + b for a, b in zip(w, w[1:])]
    sh = [x if x in E.VOCAB or x in "?.!,<s></s>" else ("-ed" if x.endswith("ed") else "-en" if x.endswith("en") else "-ing" if x.endswith("ing") else "w") for x in w]
    f += ["S:" + "_".join(sh[i:i + 3]) for i in range(len(sh) - 2)]
    if compiled:
        r = E.predict(text)
        f += [f"R{i}={v}" for i, v in enumerate(r)] * 1 + [f"A={E.predict.amb}"]
    return np.unique([zlib.crc32(x.encode()) % N for x in f])

def train(X, Y, epochs=8, lr=0.2):
    W = np.zeros((N, 4)); G = np.full((N, 4), 1e-8); rng = np.random.default_rng(0)
    for _ in range(epochs):
        for i in rng.permutation(len(X)):
            idx = X[i]
            g = 1 / (1 + np.exp(-np.clip(W[idx].sum(0), -30, 30))) - Y[i]
            G[idx] += g * g
            W[idx] -= lr * g / np.sqrt(G[idx])
    return W

def score(P, Y):
    out = []
    for j in range(4):
        tp = ((P[:, j] == 1) & (Y[:, j] == 1)).sum()
        out.append(2 * tp / max(P[:, j].sum() + Y[:, j].sum(), 1))
    return f"F1 q={out[0]:.3f} neg={out[1]:.3f} cond={out[2]:.3f} pass={out[3]:.3f} | all4={(P == Y).all(1).mean():.3f}"

d, split = sys.argv[1], sys.argv[2]
tr, ev = [list(read(f"{d}/en_ewt-ud-{s}.conllu")) for s in ("train", split)]
Ytr, Y = np.array([y for _, y in tr]), np.array([y for _, y in ev])
print(f"train {len(tr)} {split} {len(ev)} positives {Y.sum(0).tolist()}")
R = np.array([E.predict(t) for t, _ in ev]); print("rules only     ", score(R, Y))
for name, comp in (("learned only  ", False), ("learned+rules ", True)):
    W = train([feats(t, comp) for t, _ in tr], Ytr)
    z = np.array([W[feats(t, comp)].sum(0) for t, _ in ev])
    print(name, score((z > 0).astype(int), Y))
    p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    for tau in (0.9, 0.98):
        sure = (np.maximum(p, 1 - p) >= tau).all(1)
        print(f"   confident>={tau}: covers {sure.mean():.3f}, all4 on covered {((p > .5) == Y)[sure].all(1).mean():.3f}")
    if comp and split == "test":
        save({"W": W}, "/tmp/head.safetensors")
# Routing chosen on DEV only: head for "question", compiled rules for the other three.
H = (z > 0).astype(int)
S = np.column_stack([H[:, 0], R[:, 1], R[:, 2], R[:, 3]])
print("routed (final)", score(S, Y))
