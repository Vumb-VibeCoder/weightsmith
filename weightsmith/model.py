"""Tiny context-window LM in pure NumPy with hand-written backprop.
Weights are plain arrays in a dict -> every skill can read, train, edit, export them."""
import numpy as np

VOCAB = list("0123456789+=\n")
STOI = {c: i for i, c in enumerate(VOCAB)}
K = 5  # context length


def set_vocab(chars):
    """Set the characters for a new task ("\n" = end/pad is added). Call BEFORE init_params/train."""
    VOCAB[:] = sorted(set(chars) - {"\n"}) + ["\n"]
    STOI.clear()
    STOI.update({c: i for i, c in enumerate(VOCAB)})


def enc(s):
    return [STOI[c] for c in s]


def dec(ids):
    return "".join(VOCAB[i] for i in ids)


def init_params(d=8, h=128, seed=0):
    r = np.random.default_rng(seed)
    v = len(VOCAB)
    return {
        "E": r.normal(0, 0.5, (v, d)),
        "W1": r.normal(0, 1 / np.sqrt(K * d), (K * d, h)),
        "b1": np.zeros(h),
        "W2": r.normal(0, 1 / np.sqrt(h), (h, v)),
        "b2": np.zeros(v),
    }


def forward(p, ctx):
    """ctx: (N,K) int array -> (x, h, logits)."""
    x = p["E"][ctx].reshape(len(ctx), -1)
    h = np.tanh(x @ p["W1"] + p["b1"])
    return x, h, h @ p["W2"] + p["b2"]


def loss_and_grads(p, ctx, y):
    x, h, lg = forward(p, ctx)
    lg = lg - lg.max(1, keepdims=True)
    pr = np.exp(lg)
    pr /= pr.sum(1, keepdims=True)
    n = len(y)
    loss = -np.log(pr[np.arange(n), y] + 1e-12).mean()
    dl = pr
    dl[np.arange(n), y] -= 1
    dl /= n
    g = {"W2": h.T @ dl, "b2": dl.sum(0)}
    dz = (dl @ p["W2"].T) * (1 - h * h)
    g["W1"], g["b1"] = x.T @ dz, dz.sum(0)
    dx = (dz @ p["W1"].T).reshape(n, K, -1)
    gE = np.zeros_like(p["E"])
    np.add.at(gE, ctx, dx)
    g["E"] = gE
    return loss, g


def next_token(p, ctx_ids):
    _, _, lg = forward(p, np.array([ctx_ids]))
    return int(lg[0].argmax())


def generate(p, prompt, max_new=4):
    ids = enc("\n" * K + prompt)
    out = []
    for _ in range(max_new):
        t = next_token(p, ids[-K:])
        if VOCAB[t] == "\n":
            break
        out.append(t)
        ids.append(t)
    return dec(out)
