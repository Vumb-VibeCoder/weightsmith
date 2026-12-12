"""Train from random init (Adam, manual grads)."""
import numpy as np
from .model import K, enc, init_params, loss_and_grads, generate


def make_pairs():
    return [(a, b) for a in range(10) for b in range(10)]


def add_task(a, b):
    """A task maps one probe (any tuple) to (prompt, answer). Only the last K=5 characters are visible."""
    return f"{a}+{b}=", str(a + b)


def make_data(pairs, answer_only=False, task=add_task):
    X, Y = [], []
    for probe in pairs:
        prompt, answer = task(*probe)
        s = enc("\n" * K + prompt + answer + "\n")
        for i in range(K + len(prompt) if answer_only else K + 1, len(s)):  # operands are free inputs; answer_only keeps only the answer
            X.append(s[i - K:i])
            Y.append(s[i])
    return np.array(X), np.array(Y)


def accuracy(p, pairs, task=add_task):
    return float(np.mean([generate(p, q, max_new=len(a) + 1) == a for q, a in (task(*x) for x in pairs)]))


def train(pairs, steps=1500, lr=3e-3, seed=0, log=200, answer_only=False, task=add_task, **init_kw):
    p = init_params(seed=seed, **init_kw)
    X, Y = make_data(pairs, answer_only, task)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    b1, b2 = 0.9, 0.999
    for t in range(1, steps + 1):
        loss, g = loss_and_grads(p, X, Y)
        for k in p:
            m[k] = b1 * m[k] + (1 - b1) * g[k]
            v2[k] = b2 * v2[k] + (1 - b2) * g[k] ** 2
            p[k] -= lr * (m[k] / (1 - b1 ** t)) / (np.sqrt(v2[k] / (1 - b2 ** t)) + 1e-8)
        if log and t % log == 0:
            print(f"step {t:5d} loss {loss:.4f} acc {accuracy(p, pairs, task):.2f}")
    return p
