"""Direct weight editing: closed-form rank-one edit of the output matrix (ROME-style).
No gradients. For input context c with hidden key h, W2' = W2 + outer(h, delta)/(h.h)
=> logits at c shift by exactly delta (other inputs shift by (h'.h/h.h)*delta = collateral)."""
import numpy as np
from .model import forward


def key_cov_inv(p, ctxs, ridge=1e-3):
    """Inverse (ridge) covariance of hidden keys over known data; whitens the edit direction."""
    _, H, _ = forward(p, ctxs)
    C = H.T @ H / len(H)
    return np.linalg.inv(C + ridge * np.trace(C) / len(C) * np.eye(len(C)))


def rank_one_edit(p, ctx_ids, target, margin=1.0, C_inv=None):
    """W2' = W2 + u delta^T / (u.h), u = C^-1 h (or h). Logits at ctx shift by exactly delta."""
    _, h, lg = forward(p, np.array([ctx_ids]))
    h, lg = h[0], lg[0]
    other = np.delete(lg, target).max()
    delta = np.zeros_like(lg)
    delta[target] = max(0.0, other + margin - lg[target])
    u = h if C_inv is None else C_inv @ h
    q = dict(p)
    q["W2"] = p["W2"] + np.outer(u, delta) / (u @ h)
    return q


def diff_stats(a, b):
    return {k: float(np.linalg.norm(b[k] - a[k])) for k in a if not np.array_equal(a[k], b[k])}
