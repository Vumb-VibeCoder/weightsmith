"""Algorithm-compiled weights: the weights ARE the algorithm (no data, no SGD, no randomness).

Law for 'a+b=' (single digits): numeric feature channel -> s = a+b is LINEAR in the input;
the answer comes from threshold units  g_t = [s >= t]  (tanh, +-1), gated by sentence form:
  A  ctx [\\n a + b =]   '=' at pos4 : emit tens-digit '1' if s>=10 else digit s
  B  ctx [a + b = c1]    '=' at pos3 : emit digit (s-10) if s>=10 else '\\n'
  C  ctx [+ b = c1 c2]   '=' at pos2 : emit '\\n'
Digit d logit = g_d - g_{d+1} (= 2*[s==d]); everything is a fixed formula of (V, K)."""
import numpy as np
from .model import K, VOCAB, STOI

S, G, C = 10.0, 400.0, 1.0


def compile_add():
    V, D, EQ, NL, ONE = len(VOCAB), len(VOCAB) + 1, STOI["="], STOI["\n"], STOI["1"]
    E = np.zeros((V, D))
    E[np.arange(V), np.arange(V)] = 1
    for d in range(10):
        E[d, V] = d  # numeric channel
    units = []  # (name, dict(row->weight), bias)

    def thr(form_pos, a_pos, b_pos, t):  # [s>=t] gated by '=' at form_pos
        return {a_pos * D + V: S, b_pos * D + V: S, form_pos * D + EQ: G}, -S * (t - 0.5) - G

    def form(pos):  # +1 iff '=' at pos
        return {pos * D + EQ: S}, -S * 0.5

    for t in range(0, 11):
        units.append((("A", t), *thr(4, 1, 3, t)))
    for t in range(10, 21):
        units.append((("B", t), *thr(3, 0, 2, t)))
    units.append((("hB",), *form(3)))
    units.append((("hC",), *form(2)))
    idx = {u[0]: j for j, u in enumerate(units)}
    R = len(units)
    W1, b1, W2, b2 = np.zeros((K * D, R)), np.zeros(R), np.zeros((R, V)), np.zeros(V)
    for j, (_, w, b) in enumerate(units):
        for r, x in w.items():
            W1[r, j] = x
        b1[j] = b
    for d in range(10):  # digit logits from differences of adjacent thresholds
        W2[idx[("A", d)], d] += C
        W2[idx[("A", d + 1)], d] -= C
        W2[idx[("B", 10 + d)], d] += C
        W2[idx[("B", 11 + d)], d] -= C
    W2[idx[("A", 10)], ONE] += C  # tens digit '1'
    b2[ONE] += C
    W2[idx[("hB",)], NL] += C
    W2[idx[("B", 10)], NL] -= C
    W2[idx[("hC",)], NL] += C
    b2[NL] += C
    return {"E": E, "W1": W1, "b1": b1, "W2": W2, "b2": b2}
