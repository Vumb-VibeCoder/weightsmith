"""Compile a finite-state machine (DFA) into exact recurrent-network weights. NumPy only, no training.
Per step:  u = relu(W1 @ [h, x] + b1)  (one unit per (state, symbol), fires iff h==state and x==symbol)
           h' = W2 @ u               (one-hot next state).  accept = acc @ h ; valid = sum(h).
An unknown symbol (all-zero x) kills h, so valid=0 -> the model REFUSES instead of guessing."""
import itertools, json
import numpy as np
from .export import save, load_with_meta

def explore(step, start, accepting, alphabet, max_states=256):
    """Build a DFA table from a Python step(state, symbol)->state (states must be hashable) by BFS over reachable states."""
    ids, order, delta = {start: 0}, [start], {}
    for s in order:
        for a in alphabet:
            t = step(s, a)
            if t not in ids:
                if len(ids) >= max_states: raise ValueError(f"more than {max_states} reachable states: not a small DFA")
                ids[t] = len(ids); order.append(t)
            delta[(ids[s], a)] = ids[t]
    return {"alphabet": list(alphabet), "n_states": len(ids), "delta": delta, "start": 0,
            "accepting": sorted(ids[s] for s in order if accepting(s))}

def compile_dfa(dfa, path):
    A, S = dfa["alphabet"], dfa["n_states"]
    W1 = np.zeros((S * A.__len__(), S + len(A))); W2 = np.zeros((S, S * len(A)))
    for s in range(S):
        for j, a in enumerate(A):
            u = s * len(A) + j
            W1[u, s] = 1; W1[u, S + j] = 1; W2[dfa["delta"][(s, a)], u] = 1
    acc = np.zeros(S); acc[dfa["accepting"]] = 1
    h0 = np.zeros(S); h0[dfa["start"]] = 1
    save({"W1": W1, "b1": -np.ones(S * len(A)), "W2": W2, "acc": acc, "h0": h0}, path,
         {"format": "weightsmith-fsm-v1", "alphabet": json.dumps(A), "n_states": S})

class Machine:
    def __init__(self, path):
        self.p, m = load_with_meta(path); self.alpha = json.loads(m["alphabet"]); self.ix = {a: i for i, a in enumerate(self.alpha)}
        self.S = int(m["n_states"])
    def __call__(self, seq):
        """Returns True/False, or None (refuse) if a symbol is outside the alphabet."""
        h = self.p["h0"]
        for a in seq:
            x = np.zeros(len(self.alpha))
            if a in self.ix: x[self.ix[a]] = 1
            u = np.maximum(self.p["W1"] @ np.concatenate([h, x]) + self.p["b1"], 0); h = self.p["W2"] @ u
        if h.sum() < .5: return None
        return bool(self.p["acc"] @ h > .5)

def verify(dfa, machine, max_len=8):
    """Exhaustive check of every string up to max_len against the DFA table itself; returns (cases, mismatches)."""
    cases = bad = 0
    for n in range(max_len + 1):
        for seq in itertools.product(dfa["alphabet"], repeat=n):
            s = dfa["start"]
            for a in seq: s = dfa["delta"][(s, a)]
            cases += 1; bad += (s in dfa["accepting"]) != machine(seq)
    return cases, bad
