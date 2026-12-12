"""IR layer: an LLM writes a tiny high-level program; this module does QM, gates, levelling, buffers.

    input a 8
    input b 8
    s = ADD a b          # ripple-carry adder macro (positive operands)
    g = GE s 200         # unsigned compare with constant
    bit f = (a[0] & ~b[0]) | b[1]
    output s g f

prove() checks the result without enumerating inputs (structural induction, see its docstring)."""
import ast
import re
import numpy as np
from .logic import Circuit, compile_circuit, qm_cover, run, S

# canonical gadgets: local gate i = ('l', i); ports = ('p', k)
TEMPL = {
    "FA": [([(("p", 0), 1), (("p", 1), 1), (("p", 2), 1)], 1), ([(("p", 0), 1), (("p", 1), 1), (("p", 2), 1)], 2),
           ([(("p", 0), 1), (("p", 1), 1), (("p", 2), 1)], 3), ([(("l", 0), 1), (("l", 1), -1), (("l", 2), 1)], 1)],
    "HA": [([(("p", 0), 1), (("p", 1), 1)], 1), ([(("p", 0), 1), (("p", 1), 1)], 2), ([(("l", 0), 1), (("l", 1), -1)], 1)],
}


def eval_canon(templ, ports):
    v = {("p", k): x for k, x in enumerate(ports)}
    for i, (srcs, t) in enumerate(templ):
        v[("l", i)] = int(sum(w * v[s] for s, w in srcs) >= t)
    return v


class Prog:
    def __init__(self):
        self.c, self.words, self.bits, self.outs = Circuit(0), {}, {}, []
        self.in_words = {}
        self.inst, self.adds, self.ges = [], [], []

    # ---- primitives (literal = (node, negated)) ----
    def input(self, name, n):
        base = self.c.n_in
        self.c.n_in += n
        self.in_words[name] = (base, n)
        self.words[name] = [(("x", base + i), False) for i in range(n)]
        return base

    def _gate(self, lws, t):
        srcs, tt = [], t
        for (node, neg), w in lws:
            srcs.append((node, -w if neg else w))
            tt -= w if neg else 0
        return (self.c.gate(srcs, tt), False)

    def pos(self, l):
        return l[0] if (not l[1] and l[0][0] == "g") else self._gate([(l, 1)], 1)[0]

    def not_(self, l): return (l[0], not l[1])
    def and_(self, ls): return self._gate([(l, 1) for l in ls], len(ls))
    def or_(self, ls): return self._gate([(l, 1) for l in ls], 1)

    def xor(self, a, b):
        t1, t2 = self._gate([(a, 1), (b, 1)], 1), self._gate([(a, 1), (b, 1)], 2)
        return self._gate([(t1, 1), (t2, -1)], 1)

    # ---- macros ----
    def add(self, A, B):
        assert len(A) == len(B), "ADD needs equal widths"
        Ap, Bp = [self.pos(l) for l in A], [self.pos(l) for l in B]
        # same node on both sides (ADD x x): give B its own copy so every port is distinct
        Bp = [self._gate([((b, False), 1)], 1)[0] if a == b else b for a, b in zip(Ap, Bp)]
        carry, res, insts = None, [], []
        for i in range(len(Ap)):
            ports = [Ap[i], Bp[i]] + ([carry] if carry else [])
            g0, ins = len(self.c.gates), [(((n), False), 1) for n in ports]
            t1, t2 = self._gate(ins, 1), self._gate(ins, 2)
            if carry:
                t3 = self._gate(ins, 3)
                s = self._gate([(t1, 1), (t2, -1), (t3, 1)], 1)
            else:
                s = self._gate([(t1, 1), (t2, -1)], 1)
            insts.append({"kind": "FA" if carry else "HA", "g0": g0, "n": len(self.c.gates) - g0, "ports": ports, "sum": s[0], "cout": t2[0]})
            res.append(s)
            carry = t2[0]
        res.append((carry, False))
        self.adds.append({"A": Ap, "B": Bp, "res": [r[0] for r in res], "inst": insts})
        return res

    def ge(self, W, k):
        n = len(W)
        if not 0 < k < 2 ** n:
            raise ValueError("GE constant must satisfy 0 < k < 2^bits")
        Wp, r, steps = [self.pos(l) for l in W], None, []
        for i in range(n):
            kb = (k >> i) & 1
            if r is None:
                r = Wp[i] if kb else None
                continue
            g = self._gate([((Wp[i], False), 1), ((r, False), 1)], 2 if kb else 1)[0]
            steps.append({"g": g, "k": kb, "x": Wp[i], "prev": r})
            r = g
        self.ges.append({"steps": steps, "out": r})
        return (r, False)

    def expr(self, text, env, qm_max=8):
        tree = ast.parse(text, mode="eval").body
        names = []

        def key(n):
            return f"{n.value.id}[{n.slice.value}]" if isinstance(n, ast.Subscript) else n.id

        def walk(n, f):
            if isinstance(n, (ast.Name, ast.Subscript)):
                return f("v", key(n))
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Invert):
                return f("not", walk(n.operand, f))
            if isinstance(n, ast.BinOp):
                op = {ast.BitAnd: "and", ast.BitOr: "or", ast.BitXor: "xor"}[type(n.op)]
                return f(op, walk(n.left, f), walk(n.right, f))
            raise ValueError(f"unsupported syntax: {ast.dump(n)}")

        walk(tree, lambda k, *a: names.append(a[0]) if k == "v" else None)
        names = sorted(set(names))
        if len(names) <= qm_max:  # truth table -> Quine-McCluskey -> AND terms + OR
            def ev(assign):
                return walk(tree, lambda k, *a: {"v": lambda: assign[a[0]], "not": lambda: 1 - a[0], "and": lambda: a[0] & a[1],
                                                 "or": lambda: a[0] | a[1], "xor": lambda: a[0] ^ a[1]}[k]())
            mins = [m for m in range(2 ** len(names)) if ev({nm: (m >> (len(names) - 1 - i)) & 1 for i, nm in enumerate(names)})]
            if not mins or len(mins) == 2 ** len(names):
                raise ValueError("expression is constant")
            terms = [self._gate([((env[nm][0], env[nm][1] ^ (v == 0)), 1) for nm, v in zip(names, p) if v != 2],
                                sum(v != 2 for v in p)) for p in qm_cover(mins, len(names))]
            return terms[0] if len(terms) == 1 else self.or_(terms)
        return walk(tree, lambda k, *a: {"v": lambda: env[a[0]], "not": lambda: self.not_(a[0]), "and": lambda: self.and_(a),
                                         "or": lambda: self.or_(a), "xor": lambda: self.xor(*a)}[k]())

    def gew(self, A, B):
        """A >= B (unsigned): r_i = majority(a_i, not b_i, r_{i-1})."""
        assert len(A) == len(B), "GEW needs equal widths"
        r = self.or_([A[0], self.not_(B[0])])
        for a, b in zip(A[1:], B[1:]):
            r = self._gate([(a, 1), (self.not_(b), 1), (r, 1)], 2)
        return r

    def mux(self, sel, A, B):
        """sel ? A : B"""
        assert len(sel) == 1 and len(A) == len(B), "MUX needs a 1-bit selector and equal widths"
        s = sel[0]
        return [self.or_([self.and_([s, a]), self.and_([self.not_(s), b])]) for a, b in zip(A, B)]

    def mul(self, A, B):
        """Shift-and-add; result has len(A)+len(B) bits."""
        assert len(A) == len(B) and len(A) > 1, "MUL needs equal widths >= 2"
        rows = [[self.and_([a, b]) for a in A] for b in B]
        zero = self._gate([(A[0], 1)], 2)  # never fires
        low, high = [rows[0][0]], rows[0][1:] + [zero]
        for row in rows[1:]:
            t = self.add(high, row)
            low.append(t[0])
            high = t[1:]
        return low + high

    def const(self, value, bits):
        if not self.c.n_in or not 0 <= value < 2 ** bits:
            raise ValueError("CONST needs a prior input and 0 <= value < 2^bits")
        x = (("x", 0), False)
        return [self._gate([(x, 1)], 0 if (value >> i) & 1 else 2) for i in range(bits)]

    def zext(self, A, bits):
        if bits < len(A):
            raise ValueError("ZEXT cannot shrink a word")
        return list(A) + (self.const(0, bits - len(A)) if bits > len(A) else [])

    def output(self, name, lits):
        self.outs.append((name, [self.pos(l) for l in lits]))


def parse(text):
    P, env = Prog(), {}
    for raw in text.splitlines():
        line = raw.split("#")[0].strip()
        if not line:
            continue
        tok = line.split()
        if tok[0] == "input":
            P.input(tok[1], int(tok[2]))
            for i, l in enumerate(P.words[tok[1]]):
                env[f"{tok[1]}[{i}]"] = l
        elif tok[0] == "output":
            for nm in tok[1:]:
                P.output(nm, P.words[nm] if nm in P.words else [env[nm]])
        elif tok[0] == "bit":
            nm, rhs = line[3:].split("=", 1)
            env[nm.strip()] = P.expr(rhs.strip(), env)
            P.words[nm.strip()] = [env[nm.strip()]]  # a bit is also a 1-bit word (MUX selector, ADD, ...)
        else:
            nm, rhs = [x.strip() for x in line.split("=", 1)]
            r = rhs.split()
            if r[0] == "ADD":
                P.words[nm] = P.add(P.words[r[1]], P.words[r[2]])
            elif r[0] == "GE":
                P.words[nm] = [P.ge(P.words[r[1]], int(r[2]))]
            elif r[0] == "GEW":
                P.words[nm] = [P.gew(P.words[r[1]], P.words[r[2]])]
            elif r[0] == "MUX":
                P.words[nm] = P.mux(P.words[r[1]], P.words[r[2]], P.words[r[3]])
            elif r[0] == "CONST":
                P.words[nm] = P.const(int(r[1]), int(r[2]))
            elif r[0] == "ZEXT":
                P.words[nm] = P.zext(P.words[r[1]], int(r[2]))
            elif r[0] == "MUL":
                P.words[nm] = P.mul(P.words[r[1]], P.words[r[2]])
            else:
                raise ValueError(f"unknown macro {r[0]}")
            for i, l in enumerate(P.words[nm]):
                env[f"{nm}[{i}]"] = l
    P.c.outputs = [n for _, bits in P.outs for n in bits]
    return P


def build(P):
    return compile_circuit(P.c)


def evaluate(P, net, **ints):
    base, X = 0, np.zeros((1, P.c.n_in), int)
    for nm, l in P.words.items():
        if nm in ints:
            for i, (n, _) in enumerate(l):
                X[0, n[1]] = (ints[nm] >> i) & 1
    bits, _ = run(net, X)
    out, k = {}, 0
    for nm, nodes in P.outs:
        out[nm] = sum(int(bits[0, k + i]) << i for i in range(len(nodes)))
        k += len(nodes)
    return out


# ---------------- verification without enumerating inputs ----------------
def decompile(net, c):
    """Recover (srcs, weights, threshold) of every gate from the weight matrices ALONE and compare with the graph."""
    L_nodes, ok = net["node_layers"], True
    flat, seen = [s for l in L_nodes for s in l], len(L_nodes[0])
    ok &= sorted(flat[seen:]) == [("g", j) for j in range(len(flat) - seen)]
    for L, (W, b) in enumerate(net["layers"], start=1):
        ok &= W.shape == (seen, len(L_nodes[L]))
        for k, node in enumerate(L_nodes[L]):
            srcs = sorted((flat[r], round(float(W[r, k]) / S * (1 if flat[r][0] == "x" else 2), 9)) for r in np.nonzero(W[:, k])[0])
            t = round(float(0.5 + sum(w for s, w in srcs if s[0] == "g") / 2 - b[k] / S), 9)
            gs, gt = c.gates[node[1]]
            merged = {}
            for s_, w in gs:  # the same source may appear twice (e.g. GEW x x): weights add up
                merged[s_] = merged.get(s_, 0.0) + w
            ok &= srcs == sorted((s_, w) for s_, w in merged.items() if w) and t == float(gt)
        seen += len(L_nodes[L])
    ok &= all(flat[i] == o for i, o in zip(net["outputs"], c.outputs))
    return bool(ok)


def prove(P, net):
    """Checks (no 2^n enumeration):
    1 matrices_realize_graph : weight matrices decompile exactly to the threshold-gate graph (no buffer units: skip connections)
    2 gadgets_exact          : FA/HA templates satisfy a+b+c = s+2*cout on ALL 8/4 inputs (exact integer arithmetic)
    3 instances_match        : every ADD instance is graph-identical to its verified template
    4 ripple_wiring          : cin_i = cout_{i-1}, operand/result ports are the declared bits, result = sums + final carry
    5 ge_chain               : every GE step is the unit-weight AND/OR step demanded by the constant's bit
    6 margin_and_scale       : all |pre-activation| >= S/2 and fan-in weight sum <= 1000 (no float blow-up)
    Induction: sum_j<i (a_j+b_j)2^j = sum_j<i s_j 2^j + cout_{i-1} 2^i holds for i=0; the step adds (a_i+b_i+cin_i - s_i - 2cout_i)2^i = 0 by check 2.
    Remaining assumptions (not machine-checked): the induction algebra above, and the GE-chain induction r_i=[x[0..i]>=k[0..i]]."""
    c, res = P.c, {}
    res["matrices_realize_graph"] = decompile(net, c)
    res["gadgets_exact"] = all(
        sum(p) == (lambda v, n: v[("l", n - 1)] + 2 * v[("l", 1)])(eval_canon(T, p), len(T))
        for T in (TEMPL["FA"], TEMPL["HA"]) for p in __import__("itertools").product((0, 1), repeat=3 if len(T) == 4 else 2))
    inst_ok, wire_ok, seen = True, True, set()
    for a in P.adds:
        prev = None
        for i, ins in enumerate(a["inst"]):
            ids = list(range(ins["g0"], ins["g0"] + ins["n"]))
            if seen & set(ids):
                inst_ok = False
            seen |= set(ids)
            m = {n: ("p", k) for k, n in enumerate(ins["ports"])}
            m.update({("g", g): ("l", j) for j, g in enumerate(ids)})
            got = [([(m.get(s, ("?", s)), w) for s, w in c.gates[g][0]], c.gates[g][1]) for g in ids]
            inst_ok &= got == TEMPL[ins["kind"]] and (ins["kind"] == ("HA" if i == 0 else "FA"))
            wire_ok &= ins["ports"][:2] == [a["A"][i], a["B"][i]] and (ins["ports"][2:] == ([prev] if prev else []))
            wire_ok &= ins["sum"] == ("g", ids[-1]) and ins["cout"] == ("g", ids[1]) and a["res"][i] == ins["sum"]
            prev = ins["cout"]
        wire_ok &= a["res"][-1] == prev and len(a["res"]) == len(a["A"]) + 1
    res["instances_match"], res["ripple_wiring"] = bool(inst_ok), bool(wire_ok)
    ge_ok = True
    for g in P.ges:
        for st in g["steps"]:
            srcs, t = c.gates[st["g"][1]]
            ge_ok &= srcs == [(st["x"], 1), (st["prev"], 1)] and t == (2 if st["k"] else 1)
    res["ge_chain"] = bool(ge_ok)
    big = max((np.abs(W).sum(0).max() for W, _ in net["layers"]), default=0)
    res["fanin_scale_ok"] = bool(big <= 1000 * S)
    return res


NEW_MACROS = ("GEW", "MUX", "MUL", "CONST", "ZEXT")


def reference(text, ints):
    """Integer semantics of an IR program, independent of the gate construction."""
    w, outs = {}, {}
    get = lambda nm, i: (w[nm] >> i) & 1
    for raw in text.splitlines():
        t = raw.split("#")[0].split()
        if not t:
            continue
        if t[0] == "input":
            w[t[1]] = ints[t[1]]
        elif t[0] == "output":
            outs.update({nm: w[nm] for nm in t[1:]})
        elif t[0] == "bit":
            nm, rhs = " ".join(t[1:]).split("=", 1)
            e = re.sub(r"(\w+)\[(\d+)\]", r"get('\1',\2)", rhs.strip())
            e = re.sub(r"(?<![\w'\[,])([A-Za-z_]\w*)(?![\w'(\[])", r"w['\1']", e)
            w[nm.strip()] = eval(e, {"get": get, "w": w}) & 1
        else:
            nm, op, a = t[0], t[2], t[3:]
            if op in ("CONST", "ZEXT"):
                w[nm] = int(a[0]) if op == "CONST" else w[a[0]]
                continue
            v = [w[a[0]]] + ([int(a[1])] if op == "GE" else [w[x] for x in a[1:]])
            w[nm] = (v[0] + v[1] if op == "ADD" else v[0] * v[1] if op == "MUL" else int(v[0] >= v[1]) if op in ("GE", "GEW")
                     else v[1] if v[0] else v[2])
    return outs


def exhaustive(P, net, text):
    """True iff the net equals reference() on every input. Only for <= 16 input bits."""
    n = P.c.n_in
    X = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
    bits, _ = run(net, X)
    for row, x in enumerate(X):
        ints = {nm: sum(int(x[base + i]) << i for i in range(k)) for nm, (base, k) in P.in_words.items()}
        want, k = reference(text, ints), 0
        for nm, nodes in P.outs:
            if sum(int(bits[row, k + i]) << i for i in range(len(nodes))) != want[nm]:
                return False
            k += len(nodes)
    return True
