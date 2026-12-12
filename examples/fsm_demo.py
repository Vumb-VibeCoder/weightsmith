"""python examples/fsm_demo.py : two compiled machines, verified exhaustively and against independent references."""
import sys, itertools; sys.path.insert(0, ".")
from weightsmith.fsm import explore, compile_dfa, Machine, verify
d = explore(lambda s, a: (s * 2 + int(a)) % 3, 0, lambda s: s == 0, "01"); compile_dfa(d, "/tmp/div3.safetensors"); m = Machine("/tmp/div3.safetensors")
print("div3", verify(d, m, 12), all(m(format(n, "b")) == (n % 3 == 0) for n in range(1, 5000)), "unknown symbol ->", m("012"))
def st(s, c):
    p, lb = s
    if p is None: return s
    if c == "b": return (None, None) if lb else (p, 1)
    return ((p + (c == "a")) % 2, 0)
d = explore(st, (0, 0), lambda s: s[0] == 0, "abc"); compile_dfa(d, "/tmp/ab.safetensors"); m = Machine("/tmp/ab.safetensors")
ref = lambda w: w.count("a") % 2 == 0 and "bb" not in w
print("even-a-no-bb", verify(d, m, 9), sum(m(w) != ref("".join(w)) for n in range(11) for w in itertools.product("abc", repeat=n)), "mismatches")
