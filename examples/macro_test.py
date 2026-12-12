import itertools, tempfile, os, sys
sys.path.insert(0, ".")
from weightsmith.cli import compile_file, run_file
d = tempfile.mkdtemp()
def go(name, prog, ref, widths):
    src, out = f"{d}/{name}.ir", f"{d}/{name}.safetensors"
    open(src, "w").write(prog)
    pr, net = compile_file(src, out)
    bad = n = 0
    for v in itertools.product(*[range(2 ** w) for w in widths.values()]):
        x = dict(zip(widths, v)); n += 1
        bad += run_file(out, **x) != ref(**x)
    print(f"{name}: units {net['n_units']} depth {net['depth']} wrong {bad}/{n} proofs_ok {all(pr.values())}")
    assert not bad
go("max", "input a 5\ninput b 5\ng = GEW a b\nm = MUX g a b\noutput g m", lambda a, b: {"g": int(a >= b), "m": max(a, b)}, {"a": 5, "b": 5})
go("mul", "input a 5\ninput b 5\np = MUL a b\noutput p", lambda a, b: {"p": a * b}, {"a": 5, "b": 5})
go("absdiff_like", "input a 4\ninput b 4\ninput c 4\ng = GEW a b\nm = MUX g a b\ns = ADD m c\nbig = GE s 20\noutput s big",
   lambda a, b, c: {"s": max(a, b) + c, "big": int(max(a, b) + c >= 20)}, {"a": 4, "b": 4, "c": 4})
