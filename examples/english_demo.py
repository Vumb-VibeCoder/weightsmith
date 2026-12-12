"""Compiled (not trained) English cue recogniser: a lexicon matrix + a recurrent threshold-net cell."""
import re, sys, tempfile
import numpy as np
sys.path.insert(0, ".")
from weightsmith.cli import compile_file
from weightsmith.ir import parse, build

LEX = {
 "say": "wonder wonders wondered ask asks asked know knows see",
 "prep": "in with about of by at",
 "wh": "what who where when why how which whose",
 "aux": "do does did can could will would shall should may might must have has had",
 "be": "am is are was were be been being isn't aren't wasn't weren't",
 "ng": "not no never nothing nobody none don't doesn't didn't can't won't isn't aren't wasn't weren't haven't hasn't couldn't shouldn't wouldn't",
 "cnd": "if unless",
 "pp": "made done written taken given seen known built broken eaten stolen sent told found sold held chosen driven spoken kept left paid read",
 "adv": "quickly already never just also often always completely not",
}
COLS = list(LEX) + ["qm"]
VOCAB = sorted({w for v in LEX.values() for w in v.split()} | {"?"})
E = np.zeros((len(VOCAB) + 1, len(COLS)))          # embedding weights; last row = unknown word
for i, w in enumerate(VOCAB):
    for j, c in enumerate(COLS):
        E[i, j] = w == "?" if c == "qm" else w in LEX[c].split()
STATE = ["st", "fq", "neg", "cond", "bee", "pas", "said", "bepp", "amb"]
PROG = "".join(f"input {n} 1\n" for n in ["tok"] + COLS + ["s_" + s for s in STATE]) + """
bit st = tok[0] | s_st[0]
bit fq = s_fq[0] | (~s_st[0] & (wh[0] | aux[0] | be[0]))
bit neg = s_neg[0] | ng[0]
bit cond = s_cond[0] | cnd[0]
bit bee = be[0] | (s_bee[0] & adv[0])
bit pas = s_pas[0] | (s_bee[0] & pp[0])
bit said = s_said[0] | say[0]
bit bepp = s_bee[0] & pp[0]
bit amb = s_amb[0] | (s_said[0] & cnd[0]) | (s_bepp[0] & prep[0])
bit q = qm[0]
output st fq neg cond bee pas said bepp amb q
"""
d = tempfile.mkdtemp(); open(f"{d}/c.ir", "w").write(PROG)
proofs, _ = compile_file(f"{d}/c.ir", f"{d}/cell.safetensors")
assert all(proofs.values()), proofs
P = parse(PROG); net = build(P)

def step(x):
    h = x[None, :]
    for W, b in net["layers"]:
        h = np.concatenate([h, np.tanh(h @ W + b)], 1)
    return (h[0, net["outputs"]] > 0).astype(float)

def predict(text):
    s = np.zeros(len(STATE) + 1)
    for w in re.findall(r"[a-z']+|\?", text.lower().replace("’", "'")):
        f = E[VOCAB.index(w) if w in VOCAB else -1].copy()
        if w not in VOCAB and len(w) > 3 and w.endswith("ed"):
            f[COLS.index("pp")] = 1                  # suffix rule, lives in the tokenizer, not in weights
        s = step(np.concatenate([[1], f, s[:len(STATE)]]))
    o = dict(zip(STATE + ["q"], s.astype(int)))
    predict.amb = int(o["amb"])
    return (o["fq"] & o["q"], o["neg"], o["cond"], o["pas"])   # question, negation, conditional, passive

# gold labels: (question, negation, conditional, passive)
TESTS = [
 ("Where do you live?",1,0,0,0), ("She is reading a book.",0,0,0,0), ("The window was broken by the boys.",0,0,0,1),
 ("I do not like coffee.",0,1,0,0), ("If it rains, we will stay home.",0,0,1,0), ("Can you help me?",1,0,0,0),
 ("The cake was quickly eaten.",0,0,0,1), ("He never calls his mother.",0,1,0,0), ("Unless you hurry, you won't make it.",0,1,1,0),
 ("Is the report finished?",1,0,0,1), ("They built a new bridge.",0,0,0,0), ("The letters were not sent.",0,1,0,1),
 ("What was stolen?",1,0,0,1), ("We are happy.",0,0,0,0), ("Nobody came to the party.",0,1,0,0),
 # harder
 ("You are coming tonight?",1,0,0,0), ("I wonder if she knows.",0,0,0,0), ("The door was red.",0,0,0,0),
 ("He got fired yesterday.",0,0,0,1), ("The work was done, wasn't it?",1,1,0,1), ("She is interested in music.",0,0,0,0),
 ("The song was sung by a child.",0,0,0,1), ("Had I known, I would have left.",0,0,1,0), ("I can hardly hear you.",0,1,0,0),
 ("When he arrived, we ate.",0,0,0,0), ("The house is being painted.",0,0,0,1), ("Do it now.",0,0,0,0),
 ("The man who was arrested has fled.",0,0,0,1), ("There is a bed in the room.",0,0,0,0), ("Could this be explained?",1,0,0,1),
]
names = ["question", "negation", "conditional", "passive"]
ok = [0] * 4; full = 0
for t, *gold in TESTS:
    p = predict(t)
    for i in range(4): ok[i] += p[i] == gold[i]
    full += list(p) == gold
    if list(p) != gold:
        print("WRONG", t, "| wrong:", [names[i] for i in range(4) if p[i] != gold[i]])
print({n: f"{v}/{len(TESTS)}" for n, v in zip(names, ok)}, f"all-four-correct {full}/{len(TESTS)}")
print("first 15", sum(list(predict(t)) == g for t, *g in TESTS[:15]), "| harder 15", sum(list(predict(t)) == g for t, *g in TESTS[15:]))
print("units", net["n_units"], "proofs", proofs)

FRESH = [("I asked if he was home.",0,0,0,0), ("She was born in Hanoi.",0,0,0,1), ("He was arrested by the police.",0,0,0,1),
 ("We got robbed last night.",0,0,0,1), ("You like tea?",1,0,0,0), ("Tell me if you need help.",0,0,1,0),
 ("I am tired of waiting.",0,0,0,0), ("Without your help I would fail.",0,0,1,0), ("The road is closed.",0,0,0,1),
 ("Did you see him?",1,0,0,0), ("She rarely eats meat.",0,1,0,0), ("My keys were found.",0,0,0,1),
 ("I have finished my homework.",0,0,0,0), ("As long as you pay, you can stay.",0,0,1,0), ("The dog is very big.",0,0,0,0),
 ("This book was written in 1990.",0,0,0,1), ("They are married with two children.",0,0,0,0), ("Please sit down.",0,0,0,0),
 ("Isn't it cold?",1,1,0,0), ("The meeting has been cancelled.",0,0,0,1)]
for label, data in (("old30", TESTS), ("fresh20", FRESH)):
    err = flagged = caught = right = 0
    for t, *g in data:
        bad = list(predict(t)) != g; a = predict.amb
        err += bad; flagged += a; caught += bad and a; right += not bad
    n = len(data)
    print(f"{label}: tier1 {right}/{n} | flagged {flagged}/{n} | errors caught {caught}/{err} | best case with perfect tier2 {right+caught}/{n}")
print("units with flag", net["n_units"])
