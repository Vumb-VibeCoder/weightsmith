"""python examples/fuzzy_demo.py DATA_DIR  (SST2 {train,dev,test}.tsv as sst_*.tsv, countries.json)"""
import json, sys, time, hashlib
import numpy as np
sys.path.insert(0, ".")
from weightsmith.fuzzy import *
d = sys.argv[1]
read = lambda s: [(l.rsplit("\t", 1)[0], int(l.rsplit("\t", 1)[1])) for l in open(f"{d}/sst_{s}.tsv", encoding="utf8") if l.strip()]
tr, dev, te = read("train"), read("dev"), read("test")
out = f"{d}/sent.safetensors"
acc = lambda m, data: np.mean([int(m.score(t)[0] > 0) == y for t, y in data])
best = None
for alpha in (0.3, 1.0, 3.0):
    for mdf in (1, 2):
        compile_sentiment(tr, out, alpha, mdf); a = acc(Sentiment(out), dev)
        if best is None or a > best[0]: best = (a, alpha, mdf)
compile_sentiment(tr, out, best[1], best[2]); m = Sentiment(out)
s = np.array([m.score(t)[0] for t, _ in dev]); y = np.array([y for _, y in dev])
tau = next((t for t in np.arange(0, 20, .25) if ((s > 0) == y)[np.abs(s) >= t].mean() >= .9), 20.0)
t0 = time.time(); compile_sentiment(tr, out, best[1], best[2], tau); dt = time.time() - t0
h = hashlib.sha256(open(out, "rb").read()).hexdigest()
compile_sentiment(tr, out, best[1], best[2], tau)
m = Sentiment(out)
ans = [(m(t), y) for t, y in te]; done = [(p, y) for p, y in ans if p is not None]
print(f"train {len(tr)} dev {len(dev)} test {len(te)} | alpha {best[1]} min_df {best[2]} tau {tau} | compile {dt:.1f}s | same bytes {h == hashlib.sha256(open(out,'rb').read()).hexdigest()}")
print(f"test accuracy forced {acc(m, te):.3f} | with refusal: answers {len(done)/len(te):.3f}, accuracy {np.mean([p == y for p, y in done]):.3f}")
mine = ["I love this movie", "This was a complete waste of time", "not bad at all", "I expected to hate it but I loved every minute",
        "oh great, another two hours I will never get back", "phim này hay quá", "the food was delicious", "asdf qwer zxcv"]
for t in mine: print(f"  {t!r} -> {m(t)}")

C = json.load(open(f"{d}/countries.json", encoding="utf8"))
pairs = [(c["name"]["common"], c["capital"][0]) for c in C if c.get("capital") and c["capital"][0]]
compile_facts(pairs, f"{d}/facts.safetensors"); f = Facts(f"{d}/facts.safetensors")
print(f"facts {len(pairs)} recall {np.mean([f(k) == v for k, v in pairs]):.3f}")
for q in ["Vietnam", "japan", "Viet Nam", "Nhật Bản", "What is the capital of France?", "Atlantis"]: print(f"  {q!r} -> {f(q)}")
