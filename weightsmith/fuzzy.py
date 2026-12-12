"""Compile DATA into weights: sentiment from word counts (closed form, no SGD) and a fact table.
The tokenizer contract lives in the file metadata; both models can refuse to answer."""
import json, re
import numpy as np
from .export import save, load_with_meta

PATTERN = r"[a-z0-9]+|n't|'[a-z]+|[!?]"

def tokens(text, pattern=PATTERN):
    w = re.findall(pattern, text.lower())
    return set(w) | {a + " " + b for a, b in zip(w, w[1:])}

def compile_sentiment(data, out, alpha=1.0, min_df=1, tau=0.0):
    """data: [(text, 0|1)]. weight = log-count ratio (Naive Bayes); bias = log prior."""
    docs = [(tokens(t), y) for t, y in data]
    df = {}
    for d, _ in docs:
        for x in d: df[x] = df.get(x, 0) + 1
    vocab = sorted(x for x, n in df.items() if n >= min_df)
    ix = {x: i for i, x in enumerate(vocab)}
    c = np.full((2, len(vocab)), alpha)
    for d, y in docs:
        for x in d:
            if x in ix: c[y, ix[x]] += 1
    w = np.log(c[1] / c[1].sum()) - np.log(c[0] / c[0].sum())
    n1 = sum(y for _, y in docs)
    b = np.log(n1 / (len(docs) - n1))
    examples = [t for t, _ in data[:3]]
    save({"W": w[:, None], "b": np.array([b])}, out, {"format": "weightsmith-bow-v1", "pattern": PATTERN, "ngrams": "1,2 set",
         "vocab": json.dumps(vocab), "tau": tau, "test_vectors": json.dumps([[t, sorted(tokens(t))] for t in examples])})

class Sentiment:
    def __init__(self, path):
        t, m = load_with_meta(path)
        self.pattern, self.tau = m["pattern"], float(m["tau"])
        for text, want in json.loads(m["test_vectors"]):
            assert sorted(tokens(text, self.pattern)) == want, "tokenizer does not match the file's contract"
        self.ix = {x: i for i, x in enumerate(json.loads(m["vocab"]))}
        self.w, self.b = t["W"][:, 0], t["b"][0]

    def score(self, text):
        """(score, share of the input's words that are known)."""
        words = re.findall(self.pattern, text.lower())
        known = sum(w in self.ix for w in words) / max(len(words), 1)
        return self.b + sum(self.w[self.ix[x]] for x in tokens(text, self.pattern) if x in self.ix), known

    def __call__(self, text):
        s, known = self.score(text)
        if known < 0.5 or abs(s) < self.tau: return None   # refuse
        return int(s > 0)

def norm(s): return " ".join(re.findall(r"[^\W_]+", s.lower()))

def compile_facts(pairs, out):
    keys, vals = [norm(k) for k, _ in pairs], sorted({v for _, v in pairs})
    assert len(set(keys)) == len(keys), "duplicate keys"
    W = np.zeros((len(keys), len(vals)))
    for i, (_, v) in enumerate(pairs): W[i, vals.index(v)] = 1
    save({"W": W}, out, {"format": "weightsmith-facts-v1", "normalise": "lowercase, unicode word runs joined by space",
         "keys": json.dumps(keys), "values": json.dumps(vals)})

class Facts:
    def __init__(self, path):
        t, m = load_with_meta(path)
        self.W, self.vals = t["W"], json.loads(m["values"])
        self.ix = {k: i for i, k in enumerate(json.loads(m["keys"]))}

    def __call__(self, key):
        i = self.ix.get(norm(key))
        return None if i is None else self.vals[int(self.W[i].argmax())]
