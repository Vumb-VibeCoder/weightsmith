"""python examples/chat_test.py DATA_DIR model.safetensors ["extra question" ...]
Checks 200 questions (fixed seed 1, sampled from the unique training questions): pass = reply equals one stored answer exactly (after lowercasing/tokenising).
Also prints fixed new questions plus any you pass as extra arguments."""
import sys, numpy as np
sys.path.insert(0, ".")
from weightsmith.tinychat import Chat, read_pairs, tok
c = Chat(sys.argv[2]); pairs = read_pairs(sys.argv[1]); ans = {}
for q, a in pairs: ans.setdefault(" ".join(tok(q)), set()).add(" ".join(tok(a)))
keys = list(ans); ix = np.random.default_rng(1).choice(len(keys), 200, replace=False)
print("trained questions, reply is one of the stored ones:", sum(c(keys[i]) in ans[keys[i]] for i in ix), "/ 200")
for q in ["hello", "how are you?", "what is your name?", "are you a robot?",
          "hey, how are you doing today?", "tell me what you are called", "what is 2 plus 3?", "do you like pizza?", "why is the sky blue?", "bạn khỏe không"] + sys.argv[3:]:
    print(f"{q!r} [{'in data' if ' '.join(tok(q)) in ans else 'NEW'}] -> {c(q) if c(q) is not None else '(declined)'}")
