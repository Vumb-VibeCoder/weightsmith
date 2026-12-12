---
name: train-from-scratch
description: Create a new model's weights from random init for a new task the user defines (define task -> tokens -> data -> init -> train -> measure). Use when no suitable pretrained model exists or the user wants weights built from zero.
---

# Train from scratch

Setup: `pip install numpy`, `PYTHONPATH=<repo root>`. Exact rule (arithmetic, comparisons)? Use `skills/weightsmith` (compile) instead.

API (context is fixed at K=5 characters):
```python
from weightsmith.model import set_vocab, init_params, generate
from weightsmith.train import train, accuracy
task = lambda a, b: (f"{a}-{b}=", str(a - b))        # probe tuple -> (prompt, answer)
set_vocab("0123456789-=")                             # before training
pairs = [(a, b) for a in range(10) for b in range(a + 1)]
p = train(train_pairs, steps=1500, lr=3e-3, seed=0, task=task, d=8, h=128)
accuracy(p, held_out_pairs, task)
```
`export.save` does not store the vocabulary: pass it as metadata (`meta={"vocab": ...}`) and call `set_vocab` after loading.
If train accuracy is 100% and held-out is near 0%, the model memorised: report it; more steps or edits will not fix it.

1. **Pin the task as a checkable function**: input string -> expected output string. If you cannot write the checker, stop and ask the user. No checker = no way to know the weights are good.
2. **Tokenize**: smallest vocabulary that covers the task (char-level first). Define `enc/dec`.
3. **Data**: generate it programmatically (`weightsmith/train.py:make_data`). Split train / held-out. State which probes are held out; memorization is not generalization.
4. **Init**: `weightsmith.model.init_params(d, h, seed)`. Scale ~1/sqrt(fan_in). Fix the seed.
5. **Train**: Adam via `weightsmith.train.train`. Log loss AND task accuracy every N steps; loss alone lies.
6. **Report honestly**: train accuracy, held-out accuracy, steps, seed. Never report only the better of the two.

Scaling up: same recipe with PyTorch (`nn.Module`, AdamW, bf16) when the model or data outgrows NumPy. Keep the task checker unchanged so results stay comparable.

Pitfalls: all-pad contexts make the first token unpredictable (exclude from loss); too-small hidden size caps accuracy; don't tune on the held-out set.
