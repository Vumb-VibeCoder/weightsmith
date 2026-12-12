---
name: build-tiny-llm
description: Build a very small chat language model from scratch (compiled PPMI-SVD embeddings + trained NumPy transformer) into one .safetensors file with its tokenizer. Use for demos and learning, not for a useful assistant.
---
Needs Python 3 + NumPy only (`pip install numpy`; no PyYAML, no GPU). Run from the repo root.
1. Put dialogue pairs as chatterbot-style .yml files in ONE folder (non-recursive; lines `- - question` then `  - answer`; pairs with more than 32 tokens are dropped). Check the data licence.
2. Train: `python -m weightsmith.tinychat train DIR m.safetensors 240`. The last number is SECONDS of wall-clock training (260 s ~ 4 min). For a reproducible file use `steps=3000` instead of seconds: same data + seed + environment gives a byte-identical file (checked: two 150-step runs, same md5). Time-based training is NOT reproducible. Progress prints to stderr every 200 steps. Re-running continues training (optimiser state restarts). Results depend on CPU speed (fewer steps on a slow CPU).
3. Evaluate: `python examples/chat_test.py DIR m.safetensors "your question" "another"`. Recall = 200 fixed-seed training questions whose reply exactly equals a stored answer. Report recall AND replies to new questions.
4. Ask one question: `python -m weightsmith.tinychat chat m.safetensors "hello"`, or in Python `Chat(path)(text)`.
Behaviour: input with <60% known words (e.g. Vietnamese) is declined (CLI prints "(declined...)", Python returns None). Generation stops on a repeated 3-gram. Check the saved file with `python -m weightsmith info m.safetensors` (see export-weights).
It memorises its data. New questions usually get off-topic replies. Do not present it as understanding language.
