---
name: self-improve-loop
description: Run a gated loop where an agent diagnoses a model's failures, proposes weight edits, tests them, and keeps only those that help. Use to improve a trained model on its own failures without gradient training.
---

# Self-improve loop

`weightsmith.loop.improve(params, probes, max_rounds=200, margin=1.0, max_regress=0.0, log=True, task=add_task)` -> `(params, n_kept, n_rolled_back)`.
`probes` is a list of tuples passed to `task` (see `train-from-scratch`); setup is the same (`set_vocab`, numpy, PYTHONPATH). Use training probes only and score held-out separately with `accuracy`.

1. Find failing probes (teacher-forced first wrong step).
2. For each: propose a whitened rank-one edit (`direct-weight-edit`).
3. Gate it (`eval-gate`): fixed AND general accuracy not lower -> KEEP, else ROLLBACK.
4. Repeat until no failures or no accepted edit in a full round.

Agent responsibilities (Claude, Gemini, any LLM with a shell):
- Run the loop; read the KEEP/ROLLBACK log; don't just report the final number.
- Escalate to `train-from-scratch` / more training when edits mostly roll back (the model lacks the capability; editing patches, it doesn't teach).
- Disclose: probes used, how many edits kept vs rolled back, held-out result.

Limits (measured, not assumed): on the 100-pair addition toy, edits patched individual errors (0.52 -> 0.76, 0.85 -> 0.92) but cannot replace training. The edited probes are the evaluation probes, so the gain is partly memorization: always add held-out probes before claiming real improvement.

Safety: only operate on weights you own, in a sandbox, with the original kept for rollback.
