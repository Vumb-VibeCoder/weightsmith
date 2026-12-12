---
name: direct-weight-edit
description: Change a model's weights directly (no gradient training) to fix a specific failure, via a closed-form rank-one edit. Use for targeted fixes on a trained model when full retraining is overkill.
---

# Direct weight edit (ROME-style)

For a failing input with hidden key `h` and wanted token `t`:

1. Compute logits at that input; `delta[t] = max_other + margin - logit[t]`, else 0.
2. Whiten the direction: `u = C^-1 h`, where `C` = covariance of hidden keys over known-good data (`edit.key_cov_inv`, ridge-regularized).
3. `W_out' = W_out + outer(u, delta) / (u . h)`. At that input the logits shift by exactly `delta`.

Why whiten: plain `u = h` also moves every input with a similar key (collateral damage). In the smoke test, un-whitened edits were rolled back 28/29 times; whitened edits kept 13/40 and lifted accuracy 0.85 -> 0.92.

API (`from weightsmith import edit`): `key_cov_inv(p, ctxs, ridge=1e-3)` (ctxs: int array N x 5), `rank_one_edit(p, ctx_ids, target, margin=1.0, C_inv=None)` -> new params dict (input not modified), `diff_stats(a, b)` -> {tensor: L2}.

Rules:
- Edit ONE tensor, ONE input at a time; keep the diff small (`edit.diff_stats`).
- Never ship an edit that has not passed `eval-gate`.
- Edits fix specific behaviours; they do not add broad new skill. For broad skill, go back to `train-from-scratch`.
