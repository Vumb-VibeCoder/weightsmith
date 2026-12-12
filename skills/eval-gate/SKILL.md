---
name: eval-gate
description: Accept or roll back any weight change (training run, edit, merge) by comparing before/after on target and general probes. Use before keeping or exporting any modified weights.
---

# Eval gate

Every weight change must pass `weightsmith.gate.gate(eval_fn, before, after, max_regress)`.
`eval_fn(params)` must return a dict `{"target": float, "general": float}`; `gate` returns `(accepted: bool, report: dict)`.

- **target** must improve (the thing you meant to fix).
- **general** must not drop by more than `max_regress` (default 0).
- Keep the original weights until the gate says yes; rollback = discard `after`.

Rules for a trustworthy gate:
1. Probes the editor never saw, or at least probes disjoint from the one being fixed. Otherwise the model grades itself on the answer key.
2. A fixed probe set; do not change it mid-run to make a result pass.
3. Log every decision (kept/rolled back, before/after numbers). A rejected edit is information, not failure.
4. If general accuracy is saturated (1.00), the gate cannot detect subtle damage. Add harder probes first.
