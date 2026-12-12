---
name: hybrid-cues
description: Build a detector for language cues (question, negation, conditional, passive...) by comparing compiled rules, a small trained head, and both on labelled data. Use when the task is language, where exact rules are only approximate.
---
1. Get labelled data you did not write (here: UD English EWT, CC BY-SA 4.0). Keep train/dev/test separate.
2. Compile the rules (`examples/english_demo.py`), train a small head with and without rule outputs as features.
3. Pick the winner PER LABEL on dev. Never pick on test.
4. Run test once and report per-label F1, not only accuracy (positives are rare).
5. A compiled proof shows the net equals the rule, never that the rule is right about language.

Run: `python examples/hybrid_ud.py DATA_DIR dev` then `... test`.
