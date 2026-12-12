---
name: compile-fsm
description: Write exact weights for anything that is a finite-state machine over a symbol sequence (format validators, parity/divisibility, "no bb", keyword-state trackers). No training; exhaustively verified; refuses unknown symbols. Not for open-ended language.
---
NumPy only. Run from repo root.
1. Write a Python `step(state, symbol)->state` (hashable states), `accepting(state)->bool`, and the alphabet string/list. Example (binary divisible by 3): `step=lambda s,a:(s*2+int(a))%3`, start 0, accepting `s==0`.
2. `from weightsmith.fsm import explore, compile_dfa, Machine, verify`
   `d = explore(step, start, accepting, alphabet)` (BFS; raises if >256 reachable states) -> `compile_dfa(d, "m.safetensors")`.
3. `m = Machine("m.safetensors"); m("1001")` -> True/False, or None (refuse) if a symbol is outside the alphabet.
4. ALWAYS check: `verify(d, m, max_len)` (all strings up to max_len vs the DFA table) AND an independent reference you write yourself (not the step function). Report cases and mismatches.
Cost: S states x A symbols hidden units; weights are 0/1. Guarantees: the network equals the DFA you wrote; it does not check that the DFA is the rule you intended. If the rule needs counting without bound (balanced parentheses) it is NOT a finite-state machine: say so, or cap the depth.
Example: `python examples/fsm_demo.py`.
