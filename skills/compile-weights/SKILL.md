---
name: compile-weights
description: Build weights by a fixed LAW instead of random init + SGD, so the same spec always gives byte-identical weights. Two laws - rule-unit tables (exact on a finite spec) and algorithm compilation (weights encode the algorithm, generalizes). Use when the task has a known rule/algorithm, or when reproducibility and exactness matter more than learning from noisy data.
---

# Compile weights by law

Pick the strongest law the task allows:

**Law 1 - algorithm compilation (`weightsmith/laws.py`)** when you can state the algorithm.
1. Write the algorithm as: linear features of the input + threshold/gate units (tanh = +-1) + linear readout.
2. Put numeric meaning in an embedding channel (digit d -> value d) so sums are linear.
3. Gate each sub-circuit by sentence form (which position holds the delimiter) with a large negative bias (G >> S * max_value).
4. Readout: logit[d] = g_d - g_{d+1} gives exactly 2*[s==d]; add biases so inactive forms emit 0.
5. Verify EXHAUSTIVELY on the whole input domain, not a sample: `compile.min_margin` > 0.
Result on 1-digit addition: 24 hidden units, 100% on all pairs incl. unseen, zero data.

**Law 2 - rule-unit table (`weightsmith/compile.py`)** when you only have a finite spec (context -> token).
Each unit = "if ctx[pos_i]==c_i for i in mask then y"; masks minimised greedily; rules sorted canonically.
Exact on the spec (margin 2.0), does NOT generalize to unseen inputs (held-out 0.00), no smaller than SGD (157 vs 128 units). Raises on conflicting spec (free inputs are not a law: exclude them with `answer_only=True`).

Always:
- Determinism check: compile twice, compare `compile.weight_hash`.
- Keep spec/law, `S, G, C` constants and hash in the export metadata.
- Compiled weights are still plain tensors: `direct-weight-edit`, `eval-gate`, `export-weights` apply unchanged.

Limits (be honest): needs a known algorithm; real LLM knowledge (language, facts) has no closed-form law, so use `train-from-scratch` there and keep compiled circuits only for sub-skills with a precise rule. Compiling a hand-derived circuit is only as correct as the exhaustive check proves.

## Scaling rules (tested in `examples/scale_test.py`, `weightsmith/logic.py`)

1. **Minimise logic before mapping to weights.** Branching rules -> truth table -> `logic.qm_cover` (Quine-McCluskey) -> AND units + one OR unit. Rule `(A&B&~C)|(D&~E)|(A&E&F)` over 8 vars: 113 naive minterm units -> 4 units, exhaustive check 0 errors.
2. **Use depth for sequential logic.** Write the algorithm as a DAG of threshold gates `[sum w*in >= t]`; `logic.compile_circuit` levels it into layers and uses skip connections so outputs/shared signals cross layers. Ripple-carry adder, n=2..6 bits: 7, 11, 15, 19, 23 units (depth n+1), 0 errors on all 4^n inputs. Flattened 1-hidden-layer QM needed 14, 35, 80 units for n=2..4 and grows faster (n>=5 not measured: extrapolation).
3. **Skeleton compiled, soft part learned.** Freeze compiled layers as a feature extractor, train only a small head. Noisy task (4-bit a+b>=16, 10% label noise, 40 samples, 10 seeds): hybrid 0.960 mean (min 0.895) vs MLP from scratch 0.811 (min 0.688). Noise can still mislead the head, so gate it with `eval-gate` on clean probes.

Verification contract for any compiled net: exhaustive truth table where feasible (`logic.verify`), else prove the repeated gadget once and test the composition; always report the smallest |pre-activation| margin (>= S/2 means every gate decision is robust).

## IR workflow for LLM agents (`weightsmith/ir.py`, `examples/ir_demo.py`)

Do NOT hand-write gate graphs. Write this tiny program and let code do QM, gates, levelling, skip wiring:

```
input a 8
input b 8
s = ADD a b            # ripple-carry macro
g = GE s 200           # compare with constant
bit f = (a[0] & ~b[0]) | b[1]   # <=8 vars -> truth table -> Quine-McCluskey
output s g f
```
`P = parse(text); net = build(P); proofs = prove(P, net)`. Ship only if every proof is True.

`prove` (no 2^n enumeration): matrices decompile exactly to the gate graph; FA/HA gadgets exact (8/4 cases); each ADD instance is graph-identical to the verified gadget; ripple wiring (cin_i = cout_{i-1}, ports = declared operand bits); GE chain pattern; margin/fan-in scale. Then induction on bit position gives correctness for any n.
Not machine-checked (state them in the report): the induction algebra, the GE-chain induction, and the QM path of `bit` lines (check those exhaustively, they are <=8 vars).
Sabotage tests must FAIL the prover (wrong carry, wrong threshold, tampered matrix, consistent mis-wiring).
Cost: each layer reads all earlier signals (skip connections), so ADD units grow linearly (n=16: 111, 64: 447, 128: 895 with compare). The model is not a plain MLP; matrices are dense and still grow ~n^2 in size.
