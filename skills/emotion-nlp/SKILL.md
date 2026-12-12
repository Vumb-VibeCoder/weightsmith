---
name: emotion-nlp
description: Build a small, deterministic, bilingual (Vietnamese + English) 6-class emotion/sentiment model (`joy, sadness, anger, fear, surprise, neutral`) using a frozen Compositional Scope Backbone + scope-gated learned word/char n-grams + optional LLM-teacher KL distillation + calibrated refusal gate in ONE `.safetensors` file.
---
NumPy only. Run from repo root. Code: `weightsmith/emotion.py`; full ablation benchmark: `python3 examples/emotion_benchmark.py`.

## Why this replaces `weightsmith.fuzzy` for emotion / Vietnamese text
Benchmarks show `weightsmith/fuzzy.py` (ASCII regex + BoW Naive Bayes) fails severely on real emotional text:
- ASCII regex `[a-z0-9]+` destroys Vietnamese diacritics (`"buồn"` -> `"bu","n"`), drops emojis, and breaks multi-word compounds.
- Bag-of-words cannot solve negation (`0/12`), double negation/litotes (`4/10`), or `"X nhưng Y"` vs `"Y nhưng X"` contrast reversals (`10/16`).
- Pure learned n-grams (`use_comp=False`) still score only `1/12` on negation and `8/16` (50% = coin flip) on contrast minimal pairs under small data (`N=154`).

## Architecture (discovered via iterative ablation)
1. **Diacritic-Aware Bilingual Tokenizer (`tokenize_text`, `_merge_phrases`)**:
   - Detects Vietnamese diacritics; uses exact accented Vietnamese lexicon FIRST so tonal minimal pairs never collide (`"hoảng"` fear != `"hoang sơ"` wild, `"sợ"` != `"sơ"`, `"tồi"` != `"tôi"`, `"đừng"` != `"dùng"`).
   - Protects Vietnamese compound nouns (`"không khí"`, `"không gian"`, `"hàng không"`) from falsely triggering `"không"` negation.
   - Falls back cleanly to accent-folded + chat slang (`ko/k/hk -> khong`, `dc/đc -> duoc`, `vl -> cuc_ky`, `bt -> binh_thuong`) + emoji & punctuation cues (`?!`, `!`, CAPS).
2. **Frozen Compositional Scope Backbone (`compositional_scope_encode`, `M_AFF`, `M_NEG`)**:
   - 8 internal channels: 6 core emotions + `neg_eval` (`tệ/dở/xấu/bad/terrible`) + `un_pos` (`unhappy/unsatisfied`).
   - Exact 8x6 matrices `M_AFF` and `M_NEG`: negating `joy` (`"không vui"`) -> `sadness`; negating `anger`/`fear`/`sadness` (`"đừng sợ"`, `"không giận"`) -> `neutral`; negating `neg_eval` (`"không hề tệ"`, `"not bad"`) or `un_pos` (`"not unhappy"`) -> **`joy` (litotes / double negation)**.
   - Exact negation parity automaton (flips per negator up to clause/punctuation boundary; trailing `"chút nào"` / `"not at all"` reinforces without double-flipping).
   - Clause-contrast & concessive attention weighting: post-`"nhưng"/"tuy nhiên"/"but"/"however"` = `2.4x`, pre-contrast / concessive `"mặc dù"/"although"` = `0.20x`.
   - Intensifiers/diminishers + sarcasm surface-vs-event detector.
3. **Scope-Gated Learned Residual (`EmotionNet`)**:
   - `logits = gamma_rule * emo_comp + g * (W_word/sqrt(|W|) + 0.5 * W_char/sqrt(|C|)) + b`
   - Word/bigram features are normalized **separately** from char 3-4 grams so 100+ char n-grams never drown out learned domain phrases (`"pin trâu"`, `"mượt mà"`, `"giật lag"`, `"thermal throttling"`).
   - **Scope Gating**: when active structural operators (negation / contrast / sarcasm) fire, `g = struct_gate (0.15)` prevents bag-of-words n-grams from overriding exact linguistic scope; on open/domain text, `g = 1.0`.
   - Supports **LLM-teacher soft-label KL distillation** (`teacher_probs`, `alpha_kd=0.5`). Zero random seed sensitivity (`W_lex=0, b=0` init -> 100% MD5 byte-reproducible).
4. **Margin-Maximizing Selective Refusal Gate (`calibrate_refusal`)**:
   - Tuned strictly on DEV (never on test): selects the highest confidence margin `tau` keeping `>= min_coverage` and `>= target_acc`, plus `min_known_ratio` OOD guard.
   - Automatically refuses gibberish OOD AND zero-keyword implicit pragmatic sentences (`None`), enabling a clean **Small-Model -> Large-LLM Cascade**!

## API
```python
from weightsmith.emotion import EmotionNet, EMOTIONS, EMO2ID
net = EmotionNet.train(train_data, teacher_probs=soft_probs, alpha_kd=0.5, steps=240)
net.calibrate_refusal(dev_data, target_acc=0.98, min_coverage=0.95, min_known=0.25)
net.save("emotion.safetensors")
loaded = EmotionNet.load("emotion.safetensors")
res = loaded.predict_one("Phim quay đẹp nhưng cốt truyện quá chán", allow_refuse=True)
```

## Measured Benchmark (`python3 examples/emotion_benchmark.py`)
Train=154, Dev=30, Held-out Test=72 (disjoint VI+EN), Hard Diagnostics=74 + 6 OOD:
| Model | Held-out Test | Macro-F1 | Hard Diag (74) | Neg | DNeg | Contrast | VI Slang | Sarcasm | Emoji | Domain Slang | OOD Refuse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `1. ASCII-BoW-NB (fuzzy)` | 66.7% | 0.665 | 31/74 (41.9%) | 0/12 | 4/10 | 10/16 | 7/12 | 3/8 | 1/10 | 6/6 | 0/6 |
| `2. Unicode N-gram Only` | 79.2% | 0.791 | 33/74 (44.6%) | 1/12 | 3/10 | 8/16 | 10/12 | 3/8 | 2/10 | 6/6 | 0/6 |
| `3. Scope Rules Only` | 100.0% | 1.000 | 69/74 (93.2%) | 12/12 | 10/10 | 16/16 | 12/12 | 8/8 | 10/10 | 1/6 | 6/6 |
| `4. EmotionNet v2 Hybrid` | 98.6% | 0.986 | 73/74 (98.6%) | 12/12 | 10/10 | 16/16 | 12/12 | 8/8 | 10/10 | 5/6 | 6/6 |
| `5. EmotionNet v2 + KD` | **100.0%** | **1.000** | **73/74 (98.6%)** | **12/12** | **10/10** | **16/16** | **12/12** | **8/8** | **10/10** | **5/6** | **6/6** |

- **Selective Refusal (`tau=0.620`)**: **100.00% selective accuracy** on Held-out Test (`77.8%` coverage), **6/6 OOD refused**, and **10/10 zero-keyword implicit pragmatic sentences refused** (0 hallucinations!).
- **Runtime**: single `.safetensors` = **250 KB**, **MD5 byte-identical**, **2,241 texts/s** (`446 us/text` CPU-only).

## Honest Limits (ALWAYS state in reports)
- **Zero-keyword implicit / world-knowledge pragmatics** (e.g., *"My phone rang at 3 AM from the emergency room"*, *"Anh ta gõ bàn rầm rầm rồi đứng phắt dậy bỏ về"*): forced accuracy is **1/10 (10%)** because a 250 KB model has no world knowledge. With selective refusal enabled, **10/10 are refused (`None`)** so a production system can escalate only those ambiguous cases to a large LLM.
- **No model can achieve 100% forced accuracy on arbitrary open-world sarcasm or unspoken subtext without world knowledge**; use selective refusal + LLM cascade for 100% safety.
