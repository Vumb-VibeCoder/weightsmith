---
name: compile-from-data
description: Turn labelled text (sentiment/category) or a key-value fact table into a standalone .safetensors model with its tokenizer contract inside and the ability to refuse. Use when there is no exact rule but there is data.
---
Needs NumPy. Import: `from weightsmith.fuzzy import compile_sentiment, Sentiment, compile_facts, Facts`.
- `pairs` is a list of `(key, value)` string tuples; keys must stay unique after normalisation (lowercase, runs of letters/digits joined by one space; Vietnamese accents are kept, punctuation dropped). Query by calling the object: `Facts(out)("key")` -> value or None.
- `data` is a list of `(text, 0 or 1)`; `Sentiment(out)("text")` -> 0, 1 or None.
- Text labels: `weightsmith.fuzzy.compile_sentiment(data, out, alpha, min_df, tau)`; load with `Sentiment(out)`. Weights are Naive Bayes log-count ratios (statistics, not understanding). Binary labels only.
- Facts: `compile_facts(pairs, out)` / `Facts(out)`. Exact key lookup after normalisation; unknown key -> None. No paraphrase, no inference.
- Choose alpha, min_df, tau on dev only; report test accuracy both forced and with refusal, plus coverage.
- Demo: `python examples/fuzzy_demo.py DATA_DIR`. Data is not bundled; check each source's licence.
