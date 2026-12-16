# Kaggle: Name That LLM — Leaderboard Push

Solution codebase for the [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) Kaggle Code Competition (18 frontier LLMs, metric: **Balanced Accuracy**, submission: `submission.parquet`).

## Validation Strategy
- **5-fold GroupKFold** grouped strictly by `prompt_id` (150 prompts, 2,699 rows) to prevent prompt leakage since hidden test prompts are unseen.
- **Skewed Hidden-Test Stress Test**: 30-trial simulation with random 30%–100% per-class retention to verify post-processing under uneven test class frequencies.

## Experiment Log (5-Fold GroupKFold OOF)

| Exp | Model / Change | Raw OOF BalAcc | OOF LogLoss | Unsupervised Hungarian BalAcc | Skewed-Test Sim BalAcc |
|---|---|---:|---:|---:|---:|
| v1 | Multi-granularity TF-IDF (char 2-5 + cased/lower word) + LogisticRegression | 0.32967 | 2.16229 | **0.43045** (+0.10078) | **0.37949** (+0.05244, 100% win) |

## Key Discoveries
1. **Single-paragraph passages**: All 2,699 passages are 1 paragraph (36–274 words, 230–1,900 chars) — zero truncation for 512-token transformers.
2. **Typographic fingerprints**: Exact Unicode punctuation (`“”‘’` vs `"'`, `—` vs ` — `, `;`, `:`) strongly separates model families (e.g., Claude & GLM use 0.00 curly quotes; Gemini uses ~0.00 em-dashes; only `claude-opus-5` and `claude-opus-4-6` heavily use spaced ` — `).
3. **Unsupervised Prompt-Cluster Recovery + Hungarian Assignment**: TF-IDF cosine + average-linkage clustering recovers `prompt_id` with **ARI = 0.9878, NMI = 0.9966** without labels; applying Linear Sum Assignment within each recovered cluster boosts Balanced Accuracy by **+0.10078** on full rounds and **+0.05244** (100% win rate) on skewed partial rounds.
