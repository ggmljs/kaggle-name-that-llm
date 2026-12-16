# Kaggle: Name That LLM — Leaderboard Push

Solution codebase for the [Name That LLM](https://www.kaggle.com/competitions/name-that-llm) Kaggle Code Competition (18 frontier LLMs, metric: **Balanced Accuracy**, submission: `submission.parquet`).

## Validation Strategy
- **5-fold GroupKFold** grouped strictly by `prompt_id` (150 prompts, 2,699 rows) to prevent prompt leakage since hidden test prompts are unseen.
- **Skewed Hidden-Test Stress Test**: 30-trial simulation with random 30%–100% per-class retention to verify post-processing under uneven test class frequencies.

## Experiment Log (5-Fold GroupKFold OOF)

| Exp | Model / Change | Raw OOF BalAcc | OOF LogLoss | Unsupervised Hungarian BalAcc | Skewed-Test Sim BalAcc |
|---|---|---:|---:|---:|---:|
| v1 | Multi-granularity TF-IDF (char 2-5 + cased/lower word) + LogisticRegression | 0.32967 | 2.16229 | 0.43045 (+0.10078) | 0.37949 (+0.05244, 100% win) |
| v2a | + 150+ Stylometric & Cluster-Relative Features | 0.41596 | 1.70453 | 0.49157 (+0.07561) | 0.45377 (+0.03724, 100% win) |
| v2b | + **Cluster-Centered TF-IDF** (in-cluster topic removal) | 0.44337 | 1.70028 | 0.49749 (+0.05412) | 0.47213 (+0.02916, 100% win) |
| v3 | CatBoost (Stylometric + Cluster-Relative + Centered SVD) | 0.41264 | 1.60516 | 0.45974 (+0.04710) | — |
| v3-ens | Nested-CV Log-Prob Ensemble (Centered TF-IDF + CatBoost + LGB + TF-IDF) | 0.45892 | 1.48112 | 0.52974 (+0.07082) | 0.48677 (+0.02925, 100% win) |
| v4 | **Qwen2.5-1.5B Perplexity + Cluster-Centered Hidden States** (single model!) | 0.47641 | 1.55733 | 0.53753 (+0.06112) | 0.50296 (+0.02946, 100% win) |
| v6 | Forensic Stylometry (Function-Word + Punctuation Skeleton LR) | 0.38930 | 1.74623 | 0.43119 (+0.04189) | — |
| v4-ens | Nested-CV Ensemble (Qwen2.5-1.5B + Centered TF-IDF + CatBoost + Forensic + TF-IDF) | 0.52638 | 1.27193 | 0.63198 (+0.10560) | 0.57661 (+0.05383, 100% win) |
| v7 | **Joint Residual MLP (Qwen2.5-1.5B + Stylo + ClRel, single model!)** | 0.53421 | 1.31852 | 0.62273 (+0.08852) | 0.57306 (+0.04109, 100% win) |
| **v7-ens** | **Nested-CV Ensemble (v7 Joint MLP/LR/Cat + Qwen2.5 + CatBoost + Forensic + TF-IDF)** | **0.54269** | **1.23397** | **0.64754** (+0.10485) | **0.58982** (+0.05095, 100% win) |

## Key Discoveries
1. **Single-paragraph passages**: All 2,699 passages are 1 paragraph (36–274 words, 230–1,900 chars) — zero truncation for 512-token transformers.
2. **Typographic fingerprints**: Exact Unicode punctuation (`“”‘’` vs `"'`, `—` vs ` — `, `;`, `:`) strongly separates model families (e.g., Claude & GLM use 0.00 curly quotes; Gemini uses ~0.00 em-dashes; only `claude-opus-5` and `claude-opus-4-6` heavily use spaced ` — `).
3. **Unsupervised Prompt-Cluster Recovery + Hungarian Assignment**: TF-IDF cosine + average-linkage clustering recovers `prompt_id` with **ARI = 0.9878, NMI = 0.9966** without labels; applying Linear Sum Assignment within each recovered cluster boosts Balanced Accuracy by **+0.10078** on full rounds and **+0.05244** (100% win rate) on skewed partial rounds.
