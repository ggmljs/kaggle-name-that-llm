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
| v7-ens | Nested-CV Ensemble (v7 Joint MLP/LR/Cat + Qwen2.5 + CatBoost + Forensic + TF-IDF) | 0.54269 | 1.23397 | 0.64754 (+0.10485) | 0.58982 (+0.05095, 100% win) |
| v8a | **SuperGatedMLP (4-modal Linear+Cosine head, 5-seed, single model!)** | 0.55494 | 1.24096 | 0.63903 (+0.08409) | 0.59384 (+0.03846, 100% win) |
| v8b | **DirectClusterSetNet (End-to-End Cross-Passage Set-Transformer)** | 0.53751 | 1.28048 | 0.62089 (+0.08338) | 0.56871 (+0.03311, 100% win) |
| v8-ens | Full 5-Family Nested-CV Ensemble + Hybrid Clustering (ARI=0.9906) + Hungarian | 0.55752 | 1.17342 | 0.65311 (Public LB: 0.392 — test cluster shift!) | 0.59993 |
| **v11** | **100% Cluster-Free `Qwen2.5-3B` Multi-Layer LoRA + TF-IDF/Forensic** | **0.45563** | **1.51921** | **Public LB: 0.430 (+0.038, CV==LB!)** | — |
| v12 | 100% Cluster-Free 4-LLM × 6 Early/Mid Depths + PPL + GPU CatBoost + SuperGatedMLP | 0.45192 | 1.50057 | — (29 min on T4!) | — |
| **v13** | **100% Cluster-Free 5-LLM (incl. `Qwen2.5-7B`) + Tuned `Qwen2.5-3B` LoRA Super-Ensemble** | **0.47117** | **1.45100** | **Public LB: 0.451 (+0.021, +0.059 vs v8!)** | — |
| **v14 v2** | **100% Cluster-Free Dual Prompt-Framed Last-Token LoRA (`SmolLM2-1.7B-Inst` 0.4008 + `Qwen2.5-3B-Inst`)** | **0.47452** | **1.43793** | **Public LB: 0.466 (+0.015, +0.074 vs v8!)** | — |
| v15 (ready) | 100% Cluster-Free 14-Model Grand Super-Ensemble (5-LLM Multi-Layer + `SmolLM2` Prompt-LoRA + `Qwen2.5-3B` Base-LoRA + SuperGatedMLP + GPU CatBoost + Forensic/TF-IDF) | ~0.49–0.51 est. | — | Ready to push on weekly GPU quota reset | — |

## Offline Kaggle Submission
Run `src/kaggle_submission.py` in a Kaggle GPU Notebook (Internet OFF) with `name-that-llm` data and `Qwen2.5-1.5B` attached:
```bash
python src/kaggle_submission.py \
  --data_dir /kaggle/input/name-that-llm \
  --qwen_path /kaggle/input/qwen2.5/transformers/1.5b/1 \
  --output /kaggle/working/submission.parquet
```

## Key Discoveries
1. **Single-paragraph passages**: All 2,699 passages are 1 paragraph (36–274 words, 230–1,900 chars) — zero truncation for 512-token transformers.
2. **Typographic fingerprints**: Exact Unicode punctuation (`“”‘’` vs `"'`, `—` vs ` — `, `;`, `:`) strongly separates model families (e.g., Claude & GLM use 0.00 curly quotes; Gemini uses ~0.00 em-dashes; only `claude-opus-5` and `claude-opus-4-6` heavily use spaced ` — `).
3. **Unsupervised Prompt-Cluster Recovery + Hungarian Assignment**: TF-IDF cosine + average-linkage clustering recovers `prompt_id` with **ARI = 0.9878, NMI = 0.9966** without labels; applying Linear Sum Assignment within each recovered cluster boosts Balanced Accuracy by **+0.10078** on full rounds and **+0.05244** (100% win rate) on skewed partial rounds.
