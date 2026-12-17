"""Build v9 Kaggle GPU Notebook: 4-LLM Orthogonal Fingerprint Engine + Multi-Family Ensemble.

Mounts 4 diverse, ungated Causal LLMs directly on Kaggle GPU (Internet OFF):
  1. qwen-lm/qwen2.5/transformers/3b/1                       (Alibaba Qwen2.5-3B Base, 152K BPE)
  2. qwen-lm/qwen2.5/transformers/1.5b-instruct/1            (Alibaba Qwen2.5-1.5B Instruct, Base-vs-Instruct delta!)
  3. manojkumarcs28/smollm2-1-7b-instruct/pyTorch/default/1  (HuggingFace SmolLM2-1.7B, Llama arch, 49K BPE)
  4. Microsoft/phi-3/pyTorch/phi-3.5-mini-instruct/2         (Microsoft Phi-3.5-mini 3.8B, 32K SentencePiece)

Auto-discovers every mounted HuggingFace model directory under /kaggle/input/ so it works
seamlessly regardless of mount layout or if any model is added/removed.
"""
import json
from pathlib import Path
import nbformat as nbf

OUT_DIR = Path("kaggle_notebook_v9")
OUT_DIR.mkdir(exist_ok=True)

CELL_1_MD = """# Name That LLM — v9: 4-LLM Orthogonal Fingerprint Engine + Multi-Family Ensemble

**Upgrades over v8 (0.6531 OOF Hungarian):**
1. **4 Orthogonal Causal LLMs** (3 distinct labs/corpora/tokenizers + Base-vs-Instruct contrast):
   - `Qwen2.5-3B` (Base, 152K BPE)
   - `Qwen2.5-1.5B-Instruct` (Instruct, captures RLHF alignment delta vs Base)
   - `SmolLM2-1.7B-Instruct` (Llama arch, 49K BPE)
   - `Phi-3.5-mini-instruct` (3.8B, 32K SentencePiece)
2. **Cross-LLM Perplexity Ratios & Deltas**: pairwise NLL diffs/ratios across tokenizers & base-vs-instruct.
3. **4-LLM Hybrid Prompt Clustering**: fuses TF-IDF cosine + multi-LLM semantic cosine.
4. **Expanded 11-Model Diverse Level-1 Pool**: per-LLM linear heads + fused LR + 5-seed `SuperGatedMLP` + 3-seed `DirectClusterSetNet` + CatBoost + LightGBM + Multi-granularity TF-IDF (LR & Calibrated SVC) + Cluster-Centered Stylo LR.
5. **Nested-CV Log-Prob Ensemble + Hungarian Linear Sum Assignment** -> `/kaggle/working/submission.parquet`.
"""

CELL_2_IMPORTS = """import gc
import inspect
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment, minimize
from scipy.sparse import hstack, csr_matrix
from scipy.spatial.distance import squareform
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC
from catboost import CatBoostClassifier
import lightgbm as lgb
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

T0 = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch: {torch.__version__} | Device: {DEVICE}", flush=True)
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
"""

CELL_3_PATHS = """# Auto-discover competition data and ALL mounted Causal LLM directories under /kaggle/input
DATA_DIR = Path("/kaggle/input/name-that-llm")
if not DATA_DIR.exists():
    for cand in [Path("/kaggle/input/competitions/name-that-llm"), Path("data")]:
        if cand.exists():
            DATA_DIR = cand
            break

MODEL_DIRS = []
seen = set()
for cfg in sorted(Path("/kaggle/input").rglob("config.json")):
    parent = cfg.parent
    # Verify weights exist in the same directory
    has_weights = any(parent.glob("*.safetensors")) or any(parent.glob("*.bin"))
    if has_weights and str(parent) not in seen:
        seen.add(str(parent))
        MODEL_DIRS.append(parent)

assert len(MODEL_DIRS) > 0, f"No mounted LLM weights found under /kaggle/input! Contents: {list(Path('/kaggle/input').glob('*'))}"

OUTPUT_PATH = Path("/kaggle/working/submission.parquet")
print(f"DATA_DIR : {DATA_DIR}")
print(f"Found {len(MODEL_DIRS)} mounted LLM(s):")
for i, md in enumerate(MODEL_DIRS):
    print(f"  [{i}] {md}")

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")
classes = sorted(train_df["model"].unique().tolist())
label2id = {m: i for i, m in enumerate(classes)}
N_CLASSES = len(classes)
y = train_df["model"].map(label2id).values.astype(int)

rng = np.random.default_rng(42)
unique_prompts = np.array(sorted(train_df["prompt_id"].unique()))
perm = rng.permutation(len(unique_prompts))
prompt_to_fold = {unique_prompts[idx]: int(i % 5) for i, idx in enumerate(perm)}
folds = train_df["prompt_id"].map(prompt_to_fold).values.astype(int)

tr_texts = train_df["text"].values
te_texts = test_df["text"].values
print(f"Train: {train_df.shape} | Test: {test_df.shape} | Classes: {N_CLASSES}", flush=True)
"""

# Reuse Cell 4 (stylometric + forensic + cluster utils) with multi-LLM hybrid clustering upgrade!
from build_notebook_shared import CELL_4_FEATURES_V9, CELL_6_MODELS

CELL_5_MULTI_LLM = """# Extract Perplexity/Entropy/Rank Fingerprints + Multi-Layer Hidden States for ALL mounted LLMs
@torch.no_grad()
def extract_causal_llm_features(model_dir: Path, texts: np.ndarray, batch_size: int = 8, max_len: int = 384):
    dtype = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"\\n[LLM] Loading {model_dir.name} ({model_dir}) in {dtype}...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs = {"local_files_only": True, "trust_remote_code": True}
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in sig:
        load_kwargs["dtype"] = dtype
    else:
        load_kwargs["torch_dtype"] = dtype
    if "use_kernels" in sig:
        load_kwargs["use_kernels"] = False
    if DEVICE.type == "cuda":
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)
    if DEVICE.type != "cuda":
        model = model.to(DEVICE)
    model.eval()

    n = len(texts)
    H = model.config.hidden_size
    emb_mean = np.zeros((n, H), dtype=np.float32)
    emb_last = np.zeros((n, H), dtype=np.float32)
    emb_mid = np.zeros((n, H), dtype=np.float32)
    ppl_arr = np.zeros((n, 24), dtype=np.float32)

    # Reduce batch size automatically for >3B models to prevent OOM on 16GB T4
    n_params = sum(p.numel() for p in model.parameters())
    bs = 4 if n_params > 2.5e9 else batch_size
    print(f"  Params: {n_params/1e9:.2f}B | Hidden: {H} | Batch size: {bs}", flush=True)

    order = np.argsort([len(t) for t in texts])
    t0 = time.time()
    for start in range(0, n, bs):
        b_idx = order[start : start + bs]
        enc = tokenizer([texts[i] for i in b_idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEVICE)
        out = model(**enc, output_hidden_states=True, use_cache=False)

        logits_raw = out.logits
        h_last = out.hidden_states[-1].float()
        h_mid = out.hidden_states[len(out.hidden_states) // 2].float()

        shift_raw = logits_raw[:, :-1, :]
        shift_labels = enc["input_ids"][:, 1:]
        shift_mask = enc["attention_mask"][:, 1:].bool()

        true_raw = shift_raw.gather(-1, shift_labels.unsqueeze(-1))
        tok_rank = (shift_raw > true_raw).sum(dim=-1).float()
        top2 = shift_raw.topk(2, dim=-1).values.float()
        tok_margin = top2[:, :, 0] - top2[:, :, 1]

        log_probs = F.log_softmax(shift_raw.float(), dim=-1)
        tok_nll = -log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        tok_ent = -(log_probs.exp() * log_probs).sum(dim=-1)

        for bi, orig_i in enumerate(b_idx):
            m = shift_mask[bi]
            nll = tok_nll[bi][m].cpu().numpy()
            ent = tok_ent[bi][m].cpu().numpy()
            rk = tok_rank[bi][m].cpu().numpy()
            mg = tok_margin[bi][m].cpu().numpy()

            vlen = int(enc["attention_mask"][bi].sum().item())
            emb_mean[orig_i] = h_last[bi, :vlen].mean(dim=0).cpu().numpy()
            emb_last[orig_i] = h_last[bi, vlen - 1].cpu().numpy()
            emb_mid[orig_i] = h_mid[bi, :vlen].mean(dim=0).cpu().numpy()

            if len(nll) < 2:
                continue
            half = len(nll) // 2
            ppl_arr[orig_i] = np.array([
                nll.mean(), nll.std(), np.median(nll),
                np.percentile(nll, 10), np.percentile(nll, 25),
                np.percentile(nll, 75), np.percentile(nll, 90), np.percentile(nll, 95),
                nll[:half].mean(), nll[half:].mean(), nll[half:].mean() - nll[:half].mean(),
                ent.mean(), ent.std(), np.median(ent), (nll - ent).mean(),
                (rk == 0).mean(), (rk < 5).mean(), (rk < 10).mean(), (rk < 50).mean(), (rk < 100).mean(),
                np.log1p(rk).mean(), np.log1p(rk).std(), mg.mean(), mg.std(),
            ], dtype=np.float32)

        if (start // bs) % 100 == 0:
            print(f"    {min(start + bs, n)}/{n} ({time.time()-t0:.1f}s)", flush=True)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()
    return emb_mean, emb_last, emb_mid, ppl_arr


llm_feats = []
for idx, mdir in enumerate(MODEL_DIRS):
    try:
        tr_f = extract_causal_llm_features(mdir, tr_texts, batch_size=8)
        te_f = extract_causal_llm_features(mdir, te_texts, batch_size=8)
        tag = f"llm{idx}_{mdir.parent.name}_{mdir.name}".replace("-", "_").replace(".", "_")[:28]
        llm_feats.append({"tag": tag, "tr": tr_f, "te": te_f})
        print(f"  [OK] Extracted {tag} ({time.time()-T0:.1f}s total)", flush=True)
    except Exception as e:
        print(f"  [WARN] Skipping {mdir} due to error: {e}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

assert len(llm_feats) > 0, "All LLM extractions failed!"
print(f"\\nSuccessfully extracted {len(llm_feats)} orthogonal LLM(s) in {time.time()-T0:.1f}s!", flush=True)
"""

CELL_7_TRAIN_V9 = """# 5-Fold GroupKFold Multi-LLM + Multi-Family Training & Inference
def make_cross_llm_ppl_ratios(ppl_list):
    \"\"\"Pairwise mean-NLL and entropy differences/ratios across orthogonal LLMs.\"\"\"
    if len(ppl_list) < 2:
        return np.zeros((len(ppl_list[0]), 0), dtype=np.float32)
    cols = []
    for i in range(len(ppl_list)):
        for j in range(i + 1, len(ppl_list)):
            nll_i, nll_j = ppl_list[i][:, 0], ppl_list[j][:, 0]
            ent_i, ent_j = ppl_list[i][:, 11], ppl_list[j][:, 11]
            top1_i, top1_j = ppl_list[i][:, 15], ppl_list[j][:, 15]
            cols.extend([
                nll_i - nll_j,
                nll_i / np.clip(nll_j, 0.1, None),
                ent_i - ent_j,
                top1_i - top1_j,
            ])
    return np.column_stack(cols).astype(np.float32)


tr_em_list = [f["tr"][0] for f in llm_feats]
te_em_list = [f["te"][0] for f in llm_feats]

te_cids = multi_llm_hybrid_clusters(te_texts, te_em_list, alpha_tfidf=0.55, sim_threshold=0.24, max_cluster_size=18)
print(f"Test recovered into {len(np.unique(te_cids))} prompt clusters (n={len(te_texts)})", flush=True)

tr_stylo_raw = extract_stylometric_features(tr_texts)
te_stylo_raw = extract_stylometric_features(te_texts)
te_st_df = add_cluster_relative_features(te_stylo_raw.reset_index(drop=True), te_texts, te_cids)

tr_skel = np.array([to_function_skeleton(t) for t in tr_texts])
te_skel = np.array([to_function_skeleton(t) for t in te_texts])
tr_punc = np.array([to_punct_sequence(t) for t in tr_texts])
te_punc = np.array([to_punct_sequence(t) for t in te_texts])

per_llm_keys = [f"lr_{f['tag']}" for f in llm_feats]
model_keys = ["tfidf_lr", "tfidf_svc", "centered_stylo_lr"] + per_llm_keys + [
    "fused_lr", "fused_super_mlp", "fused_setnet", "fused_cat", "fused_lgb"
]
oofs = {k: np.zeros((len(train_df), N_CLASSES), dtype=np.float64) for k in model_keys}
preds = {k: np.zeros((len(test_df), N_CLASSES), dtype=np.float64) for k in model_keys}
te_clusters = [np.where(te_cids == c)[0] for c in np.unique(te_cids)]

for fold in range(5):
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    tr_cids = multi_llm_hybrid_clusters(tr_texts[tr_idx], [e[tr_idx] for e in tr_em_list], alpha_tfidf=0.55, sim_threshold=0.24)
    va_cids = multi_llm_hybrid_clusters(tr_texts[va_idx], [e[va_idx] for e in tr_em_list], alpha_tfidf=0.55, sim_threshold=0.24)

    # 1. Multi-granularity TF-IDF (LR + Calibrated SVC)
    vecs = [
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80_000, dtype=np.float32),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 3), lowercase=False, token_pattern=r"(?u)\\b\\w+\\b|[—–;:,'\\\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=50_000, dtype=np.float32),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2, max_features=40_000, dtype=np.float32),
    ]
    tr_b, va_b, te_b, tr_cb, va_cb, te_cb = [], [], [], [], [], []
    for v in vecs:
        Xtr, Xva, Xte = v.fit_transform(tr_texts[tr_idx]), v.transform(tr_texts[va_idx]), v.transform(te_texts)
        tr_b.append(Xtr); va_b.append(Xva); te_b.append(Xte)
        tr_cb.append(cluster_center_sparse(Xtr, tr_cids))
        va_cb.append(cluster_center_sparse(Xva, va_cids))
        te_cb.append(cluster_center_sparse(Xte, te_cids))

    Xtr_tf, Xva_tf, Xte_tf = hstack(tr_b, format="csr"), hstack(va_b, format="csr"), hstack(te_b, format="csr")
    lr1 = LogisticRegression(C=5.0, max_iter=500, tol=1e-3, random_state=42 + fold).fit(Xtr_tf, y[tr_idx])
    oofs["tfidf_lr"][va_idx] = lr1.predict_proba(Xva_tf)
    preds["tfidf_lr"] += lr1.predict_proba(Xte_tf) / 5.0

    svc = CalibratedClassifierCV(LinearSVC(C=0.5, dual="auto", random_state=42 + fold), method="sigmoid", cv=3).fit(Xtr_tf, y[tr_idx])
    oofs["tfidf_svc"][va_idx] = svc.predict_proba(Xva_tf)
    preds["tfidf_svc"] += svc.predict_proba(Xte_tf) / 5.0

    # 2. Cluster-Centered TF-IDF + Stylo
    tr_st = add_cluster_relative_features(tr_stylo_raw.iloc[tr_idx].reset_index(drop=True), tr_texts[tr_idx], tr_cids)
    va_st = add_cluster_relative_features(tr_stylo_raw.iloc[va_idx].reset_index(drop=True), tr_texts[va_idx], va_cids)
    sc_st = StandardScaler()
    Xtr_st = np.clip(sc_st.fit_transform(tr_st.fillna(0.0).values), -5, 5).astype(np.float32)
    Xva_st = np.clip(sc_st.transform(va_st.fillna(0.0).values), -5, 5).astype(np.float32)
    Xte_st = np.clip(sc_st.transform(te_st_df.fillna(0.0).values), -5, 5).astype(np.float32)

    lr2 = LogisticRegression(C=2.0, max_iter=500, tol=1e-3, random_state=42 + fold)
    lr2.fit(hstack(tr_b + tr_cb + [csr_matrix(Xtr_st * 0.08)], format="csr"), y[tr_idx])
    oofs["centered_stylo_lr"][va_idx] = lr2.predict_proba(hstack(va_b + va_cb + [csr_matrix(Xva_st * 0.08)], format="csr"))
    preds["centered_stylo_lr"] += lr2.predict_proba(hstack(te_b + te_cb + [csr_matrix(Xte_st * 0.08)], format="csr")) / 5.0

    # 3. TF-IDF & Forensic Centered SVDs
    svd_tf = TruncatedSVD(n_components=128, random_state=42 + fold)
    Ztr_tf = normalize(svd_tf.fit_transform(hstack(tr_cb, format="csr")).astype(np.float32), norm="l2", axis=1)
    Zva_tf = normalize(svd_tf.transform(hstack(va_cb, format="csr")).astype(np.float32), norm="l2", axis=1)
    Zte_tf = normalize(svd_tf.transform(hstack(te_cb, format="csr")).astype(np.float32), norm="l2", axis=1)

    v_sk = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r"\\S+", sublinear_tf=True, min_df=3, max_features=50_000, dtype=np.float32)
    v_pu = TfidfVectorizer(ngram_range=(1, 5), lowercase=False, token_pattern=r"\\S+", sublinear_tf=True, min_df=3, max_features=15_000, dtype=np.float32)
    svd_fo = TruncatedSVD(n_components=64, random_state=42 + fold)
    Ztr_fo = normalize(svd_fo.fit_transform(cluster_center_sparse(hstack([v_sk.fit_transform(tr_skel[tr_idx]), v_pu.fit_transform(tr_punc[tr_idx])], format="csr"), tr_cids)).astype(np.float32), norm="l2", axis=1)
    Zva_fo = normalize(svd_fo.transform(cluster_center_sparse(hstack([v_sk.transform(tr_skel[va_idx]), v_pu.transform(tr_punc[va_idx])], format="csr"), va_cids)).astype(np.float32), norm="l2", axis=1)
    Zte_fo = normalize(svd_fo.transform(cluster_center_sparse(hstack([v_sk.transform(te_skel), v_pu.transform(te_punc)], format="csr"), te_cids)).astype(np.float32), norm="l2", axis=1)

    # 4. Per-LLM Feature Blocks + Dedicated Per-LLM Linear Heads + Cross-LLM Ratios
    tr_fused_parts = [Xtr_st * 0.12, Ztr_tf * 1.2, Ztr_fo * 0.9]
    va_fused_parts = [Xva_st * 0.12, Zva_tf * 1.2, Zva_fo * 0.9]
    te_fused_parts = [Xte_st * 0.12, Zte_tf * 1.2, Zte_fo * 0.9]

    tr_tab_parts = [tr_st.fillna(0.0).values.astype(np.float32)]
    va_tab_parts = [va_st.fillna(0.0).values.astype(np.float32)]
    te_tab_parts = [te_st_df.fillna(0.0).values.astype(np.float32)]

    tr_ppls, va_ppls, te_ppls = [], [], []
    for fobj in llm_feats:
        em_tr, el_tr, emd_tr, ppl_tr = fobj["tr"]
        em_te, el_te, emd_te, ppl_te = fobj["te"]
        tr_ppls.append(ppl_tr[tr_idx]); va_ppls.append(ppl_tr[va_idx]); te_ppls.append(ppl_te)

        def build_llm_blk(em, el, emd, ppl, cids):
            return (
                normalize(em, norm="l2", axis=1),
                cluster_center_dense(em, cids, l2_norm=True),
                cluster_center_dense(el, cids, l2_norm=True),
                normalize(emd, norm="l2", axis=1),
                cluster_center_dense(emd, cids, l2_norm=True),
                np.hstack([ppl, cluster_center_dense(ppl, cids, l2_norm=False)]),
            )
        b_tr = build_llm_blk(em_tr[tr_idx], el_tr[tr_idx], emd_tr[tr_idx], ppl_tr[tr_idx], tr_cids)
        b_va = build_llm_blk(em_tr[va_idx], el_tr[va_idx], emd_tr[va_idx], ppl_tr[va_idx], va_cids)
        b_te = build_llm_blk(em_te, el_te, emd_te, ppl_te, te_cids)

        sc_p = StandardScaler()
        p_tr = np.clip(sc_p.fit_transform(b_tr[5]), -5, 5).astype(np.float32)
        p_va = np.clip(sc_p.transform(b_va[5]), -5, 5).astype(np.float32)
        p_te = np.clip(sc_p.transform(b_te[5]), -5, 5).astype(np.float32)

        L_tr = np.hstack([b_tr[0], b_tr[1]*1.6, b_tr[2]*0.8, b_tr[3]*0.7, b_tr[4]*1.3, p_tr*0.15]).astype(np.float32)
        L_va = np.hstack([b_va[0], b_va[1]*1.6, b_va[2]*0.8, b_va[3]*0.7, b_va[4]*1.3, p_va*0.15]).astype(np.float32)
        L_te = np.hstack([b_te[0], b_te[1]*1.6, b_te[2]*0.8, b_te[3]*0.7, b_te[4]*1.3, p_te*0.15]).astype(np.float32)

        # Dedicated per-LLM LogisticRegression
        key = f"lr_{fobj['tag']}"
        clf_l = LogisticRegression(C=1.5, max_iter=800, tol=1e-3, random_state=42 + fold).fit(L_tr, y[tr_idx])
        oofs[key][va_idx] = clf_l.predict_proba(L_va)
        preds[key] += clf_l.predict_proba(L_te) / 5.0

        tr_fused_parts.append(L_tr); va_fused_parts.append(L_va); te_fused_parts.append(L_te)

        # Compact SVD of cluster-centered LLM hidden states for GBDTs
        svd_l = TruncatedSVD(n_components=36, random_state=42 + fold)
        tr_tab_parts.extend([b_tr[5].astype(np.float32), svd_l.fit_transform(np.hstack([b_tr[1], b_tr[4]])).astype(np.float32)])
        va_tab_parts.extend([b_va[5].astype(np.float32), svd_l.transform(np.hstack([b_va[1], b_va[4]])).astype(np.float32)])
        te_tab_parts.extend([b_te[5].astype(np.float32), svd_l.transform(np.hstack([b_te[1], b_te[4]])).astype(np.float32)])

    # Cross-LLM pairwise NLL/entropy ratios & deltas!
    if len(llm_feats) >= 2:
        r_tr_raw = make_cross_llm_ppl_ratios(tr_ppls)
        r_va_raw = make_cross_llm_ppl_ratios(va_ppls)
        r_te_raw = make_cross_llm_ppl_ratios(te_ppls)
        r_tr = np.hstack([r_tr_raw, cluster_center_dense(r_tr_raw, tr_cids, l2_norm=False)])
        r_va = np.hstack([r_va_raw, cluster_center_dense(r_va_raw, va_cids, l2_norm=False)])
        r_te = np.hstack([r_te_raw, cluster_center_dense(r_te_raw, te_cids, l2_norm=False)])
        sc_r = StandardScaler()
        tr_fused_parts.append(np.clip(sc_r.fit_transform(r_tr), -5, 5).astype(np.float32) * 0.25)
        va_fused_parts.append(np.clip(sc_r.transform(r_va), -5, 5).astype(np.float32) * 0.25)
        te_fused_parts.append(np.clip(sc_r.transform(r_te), -5, 5).astype(np.float32) * 0.25)
        tr_tab_parts.append(r_tr.astype(np.float32))
        va_tab_parts.append(r_va.astype(np.float32))
        te_tab_parts.append(r_te.astype(np.float32))

    Xtr_all = np.hstack(tr_fused_parts).astype(np.float32)
    Xva_all = np.hstack(va_fused_parts).astype(np.float32)
    Xte_all = np.hstack(te_fused_parts).astype(np.float32)

    # 5a. Fused Multi-LLM LR
    lr_f = LogisticRegression(C=2.0, max_iter=1000, tol=1e-3, random_state=42 + fold).fit(Xtr_all, y[tr_idx])
    oofs["fused_lr"][va_idx] = lr_f.predict_proba(Xva_all)
    preds["fused_lr"] += lr_f.predict_proba(Xte_all) / 5.0

    # 5b. 5-seed SuperGatedMLP (Linear + Cosine head)
    Xtr_t = torch.tensor(Xtr_all, device=DEVICE)
    ytr_t = torch.tensor(y[tr_idx], dtype=torch.long, device=DEVICE)
    Xva_t = torch.tensor(Xva_all, device=DEVICE)
    Xte_t = torch.tensor(Xte_all, device=DEVICE)

    p_va_mlp, p_te_mlp = np.zeros((len(va_idx), N_CLASSES)), np.zeros((len(test_df), N_CLASSES))
    for s in range(5):
        torch.manual_seed(100 + fold * 10 + s)
        m = SuperGatedMLP(Xtr_all.shape[1], n_classes=N_CLASSES, hidden=640, dropout=0.45).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_ll, best_va, best_te = 1e9, None, None
        for ep in range(50):
            m.train()
            perm_t = torch.randperm(len(Xtr_all), device=DEVICE)
            for i in range(0, len(Xtr_all), 64):
                idx = perm_t[i:i+64]
                opt.zero_grad(); crit(m(Xtr_t[idx]), ytr_t[idx]).backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                pr_va = torch.softmax(m(Xva_t), dim=-1).cpu().numpy()
            ll = log_loss(y[va_idx], np.clip(pr_va, 1e-15, 1.0), labels=list(range(N_CLASSES)))
            if ll < best_ll:
                best_ll, best_va = ll, pr_va
                with torch.no_grad():
                    best_te = torch.softmax(m(Xte_t), dim=-1).cpu().numpy()
        p_va_mlp += best_va / 5.0
        p_te_mlp += best_te / 5.0
    oofs["fused_super_mlp"][va_idx] = p_va_mlp
    preds["fused_super_mlp"] += p_te_mlp / 5.0

    # 5c. 3-seed DirectClusterSetNet (Cross-Passage Self-Attention)
    tr_clusters = [np.where(tr_cids == c)[0] for c in np.unique(tr_cids)]
    va_clusters = [np.where(va_cids == c)[0] for c in np.unique(va_cids)]
    p_va_set, p_te_set = np.zeros((len(va_idx), N_CLASSES)), np.zeros((len(test_df), N_CLASSES))
    for s in range(3):
        torch.manual_seed(200 + fold * 10 + s)
        rng_s = np.random.default_rng(200 + fold * 10 + s)
        net = DirectClusterSetNet(Xtr_all.shape[1], n_classes=N_CLASSES, d_model=256, n_heads=4, n_layers=2, dropout=0.35).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_ll, best_va, best_te = 1e9, None, None
        for ep in range(45):
            net.train()
            rng_s.shuffle(tr_clusters)
            for cl in tr_clusters:
                sub = rng_s.choice(cl, size=int(rng_s.integers(4, len(cl) + 1)), replace=False) if (len(cl) > 5 and rng_s.random() < 0.5) else cl
                opt.zero_grad()
                loss = crit(net(Xtr_t[sub].unsqueeze(0)).squeeze(0), ytr_t[sub])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
            net.eval()
            pr_va = np.zeros((len(va_idx), N_CLASSES), dtype=np.float64)
            with torch.no_grad():
                for cl in va_clusters:
                    pr_va[cl] = torch.softmax(net(Xva_t[cl].unsqueeze(0)).squeeze(0), dim=-1).cpu().numpy()
            ll = log_loss(y[va_idx], np.clip(pr_va, 1e-15, 1.0), labels=list(range(N_CLASSES)))
            if ll < best_ll:
                best_ll, best_va = ll, pr_va
                pr_te = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)
                with torch.no_grad():
                    for cl in te_clusters:
                        pr_te[cl] = torch.softmax(net(Xte_t[cl].unsqueeze(0)).squeeze(0), dim=-1).cpu().numpy()
                best_te = pr_te
        p_va_set += best_va / 3.0
        p_te_set += best_te / 3.0
    oofs["fused_setnet"][va_idx] = p_va_set
    preds["fused_setnet"] += p_te_set / 3.0

    # 5d. Multi-LLM PPL+SVD CatBoost & LightGBM
    Xtr_tab = np.hstack(tr_tab_parts)
    Xva_tab = np.hstack(va_tab_parts)
    Xte_tab = np.hstack(te_tab_parts)

    cat = CatBoostClassifier(
        loss_function="MultiClass", iterations=1800, learning_rate=0.05, depth=5,
        l2_leaf_reg=6.0, random_seed=42 + fold, early_stopping_rounds=80, verbose=False, thread_count=-1,
    )
    cat.fit(Xtr_tab, y[tr_idx], eval_set=(Xva_tab, y[va_idx]), use_best_model=True)
    oofs["fused_cat"][va_idx] = cat.predict_proba(Xva_tab)
    preds["fused_cat"] += cat.predict_proba(Xte_tab) / 5.0

    m_lgb = lgb.LGBMClassifier(
        objective="multiclass", num_class=N_CLASSES, n_estimators=1500, learning_rate=0.03,
        num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.45,
        reg_alpha=1.0, reg_lambda=5.0, random_state=42 + fold, n_jobs=-1, verbose=-1,
    )
    m_lgb.fit(Xtr_tab, y[tr_idx], eval_set=[(Xva_tab, y[va_idx])], callbacks=[lgb.early_stopping(60, verbose=False)])
    oofs["fused_lgb"][va_idx] = m_lgb.predict_proba(Xva_tab)
    preds["fused_lgb"] += m_lgb.predict_proba(Xte_tab) / 5.0

    print(f"Fold {fold} complete ({time.time()-T0:.1f}s)", flush=True)
"""

CELL_8_SUBMIT_V9 = """# Nested-CV Log-Prob Ensemble + Multi-LLM Hybrid Clustering + Hungarian -> submission.parquet
all_tr_cids = multi_llm_hybrid_clusters(tr_texts, tr_em_list, alpha_tfidf=0.55, sim_threshold=0.24, max_cluster_size=18)

print("=== Individual Model 5-Fold OOF ===")
for k in model_keys:
    raw = balanced_accuracy_score(y, oofs[k].argmax(axis=1))
    ll = log_loss(y, np.clip(oofs[k], 1e-15, 1.0), labels=list(range(N_CLASSES)))
    hung = balanced_accuracy_score(y, hungarian_assign(oofs[k], all_tr_cids))
    print(f"  {k:32s} | Raw: {raw:.5f} | LogLoss: {ll:.5f} | Hungarian: {hung:.5f}")

oof_ens, weights, temp = optimize_logprob_weights([oofs[k] for k in model_keys], y, folds)
print("\\n=== Final Nested-CV Ensemble Weights ===")
for k, w in zip(model_keys, weights):
    if w > 0.005:
        print(f"  {k:32s}: {w:.4f}")
print(f"  temperature                     : {temp:.4f}")

raw_acc = balanced_accuracy_score(y, oof_ens.argmax(axis=1))
ens_ll = log_loss(y, np.clip(oof_ens, 1e-15, 1.0), labels=list(range(N_CLASSES)))
hung_acc = balanced_accuracy_score(y, hungarian_assign(oof_ens, all_tr_cids))
oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof_ens, train_df["prompt_id"].values))
print(f"\\n>>> FINAL v9 OOF | Raw: {raw_acc:.5f} | LogLoss: {ens_ll:.5f} | Unsupervised Hungarian: {hung_acc:.5f} (Oracle: {oracle_acc:.5f}) <<<")

te_logits = sum(weights[j] * np.log(np.clip(preds[k], 1e-12, 1.0)) for j, k in enumerate(model_keys)) * temp
te_probs = softmax(te_logits, axis=1)
te_pred_ids = hungarian_assign(te_probs, te_cids)
te_pred_models = [classes[i] for i in te_pred_ids]

sub = pd.DataFrame({"id": test_df["id"].astype(str), "model": pd.Series(te_pred_models, dtype="string")})
assert len(sub) == len(test_df), f"Row count mismatch: {len(sub)} vs {len(test_df)}"
assert list(sub.columns) == ["id", "model"], f"Bad columns: {sub.columns}"
assert sub.isnull().sum().sum() == 0, "Null values found!"
assert set(sub["model"].unique()).issubset(set(classes)), "Unknown model class!"

sub.to_parquet(OUTPUT_PATH, index=False)
print(f"\\nSaved verified v9 submission to {OUTPUT_PATH} ({len(sub)} rows) in {time.time()-T0:.1f}s!")
print(sub.head(10))
print("\\nPredicted model counts:")
print(sub["model"].value_counts())
"""

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.cells = [
    nbf.v4.new_markdown_cell(CELL_1_MD),
    nbf.v4.new_code_cell(CELL_2_IMPORTS),
    nbf.v4.new_code_cell(CELL_3_PATHS),
    nbf.v4.new_code_cell(CELL_4_FEATURES_V9),
    nbf.v4.new_code_cell(CELL_5_MULTI_LLM),
    nbf.v4.new_code_cell(CELL_6_MODELS),
    nbf.v4.new_code_cell(CELL_7_TRAIN_V9),
    nbf.v4.new_code_cell(CELL_8_SUBMIT_V9),
]

nb_path = OUT_DIR / "name-that-llm-v9-4llm.ipynb"
with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

meta = {
    "id": "ggmljs/name-that-llm-v9-4llm-ensemble",
    "title": "Name That LLM v9 4-LLM Ensemble",
    "code_file": "name-that-llm-v9-4llm.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_tpu": "false",
    "enable_internet": "false",
    "dataset_sources": [],
    "competition_sources": ["name-that-llm"],
    "kernel_sources": [],
    "model_sources": [
        "qwen-lm/qwen2.5/transformers/3b/1",
        "qwen-lm/qwen2.5/transformers/1.5b-instruct/1",
        "manojkumarcs28/smollm2-1-7b-instruct/pyTorch/default/1",
        "Microsoft/phi-3/pyTorch/phi-3.5-mini-instruct/2",
    ],
}
meta_path = OUT_DIR / "kernel-metadata.json"
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Generated {nb_path} and {meta_path} successfully!")
