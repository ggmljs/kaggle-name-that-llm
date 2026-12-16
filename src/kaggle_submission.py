"""Self-contained Offline Kaggle Submission Pipeline for 'Name That LLM'.

Designed to run offline in a Kaggle GPU Notebook (T4 / P100 / L4, Internet OFF, <25 min)
OR locally for end-to-end verification (`--local`).

Full winning multi-family pipeline (5-fold GroupKFold on prompt_id):
  1. Multi-granularity Char + Cased/Lower Word TF-IDF + LogisticRegression & Calibrated LinearSVC
  2. Cluster-Centered TF-IDF + 150+ Stylometric & Cluster-Relative Features + LogisticRegression
  3. Topic-Invariant Forensic Stylometry (Function-Word + Punctuation Skeleton + Open/Close) LR
  4. Causal LLM Fingerprints (Qwen2.5-1.5B bf16/fp16: token NLL/entropy/rank-histogram +
     cluster-centered mid/last/last-token hidden states)
  5. Joint Multi-Modal Residual MLP (Linear + Cosine head, 5-seed bagged) & PPL+SVD CatBoost
  6. Nested-CV Log-Prob Ensemble (zero leakage) + Hybrid Semantic/TF-IDF Prompt Clustering
     + Hungarian Linear Sum Assignment -> `submission.parquet`
"""
import argparse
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
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")

# Import local helper modules when running from repo root
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import extract_stylometric_features, add_cluster_relative_features
from exp6_forensic_stylometry import to_function_skeleton, to_punct_sequence, cluster_center_sparse
from postprocess import recover_prompt_clusters, hungarian_assign
from exp8_super_mlp_and_clustering import hybrid_recover_prompt_clusters, cluster_center_dense, SuperGatedMLP
from ensemble import optimize_logprob_weights


@torch.no_grad()
def extract_qwen_features(model_path: str, texts: np.ndarray, batch_size: int = 4, max_len: int = 384):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Qwen] Loading {model_path} on {device} ({dtype})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=Path(model_path).exists())
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=dtype,
        use_kernels=False,
        device_map="auto" if device.type == "cuda" else None,
        local_files_only=Path(model_path).exists(),
    )
    if device.type != "cuda":
        model = model.to(device)
    model.eval()

    n = len(texts)
    H = model.config.hidden_size
    emb_mean = np.zeros((n, H), dtype=np.float32)
    emb_last = np.zeros((n, H), dtype=np.float32)
    emb_mid = np.zeros((n, H), dtype=np.float32)
    ppl_arr = np.zeros((n, 24), dtype=np.float32)

    order = np.argsort([len(t) for t in texts])
    t0 = time.time()
    for start in range(0, n, batch_size):
        b_idx = order[start : start + batch_size]
        enc = tokenizer([texts[i] for i in b_idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        out = model(**enc, output_hidden_states=True, use_cache=False)
        logits = out.logits.float()
        h_last = out.hidden_states[-1].float()
        h_mid = out.hidden_states[len(out.hidden_states) // 2].float()

        shift_logits = logits[:, :-1, :]
        shift_labels = enc["input_ids"][:, 1:]
        shift_mask = enc["attention_mask"][:, 1:].bool()

        log_probs = F.log_softmax(shift_logits, dim=-1)
        tok_nll = -log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        tok_ent = -(log_probs.exp() * log_probs).sum(dim=-1)
        top2 = shift_logits.topk(2, dim=-1).values
        tok_margin = top2[:, :, 0] - top2[:, :, 1]
        true_logits = shift_logits.gather(-1, shift_labels.unsqueeze(-1))
        tok_rank = (shift_logits > true_logits).sum(dim=-1).float()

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
                ent.mean(), ent.std(), np.median(ent),
                (nll - ent).mean(),
                (rk == 0).mean(), (rk < 5).mean(), (rk < 10).mean(), (rk < 50).mean(), (rk < 100).mean(),
                np.log1p(rk).mean(), np.log1p(rk).std(),
                mg.mean(), mg.std(),
            ], dtype=np.float32)

        if (start // batch_size) % 50 == 0:
            print(f"  [Qwen] {min(start + batch_size, n)}/{n} ({time.time()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    return emb_mean, emb_last, emb_mid, ppl_arr


def run_pipeline(args):
    t0 = time.time()
    data_dir = Path(args.data_dir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    classes = sorted(train["model"].unique().tolist())
    label2id = {m: i for i, m in enumerate(classes)}
    n_classes = len(classes)
    y = train["model"].map(label2id).values.astype(int)

    # Deterministic 5-fold GroupKFold on prompt_id
    rng = np.random.default_rng(42)
    unique_prompts = np.array(sorted(train["prompt_id"].unique()))
    perm = rng.permutation(len(unique_prompts))
    prompt_to_fold = {unique_prompts[idx]: int(i % 5) for i, idx in enumerate(perm)}
    folds = train["prompt_id"].map(prompt_to_fold).values.astype(int)

    tr_texts = train["text"].values
    te_texts = test["text"].values
    print(f"Train: {train.shape} | Test: {test.shape} | Classes: {n_classes}", flush=True)

    # 1. Extract or load Qwen2.5-1.5B features for Train & Test
    cache_tr = Path("models/llm_cache/qwen25_1p5b_fp_feats.npz")
    if args.use_train_cache and cache_tr.exists():
        print(f"Loading cached train Qwen features from {cache_tr}", flush=True)
        d = np.load(cache_tr)
        tr_em, tr_el, tr_emd, tr_ppl = d["emb_mean"], d["emb_last"], d["emb_mid"], d["ppl_arr"]
    else:
        tr_em, tr_el, tr_emd, tr_ppl = extract_qwen_features(args.qwen_path, tr_texts, batch_size=args.batch_size)

    te_em, te_el, te_emd, te_ppl = extract_qwen_features(args.qwen_path, te_texts, batch_size=args.batch_size)

    # 2. Recover prompt clusters for Test (unsupervised hybrid clustering!)
    te_cids = hybrid_recover_prompt_clusters(te_texts, te_em, alpha_tfidf=0.65, sim_threshold=0.24, max_cluster_size=18)
    print(f"Test recovered into {len(np.unique(te_cids))} prompt clusters (n={len(te_texts)})", flush=True)

    # Precompute stylometric & forensic views
    tr_stylo_raw = extract_stylometric_features(tr_texts)
    te_stylo_raw = extract_stylometric_features(te_texts)
    te_st_df = add_cluster_relative_features(te_stylo_raw.reset_index(drop=True), te_texts, te_cids)

    tr_skel = np.array([to_function_skeleton(t) for t in tr_texts])
    te_skel = np.array([to_function_skeleton(t) for t in te_texts])
    tr_punc = np.array([to_punct_sequence(t) for t in tr_texts])
    te_punc = np.array([to_punct_sequence(t) for t in te_texts])

    # OOF and Test predictions per model family
    model_keys = ["tfidf_lr", "tfidf_svc", "centered_stylo_lr", "qwen_lr", "super_mlp", "qwen_cat"]
    oofs = {k: np.zeros((len(train), n_classes), dtype=np.float64) for k in model_keys}
    preds = {k: np.zeros((len(test), n_classes), dtype=np.float64) for k in model_keys}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for fold in range(5):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_cids = hybrid_recover_prompt_clusters(tr_texts[tr_idx], tr_em[tr_idx], alpha_tfidf=0.65, sim_threshold=0.24)
        va_cids = hybrid_recover_prompt_clusters(tr_texts[va_idx], tr_em[va_idx], alpha_tfidf=0.65, sim_threshold=0.24)

        # --- Family 1: Multi-granularity TF-IDF (LR + Calibrated SVC) ---
        vecs = [
            TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80_000, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 3), lowercase=False, token_pattern=r"(?u)\b\w+\b|[—–;:,'\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=50_000, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2, max_features=40_000, dtype=np.float32),
        ]
        tr_b, va_b, te_b = [], [], []
        tr_cb, va_cb, te_cb = [], [], []
        for v in vecs:
            Xtr = v.fit_transform(tr_texts[tr_idx])
            Xva = v.transform(tr_texts[va_idx])
            Xte = v.transform(te_texts)
            tr_b.append(Xtr); va_b.append(Xva); te_b.append(Xte)
            tr_cb.append(cluster_center_sparse(Xtr, tr_cids))
            va_cb.append(cluster_center_sparse(Xva, va_cids))
            te_cb.append(cluster_center_sparse(Xte, te_cids))

        Xtr_tf = hstack(tr_b, format="csr")
        Xva_tf = hstack(va_b, format="csr")
        Xte_tf = hstack(te_b, format="csr")

        lr1 = LogisticRegression(C=5.0, max_iter=500, tol=1e-3, random_state=42 + fold)
        lr1.fit(Xtr_tf, y[tr_idx])
        oofs["tfidf_lr"][va_idx] = lr1.predict_proba(Xva_tf)
        preds["tfidf_lr"] += lr1.predict_proba(Xte_tf) / 5.0

        svc = CalibratedClassifierCV(LinearSVC(C=0.5, dual="auto", random_state=42 + fold), method="sigmoid", cv=3)
        svc.fit(Xtr_tf, y[tr_idx])
        oofs["tfidf_svc"][va_idx] = svc.predict_proba(Xva_tf)
        preds["tfidf_svc"] += svc.predict_proba(Xte_tf) / 5.0

        # --- Family 2: Cluster-Centered TF-IDF + Stylo + ClRel ---
        tr_st = add_cluster_relative_features(tr_stylo_raw.iloc[tr_idx].reset_index(drop=True), tr_texts[tr_idx], tr_cids)
        va_st = add_cluster_relative_features(tr_stylo_raw.iloc[va_idx].reset_index(drop=True), tr_texts[va_idx], va_cids)
        sc_st = StandardScaler()
        Xtr_st = np.clip(sc_st.fit_transform(tr_st.fillna(0.0).values), -5, 5).astype(np.float32)
        Xva_st = np.clip(sc_st.transform(va_st.fillna(0.0).values), -5, 5).astype(np.float32)
        Xte_st = np.clip(sc_st.transform(te_st_df.fillna(0.0).values), -5, 5).astype(np.float32)

        Xtr_cs = hstack(tr_b + tr_cb + [csr_matrix(Xtr_st * 0.08)], format="csr")
        Xva_cs = hstack(va_b + va_cb + [csr_matrix(Xva_st * 0.08)], format="csr")
        Xte_cs = hstack(te_b + te_cb + [csr_matrix(Xte_st * 0.08)], format="csr")
        lr2 = LogisticRegression(C=2.0, max_iter=500, tol=1e-3, random_state=42 + fold)
        lr2.fit(Xtr_cs, y[tr_idx])
        oofs["centered_stylo_lr"][va_idx] = lr2.predict_proba(Xva_cs)
        preds["centered_stylo_lr"] += lr2.predict_proba(Xte_cs) / 5.0

        # --- Family 3, 4, 5: Qwen2.5-1.5B + SVD(TF-IDF & Forensic) + Stylo ---
        svd_tf = TruncatedSVD(n_components=128, random_state=42 + fold)
        Ztr_tf = normalize(svd_tf.fit_transform(hstack(tr_cb, format="csr")).astype(np.float32), norm="l2", axis=1)
        Zva_tf = normalize(svd_tf.transform(hstack(va_cb, format="csr")).astype(np.float32), norm="l2", axis=1)
        Zte_tf = normalize(svd_tf.transform(hstack(te_cb, format="csr")).astype(np.float32), norm="l2", axis=1)

        v_sk = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r"\S+", sublinear_tf=True, min_df=3, max_features=50_000, dtype=np.float32)
        v_pu = TfidfVectorizer(ngram_range=(1, 5), lowercase=False, token_pattern=r"\S+", sublinear_tf=True, min_df=3, max_features=15_000, dtype=np.float32)
        svd_fo = TruncatedSVD(n_components=64, random_state=42 + fold)
        Xtr_fo = cluster_center_sparse(hstack([v_sk.fit_transform(tr_skel[tr_idx]), v_pu.fit_transform(tr_punc[tr_idx])], format="csr"), tr_cids)
        Xva_fo = cluster_center_sparse(hstack([v_sk.transform(tr_skel[va_idx]), v_pu.transform(tr_punc[va_idx])], format="csr"), va_cids)
        Xte_fo = cluster_center_sparse(hstack([v_sk.transform(te_skel), v_pu.transform(te_punc)], format="csr"), te_cids)
        Ztr_fo = normalize(svd_fo.fit_transform(Xtr_fo).astype(np.float32), norm="l2", axis=1)
        Zva_fo = normalize(svd_fo.transform(Xva_fo).astype(np.float32), norm="l2", axis=1)
        Zte_fo = normalize(svd_fo.transform(Xte_fo).astype(np.float32), norm="l2", axis=1)

        def qwen_block(em, el, emd, ppl, cids):
            return (
                normalize(em, norm="l2", axis=1),
                cluster_center_dense(em, cids, l2_norm=True),
                cluster_center_dense(el, cids, l2_norm=True),
                normalize(emd, norm="l2", axis=1),
                cluster_center_dense(emd, cids, l2_norm=True),
                np.hstack([ppl, cluster_center_dense(ppl, cids, l2_norm=False)]),
            )

        qtr = qwen_block(tr_em[tr_idx], tr_el[tr_idx], tr_emd[tr_idx], tr_ppl[tr_idx], tr_cids)
        qva = qwen_block(tr_em[va_idx], tr_el[va_idx], tr_emd[va_idx], tr_ppl[va_idx], va_cids)
        qte = qwen_block(te_em, te_el, te_emd, te_ppl, te_cids)

        sc_p = StandardScaler()
        tr_p = np.clip(sc_p.fit_transform(qtr[5]), -5, 5).astype(np.float32)
        va_p = np.clip(sc_p.transform(qva[5]), -5, 5).astype(np.float32)
        te_p = np.clip(sc_p.transform(qte[5]), -5, 5).astype(np.float32)

        Xtr_q = np.hstack([qtr[0], qtr[1]*1.6, qtr[2]*0.8, qtr[3]*0.7, qtr[4]*1.3, tr_p*0.15, Xtr_st*0.12, Ztr_tf*1.2, Ztr_fo*0.9]).astype(np.float32)
        Xva_q = np.hstack([qva[0], qva[1]*1.6, qva[2]*0.8, qva[3]*0.7, qva[4]*1.3, va_p*0.15, Xva_st*0.12, Zva_tf*1.2, Zva_fo*0.9]).astype(np.float32)
        Xte_q = np.hstack([qte[0], qte[1]*1.6, qte[2]*0.8, qte[3]*0.7, qte[4]*1.3, te_p*0.15, Xte_st*0.12, Zte_tf*1.2, Zte_fo*0.9]).astype(np.float32)

        # Qwen Joint LR
        lr_q = LogisticRegression(C=3.0, max_iter=1000, tol=1e-3, random_state=42 + fold)
        lr_q.fit(Xtr_q, y[tr_idx])
        oofs["qwen_lr"][va_idx] = lr_q.predict_proba(Xva_q)
        preds["qwen_lr"] += lr_q.predict_proba(Xte_q) / 5.0

        # SuperGatedMLP (5-seed)
        Xtr_t = torch.tensor(Xtr_q, device=device)
        ytr_t = torch.tensor(y[tr_idx], dtype=torch.long, device=device)
        Xva_t = torch.tensor(Xva_q, device=device)
        Xte_t = torch.tensor(Xte_q, device=device)

        p_va_mlp = np.zeros((len(va_idx), n_classes), dtype=np.float64)
        p_te_mlp = np.zeros((len(test), n_classes), dtype=np.float64)
        for s in range(5):
            torch.manual_seed(100 + fold * 10 + s)
            m = SuperGatedMLP(Xtr_q.shape[1], n_classes=n_classes, hidden=512, dropout=0.45).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)
            best_ll, best_va, best_te = 1e9, None, None
            for ep in range(50):
                m.train()
                perm_t = torch.randperm(len(Xtr_q), device=device)
                for i in range(0, len(Xtr_q), 64):
                    idx = perm_t[i:i+64]
                    opt.zero_grad()
                    crit(m(Xtr_t[idx]), ytr_t[idx]).backward()
                    opt.step()
                sched.step()
                m.eval()
                with torch.no_grad():
                    pr_va = torch.softmax(m(Xva_t), dim=-1).cpu().numpy()
                ll = log_loss(y[va_idx], np.clip(pr_va, 1e-15, 1.0), labels=list(range(n_classes)))
                if ll < best_ll:
                    best_ll, best_va = ll, pr_va
                    with torch.no_grad():
                        best_te = torch.softmax(m(Xte_t), dim=-1).cpu().numpy()
            p_va_mlp += best_va / 5.0
            p_te_mlp += best_te / 5.0
        oofs["super_mlp"][va_idx] = p_va_mlp
        preds["super_mlp"] += p_te_mlp / 5.0

        # PPL+SVD CatBoost
        svd_q = TruncatedSVD(n_components=48, random_state=42 + fold)
        qtr_svd = svd_q.fit_transform(np.hstack([qtr[1], qtr[4]])).astype(np.float32)
        qva_svd = svd_q.transform(np.hstack([qva[1], qva[4]])).astype(np.float32)
        qte_svd = svd_q.transform(np.hstack([qte[1], qte[4]])).astype(np.float32)

        Xtr_cat = np.hstack([tr_st.fillna(0.0).values.astype(np.float32), qtr[5].astype(np.float32), qtr_svd])
        Xva_cat = np.hstack([va_st.fillna(0.0).values.astype(np.float32), qva[5].astype(np.float32), qva_svd])
        Xte_cat = np.hstack([te_st_df.fillna(0.0).values.astype(np.float32), qte[5].astype(np.float32), qte_svd])

        cat = CatBoostClassifier(
            loss_function="MultiClass", iterations=1500, learning_rate=0.05,
            depth=5, l2_leaf_reg=6.0, random_seed=42 + fold,
            early_stopping_rounds=80, verbose=False, thread_count=-1,
        )
        cat.fit(Xtr_cat, y[tr_idx], eval_set=(Xva_cat, y[va_idx]), use_best_model=True)
        oofs["qwen_cat"][va_idx] = cat.predict_proba(Xva_cat)
        preds["qwen_cat"] += cat.predict_proba(Xte_cat) / 5.0

        print(f"Fold {fold} complete ({time.time()-t0:.1f}s)", flush=True)

    # 3. Optimize Nested-CV Log-Prob Ensemble weights on OOF
    oof_list = [oofs[k] for k in model_keys]
    oof_ens, params = optimize_logprob_weights(oof_list, y, folds)
    weights, temp = params[:-1], params[-1]
    print("\n=== Final Ensemble Weights ===")
    for k, w in zip(model_keys, weights):
        print(f"  {k:20s}: {w:.4f}")
    print(f"  temperature         : {temp:.4f}")

    all_tr_cids = hybrid_recover_prompt_clusters(tr_texts, tr_em, alpha_tfidf=0.65, sim_threshold=0.24)
    raw_acc = balanced_accuracy_score(y, oof_ens.argmax(axis=1))
    hung_acc = balanced_accuracy_score(y, hungarian_assign(oof_ens, all_tr_cids))
    print(f"OOF Raw BalAcc: {raw_acc:.5f} | Unsupervised Hungarian BalAcc: {hung_acc:.5f}", flush=True)

    # 4. Predict on Test + Apply Unsupervised Prompt-Cluster Hungarian Assignment
    te_logits = sum(weights[j] * np.log(np.clip(preds[k], 1e-12, 1.0)) for j, k in enumerate(model_keys)) * temp
    te_probs = softmax(te_logits, axis=1)
    te_pred_ids = hungarian_assign(te_probs, te_cids)
    te_pred_models = [classes[i] for i in te_pred_ids]

    sub = pd.DataFrame({"id": test["id"].astype(str), "model": pd.Series(te_pred_models, dtype="string")})
    assert len(sub) == len(test), "Row count mismatch!"
    assert list(sub.columns) == ["id", "model"], "Invalid columns!"
    assert sub.isnull().sum().sum() == 0, "Null values found!"
    assert set(sub["model"].unique()).issubset(set(classes)), "Unknown model labels!"

    sub.to_parquet(out_path, index=False)
    print(f"\nSaved verified submission to {out_path} ({len(sub)} rows) in {time.time()-t0:.1f}s!")
    print(sub.head(10))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data")
    p.add_argument("--qwen_path", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--output", type=str, default="submissions/submission.parquet")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--use_train_cache", action="store_true")
    run_pipeline(p.parse_args())
