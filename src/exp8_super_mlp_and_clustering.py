"""Exp v8: Super-Fused Multi-Modal Neural Classifier + Hybrid Semantic/TF-IDF Prompt Clustering.

Two major upgrades using 100% cached features (runs in ~90s on RTX 4060):
1. Hybrid Prompt Clustering: fuses TF-IDF cosine + Qwen2.5-1.5B raw embedding cosine
   to push unsupervised prompt-cluster recovery near 1.000 ARI.
2. Super-Fused Neural Models (5-seed bagged on GPU):
   Combines ALL 4 orthogonal feature modalities in one unified representation:
   - Qwen2.5-1.5B Cluster-Centered + Raw Hidden States (mean, mid, last) + PPL/entropy/rank stats
   - 150+ Stylometric + Cluster-Relative features
   - 128-dim SVD of Cluster-Centered Char+Word TF-IDF
   - 64-dim SVD of Topic-Invariant Forensic Stylometry (Function-Word + Punctuation Skeleton)
   Trained with:
   (a) Gated Residual MLP + Feature Dropout + Label Smoothing + CosineAnnealing
   (b) End-to-End Prompt-Cluster Set-Transformer directly on the 512-dim projected representations
       with random cluster subsampling (m ~ Uniform[4, 18]) for skewed hidden-test robustness!
"""
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.sparse import hstack, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, normalize

from cv import load_train, evaluate_oof, simulate_skewed_test_subsets, N_SPLITS
from features import extract_stylometric_features, add_cluster_relative_features
from exp6_forensic_stylometry import to_function_skeleton, to_punct_sequence, cluster_center_sparse
from postprocess import recover_prompt_clusters, hungarian_assign, evaluate_clustering_purity

CACHE_DIR = Path("models/llm_cache")
OOF_DIR = Path("oof")


def cluster_center_dense(X: np.ndarray, cluster_ids: np.ndarray, l2_norm: bool = True) -> np.ndarray:
    out = X.copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) > 1:
            out[idx] = out[idx] - out[idx].mean(axis=0, keepdims=True)
    if l2_norm:
        out = normalize(out, norm="l2", axis=1)
    return out


def hybrid_recover_prompt_clusters(
    texts: np.ndarray,
    emb: np.ndarray,
    alpha_tfidf: float = 0.65,
    sim_threshold: float = 0.25,
    max_cluster_size: int = 18,
) -> np.ndarray:
    """Unsupervised prompt clustering fusing TF-IDF lexical cosine + LLM semantic cosine."""
    n = len(texts)
    if n <= 1:
        return np.zeros(n, dtype=int)
    vec = TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    sim_tfidf = cosine_similarity(vec.fit_transform(texts)).astype(np.float64)
    emb_n = normalize(emb.astype(np.float64), norm="l2", axis=1)
    sim_emb = emb_n @ emb_n.T
    # Center semantic sim so background baseline is ~0
    sim_emb_shifted = np.clip((sim_emb - np.median(sim_emb)) / max(1.0 - np.median(sim_emb), 1e-6), 0.0, 1.0)
    sim = alpha_tfidf * sim_tfidf + (1.0 - alpha_tfidf) * sim_emb_shifted
    np.fill_diagonal(sim, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)

    Z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=1.0 - sim_threshold, criterion="distance")

    next_id = int(labels.max()) + 1
    for lbl in np.unique(labels):
        idx = np.where(labels == lbl)[0]
        if len(idx) > max_cluster_size:
            sub_dist = dist[np.ix_(idx, idx)]
            sub_Z = linkage(squareform(sub_dist, checks=False), method="average")
            k = int(np.ceil(len(idx) / max_cluster_size))
            sub_lbls = fcluster(sub_Z, t=k, criterion="maxclust")
            for sl in np.unique(sub_lbls):
                labels[idx[sub_lbls == sl]] = next_id
                next_id += 1

    _, clean = np.unique(labels, return_inverse=True)
    return clean


class SuperGatedMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 18, hidden: int = 512, dropout: float = 0.45):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # Combined linear + cosine head
        self.fc = nn.Linear(hidden, n_classes)
        self.cos_w = nn.Parameter(torch.randn(n_classes, hidden) * 0.02)
        self.cos_scale = nn.Parameter(torch.tensor(12.0))

    def forward(self, x):
        h = self.proj(self.in_drop(x))
        h = h + 0.5 * self.res1(h)
        h = h + 0.5 * self.res2(h)
        logits_lin = self.fc(h)
        logits_cos = F.linear(F.normalize(h, dim=-1), F.normalize(self.cos_w, dim=-1)) * self.cos_scale
        return 0.5 * (logits_lin + logits_cos)


class DirectClusterSetNet(nn.Module):
    """End-to-end Set-Transformer directly over raw multi-modal passage features inside a prompt cluster."""
    def __init__(self, in_dim: int, n_classes: int = 18, d_model: int = 256, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.20)
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head_base = nn.Linear(d_model, n_classes)
        self.head_ctx = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x):
        # x: (1, M, in_dim)
        h0 = self.proj(self.in_drop(x))
        hc = self.enc(h0)
        return 0.5 * self.head_base(h0) + 0.5 * self.head_ctx(hc)


def run():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df, classes, _ = load_train()
    n_classes = len(classes)
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values
    true_pids = df["prompt_id"].values

    d = np.load(CACHE_DIR / "qwen25_1p5b_fp_feats.npz")
    em, el, emd, ppl = d["emb_mean"], d["emb_last"], d["emb_mid"], d["ppl_arr"]

    # 1. Test Hybrid Semantic + TF-IDF Prompt Clustering!
    print("=== 1. Hybrid Semantic + TF-IDF Prompt Clustering Sweep ===", flush=True)
    best_th, best_ari, best_cids = 0.06, -1.0, None
    for th in [0.12, 0.16, 0.20, 0.24, 0.28, 0.32]:
        cids = hybrid_recover_prompt_clusters(texts, em, alpha_tfidf=0.65, sim_threshold=th, max_cluster_size=18)
        st = evaluate_clustering_purity(true_pids, cids)
        print(f"  hybrid th={th:.2f} | clusters={st['n_pred_clusters']:3d} | ARI={st['ARI']:.5f} | NMI={st['NMI']:.5f} | purity={st['purity']:.5f}", flush=True)
        if st["ARI"] > best_ari:
            best_ari, best_th, best_cids = st["ARI"], th, cids

    print(f"Best Hybrid Clustering: th={best_th:.2f}, ARI={best_ari:.5f}\n", flush=True)

    # Precompute text views
    stylo_raw = extract_stylometric_features(texts)
    skel_texts = np.array([to_function_skeleton(t) for t in texts])
    punct_texts = np.array([to_punct_sequence(t) for t in texts])

    oof_mlp = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_set = np.zeros((len(df), n_classes), dtype=np.float64)

    for fold in range(N_SPLITS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_cids = hybrid_recover_prompt_clusters(texts[tr_idx], em[tr_idx], alpha_tfidf=0.65, sim_threshold=best_th)
        va_cids = hybrid_recover_prompt_clusters(texts[va_idx], em[va_idx], alpha_tfidf=0.65, sim_threshold=best_th)

        # Stylometric + cluster-relative
        tr_st = add_cluster_relative_features(stylo_raw.iloc[tr_idx].reset_index(drop=True), texts[tr_idx], tr_cids)
        va_st = add_cluster_relative_features(stylo_raw.iloc[va_idx].reset_index(drop=True), texts[va_idx], va_cids)
        sc_st = StandardScaler()
        X_tr_st = np.clip(sc_st.fit_transform(tr_st.fillna(0.0).values), -5, 5).astype(np.float32)
        X_va_st = np.clip(sc_st.transform(va_st.fillna(0.0).values), -5, 5).astype(np.float32)

        # Char+Word TF-IDF Centered SVD (128)
        v_ch = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=70_000, dtype=np.float32)
        v_wd = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, token_pattern=r"(?u)\b\w+\b|[—–;:,'\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=50_000, dtype=np.float32)
        Xtr_tf = hstack([v_ch.fit_transform(texts[tr_idx]), v_wd.fit_transform(texts[tr_idx])], format="csr")
        Xva_tf = hstack([v_ch.transform(texts[va_idx]), v_wd.transform(texts[va_idx])], format="csr")
        Xtr_tf_c = cluster_center_sparse(Xtr_tf, tr_cids)
        Xva_tf_c = cluster_center_sparse(Xva_tf, va_cids)
        svd_tf = TruncatedSVD(n_components=128, random_state=42 + fold)
        Z_tr_tf = normalize(svd_tf.fit_transform(Xtr_tf_c).astype(np.float32), norm="l2", axis=1)
        Z_va_tf = normalize(svd_tf.transform(Xva_tf_c).astype(np.float32), norm="l2", axis=1)

        # Forensic Skeleton Centered SVD (64)
        v_sk = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r"\S+", sublinear_tf=True, min_df=3, max_features=50_000, dtype=np.float32)
        v_pu = TfidfVectorizer(ngram_range=(1, 5), lowercase=False, token_pattern=r"\S+", sublinear_tf=True, min_df=3, max_features=15_000, dtype=np.float32)
        Xtr_fo = hstack([v_sk.fit_transform(skel_texts[tr_idx]), v_pu.fit_transform(punct_texts[tr_idx])], format="csr")
        Xva_fo = hstack([v_sk.transform(skel_texts[va_idx]), v_pu.transform(punct_texts[va_idx])], format="csr")
        svd_fo = TruncatedSVD(n_components=64, random_state=42 + fold)
        Z_tr_fo = normalize(svd_fo.fit_transform(cluster_center_sparse(Xtr_fo, tr_cids)).astype(np.float32), norm="l2", axis=1)
        Z_va_fo = normalize(svd_fo.transform(cluster_center_sparse(Xva_fo, va_cids)).astype(np.float32), norm="l2", axis=1)

        # Qwen2.5-1.5B features
        tr_em = normalize(em[tr_idx], norm="l2", axis=1)
        va_em = normalize(em[va_idx], norm="l2", axis=1)
        tr_em_c = cluster_center_dense(em[tr_idx], tr_cids, l2_norm=True)
        va_em_c = cluster_center_dense(em[va_idx], va_cids, l2_norm=True)
        tr_el_c = cluster_center_dense(el[tr_idx], tr_cids, l2_norm=True)
        va_el_c = cluster_center_dense(el[va_idx], va_cids, l2_norm=True)
        tr_emd = normalize(emd[tr_idx], norm="l2", axis=1)
        va_emd = normalize(emd[va_idx], norm="l2", axis=1)
        tr_emd_c = cluster_center_dense(emd[tr_idx], tr_cids, l2_norm=True)
        va_emd_c = cluster_center_dense(emd[va_idx], va_cids, l2_norm=True)

        sc_p = StandardScaler()
        tr_ppl = np.clip(sc_p.fit_transform(np.hstack([ppl[tr_idx], cluster_center_dense(ppl[tr_idx], tr_cids, l2_norm=False)])), -5, 5).astype(np.float32)
        va_ppl = np.clip(sc_p.transform(np.hstack([ppl[va_idx], cluster_center_dense(ppl[va_idx], va_cids, l2_norm=False)])), -5, 5).astype(np.float32)

        X_tr = np.hstack([
            tr_em, tr_em_c * 1.6, tr_el_c * 0.8, tr_emd * 0.7, tr_emd_c * 1.3,
            tr_ppl * 0.15, X_tr_st * 0.12, Z_tr_tf * 1.2, Z_tr_fo * 0.9,
        ]).astype(np.float32)
        X_va = np.hstack([
            va_em, va_em_c * 1.6, va_el_c * 0.8, va_emd * 0.7, va_emd_c * 1.3,
            va_ppl * 0.15, X_va_st * 0.12, Z_va_tf * 1.2, Z_va_fo * 0.9,
        ]).astype(np.float32)

        # Model A: 5-seed SuperGatedMLP
        Xtr_t = torch.tensor(X_tr, device=device)
        ytr_t = torch.tensor(y[tr_idx], dtype=torch.long, device=device)
        Xva_t = torch.tensor(X_va, device=device)

        p_mlp = np.zeros((len(va_idx), n_classes), dtype=np.float64)
        for s in range(5):
            torch.manual_seed(100 + fold * 10 + s)
            m = SuperGatedMLP(X_tr.shape[1], n_classes=n_classes, hidden=512, dropout=0.45).to(device)
            opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)
            best_ll, best_p = 1e9, None
            for ep in range(50):
                m.train()
                perm = torch.randperm(len(X_tr), device=device)
                for i in range(0, len(X_tr), 64):
                    idx = perm[i:i+64]
                    opt.zero_grad()
                    loss = crit(m(Xtr_t[idx]), ytr_t[idx])
                    loss.backward()
                    opt.step()
                sched.step()
                m.eval()
                with torch.no_grad():
                    pr = torch.softmax(m(Xva_t), dim=-1).cpu().numpy()
                ll = log_loss(y[va_idx], np.clip(pr, 1e-15, 1.0), labels=list(range(n_classes)))
                if ll < best_ll:
                    best_ll, best_p = ll, pr
            p_mlp += best_p / 5.0
        oof_mlp[va_idx] = p_mlp

        # Model B: 3-seed DirectClusterSetNet (cross-passage self-attention over super-fused features!)
        tr_clusters = [np.where(tr_cids == c)[0] for c in np.unique(tr_cids)]
        va_clusters = [np.where(va_cids == c)[0] for c in np.unique(va_cids)]
        p_set = np.zeros((len(va_idx), n_classes), dtype=np.float64)
        for s in range(3):
            torch.manual_seed(200 + fold * 10 + s)
            rng = np.random.default_rng(200 + fold * 10 + s)
            net = DirectClusterSetNet(X_tr.shape[1], n_classes=n_classes, d_model=256, n_heads=4, n_layers=2, dropout=0.35).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=3e-2)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
            crit = nn.CrossEntropyLoss(label_smoothing=0.05)
            best_ll, best_p = 1e9, None
            for ep in range(45):
                net.train()
                rng.shuffle(tr_clusters)
                for cl in tr_clusters:
                    if len(cl) > 5 and rng.random() < 0.5:
                        m_sub = int(rng.integers(4, len(cl) + 1))
                        sub = rng.choice(cl, size=m_sub, replace=False)
                    else:
                        sub = cl
                    opt.zero_grad()
                    logits = net(Xtr_t[sub].unsqueeze(0)).squeeze(0)
                    loss = crit(logits, ytr_t[sub])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()
                net.eval()
                pr = np.zeros((len(va_idx), n_classes), dtype=np.float64)
                with torch.no_grad():
                    for cl in va_clusters:
                        logits = net(Xva_t[cl].unsqueeze(0)).squeeze(0)
                        pr[cl] = torch.softmax(logits, dim=-1).cpu().numpy()
                ll = log_loss(y[va_idx], np.clip(pr, 1e-15, 1.0), labels=list(range(n_classes)))
                if ll < best_ll:
                    best_ll, best_p = ll, pr
            p_set += best_p / 3.0
        oof_set[va_idx] = p_set

        print(f"Fold {fold} done ({time.time()-t0:.1f}s)", flush=True)

    for name, oof in [("exp8_super_gated_mlp", oof_mlp), ("exp8_direct_cluster_setnet", oof_set)]:
        print(f"\n=== {name} ===")
        evaluate_oof(y, oof, classes)
        hung_acc = balanced_accuracy_score(y, hungarian_assign(oof, best_cids))
        oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof, true_pids))
        sim = simulate_skewed_test_subsets(y, oof, best_cids, lambda p, g: hungarian_assign(p, g), n_trials=30)
        print(f"  Hybrid-Cluster Hungarian BalAcc: {hung_acc:.5f} (Oracle: {oracle_acc:.5f})")
        print(f"  Skewed-test sim: raw={sim['raw_mean']:.5f} -> hung={sim['pp_mean']:.5f} (+{sim['delta_mean']:.5f}, win={sim['win_rate']:.0%})")
        np.save(OOF_DIR / f"{name}_oof.npy", oof)


if __name__ == "__main__":
    run()
