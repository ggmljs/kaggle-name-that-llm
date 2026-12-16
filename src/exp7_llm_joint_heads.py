"""Exp v7: Joint Multi-Head Models on Cached Causal LLM Fingerprints + Stylometric/Cluster-Relative Features.

Trains 3 diverse classifiers on top of cached LLM representations + stylometric/cluster-relative features:
1. Joint LogisticRegression (tuned C=4.0) on [Cluster-Centered LLM hidden states + PPL + Stylo + ClRel]
2. Joint PyTorch Residual MLP (Dropout + Label Smoothing + Cosine LR) on [Cluster-Centered LLM + PPL + Stylo]
3. PPL-Boosted CatBoost on [Stylo + ClRel + LLM PPL (raw & centered) + SVD(LLM centered hidden states)]

Automatically fuses ALL available cached LLM `.npz` files in `models/llm_cache/`!
"""
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler, normalize
from catboost import CatBoostClassifier

from cv import load_train, evaluate_oof, simulate_skewed_test_subsets, N_SPLITS
from features import extract_stylometric_features, add_cluster_relative_features
from postprocess import recover_prompt_clusters, hungarian_assign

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


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 18, hidden: int = 512, dropout: float = 0.45):
        super().__init__()
        self.in_block = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden, n_classes)

    def forward(self, x):
        h = self.in_block(x)
        h = h + self.res_block(h)
        return self.head(h)


def train_mlp_fold(X_tr, y_tr, X_va, y_va, n_classes=18, epochs=45, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Xtr_t = torch.tensor(X_tr, dtype=torch.float32, device=device)
    ytr_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    Xva_t = torch.tensor(X_va, dtype=torch.float32, device=device)

    model = ResidualMLP(X_tr.shape[1], n_classes=n_classes, hidden=512, dropout=0.45).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=3e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    n = len(X_tr)
    bs = 64
    best_ll = 1e9
    best_probs = None

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            logits = model(Xtr_t[idx])
            loss = crit(logits, ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(Xva_t), dim=-1).cpu().numpy()
        ll = log_loss(y_va, np.clip(probs, 1e-15, 1.0), labels=list(range(n_classes)))
        if ll < best_ll:
            best_ll = ll
            best_probs = probs

    return best_probs


def run_cv(tags: list[str] | None = None):
    t0 = time.time()
    df, classes, _ = load_train()
    n_classes = len(classes)
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values
    true_pids = df["prompt_id"].values

    if tags is None:
        cache_files = sorted(CACHE_DIR.glob("*_feats.npz"))
    else:
        cache_files = [CACHE_DIR / f"{t}_feats.npz" for t in tags if (CACHE_DIR / f"{t}_feats.npz").exists()]

    tag_str = "_".join(f.stem.replace("_feats", "") for f in cache_files)
    print(f"Fusing {len(cache_files)} cached LLM feature sets: {[f.stem for f in cache_files]}", flush=True)
    caches = [np.load(f) for f in cache_files]

    stylo_raw = extract_stylometric_features(texts)

    oof_lr = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_mlp = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_cat = np.zeros((len(df), n_classes), dtype=np.float64)

    for fold in range(N_SPLITS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_cids = recover_prompt_clusters(texts[tr_idx], sim_threshold=0.06, max_cluster_size=18)
        va_cids = recover_prompt_clusters(texts[va_idx], sim_threshold=0.06, max_cluster_size=18)

        tr_st = add_cluster_relative_features(stylo_raw.iloc[tr_idx].reset_index(drop=True), texts[tr_idx], tr_cids)
        va_st = add_cluster_relative_features(stylo_raw.iloc[va_idx].reset_index(drop=True), texts[va_idx], va_cids)

        sc_st = StandardScaler()
        X_tr_st = np.clip(sc_st.fit_transform(tr_st.fillna(0.0).values), -5, 5).astype(np.float32)
        X_va_st = np.clip(sc_st.transform(va_st.fillna(0.0).values), -5, 5).astype(np.float32)

        tr_lin_parts = [X_tr_st * 0.12]
        va_lin_parts = [X_va_st * 0.12]
        tr_cat_parts = [tr_st.fillna(0.0).values.astype(np.float32)]
        va_cat_parts = [va_st.fillna(0.0).values.astype(np.float32)]

        for d in caches:
            em, el, emd, ppl = d["emb_mean"], d["emb_last"], d["emb_mid"], d["ppl_arr"]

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

            tr_ppl_raw = np.hstack([ppl[tr_idx], cluster_center_dense(ppl[tr_idx], tr_cids, l2_norm=False)])
            va_ppl_raw = np.hstack([ppl[va_idx], cluster_center_dense(ppl[va_idx], va_cids, l2_norm=False)])
            sc_p = StandardScaler()
            tr_ppl = np.clip(sc_p.fit_transform(tr_ppl_raw), -5, 5).astype(np.float32)
            va_ppl = np.clip(sc_p.transform(va_ppl_raw), -5, 5).astype(np.float32)

            tr_lin_parts.extend([tr_em, tr_em_c * 1.6, tr_el_c * 0.8, tr_emd * 0.7, tr_emd_c * 1.3, tr_ppl * 0.15])
            va_lin_parts.extend([va_em, va_em_c * 1.6, va_el_c * 0.8, va_emd * 0.7, va_emd_c * 1.3, va_ppl * 0.15])

            # Compact SVD of cluster-centered LLM hidden states for CatBoost
            svd = TruncatedSVD(n_components=48, random_state=42 + fold)
            tr_svd = svd.fit_transform(np.hstack([tr_em_c, tr_emd_c])).astype(np.float32)
            va_svd = svd.transform(np.hstack([va_em_c, va_emd_c])).astype(np.float32)
            tr_cat_parts.extend([tr_ppl_raw.astype(np.float32), tr_svd])
            va_cat_parts.extend([va_ppl_raw.astype(np.float32), va_svd])

        X_tr_lin = np.hstack(tr_lin_parts)
        X_va_lin = np.hstack(va_lin_parts)

        # 1. Joint LogisticRegression (C=3.0)
        lr = LogisticRegression(C=3.0, max_iter=1000, tol=1e-3, random_state=42 + fold)
        lr.fit(X_tr_lin, y[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X_va_lin)

        # 2. Joint Residual MLP (3-seed bagged for stability)
        mlp_p = np.zeros((len(va_idx), n_classes), dtype=np.float64)
        for s in range(3):
            mlp_p += train_mlp_fold(X_tr_lin, y[tr_idx], X_va_lin, y[va_idx], n_classes=n_classes, epochs=45, seed=42 + fold * 10 + s) / 3.0
        oof_mlp[va_idx] = mlp_p

        # 3. PPL+SVD-Boosted CatBoost
        X_tr_cat = np.hstack(tr_cat_parts)
        X_va_cat = np.hstack(va_cat_parts)
        cat = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=1800,
            learning_rate=0.05,
            depth=5,
            l2_leaf_reg=6.0,
            random_seed=42 + fold,
            early_stopping_rounds=80,
            verbose=False,
            thread_count=-1,
        )
        cat.fit(X_tr_cat, y[tr_idx], eval_set=(X_va_cat, y[va_idx]), use_best_model=True)
        oof_cat[va_idx] = cat.predict_proba(X_va_cat)

        print(f"Fold {fold} done ({time.time() - t0:.1f}s)", flush=True)

    all_cids = recover_prompt_clusters(texts, sim_threshold=0.06, max_cluster_size=18)
    prefix = f"exp7_{len(cache_files)}llm"
    for name, oof in [
        (f"{prefix}_joint_lr", oof_lr),
        (f"{prefix}_joint_mlp", oof_mlp),
        (f"{prefix}_joint_cat", oof_cat),
    ]:
        print(f"\n=== {name} ===")
        evaluate_oof(y, oof, classes)
        hung_acc = balanced_accuracy_score(y, hungarian_assign(oof, all_cids))
        oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof, true_pids))
        sim = simulate_skewed_test_subsets(y, oof, all_cids, lambda p, g: hungarian_assign(p, g), n_trials=30)
        print(f"  Unsupervised Hungarian BalAcc: {hung_acc:.5f} (Oracle: {oracle_acc:.5f})")
        print(f"  Skewed-test sim: raw={sim['raw_mean']:.5f} -> hung={sim['pp_mean']:.5f} (+{sim['delta_mean']:.5f}, win={sim['win_rate']:.0%})")
        np.save(OOF_DIR / f"{name}_oof.npy", oof)


if __name__ == "__main__":
    run_cv()
