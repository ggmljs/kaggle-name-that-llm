"""Exp v2: Cluster-Centered TF-IDF + Multi-Granularity Raw TF-IDF + Stylometric & Cluster-Relative Features.

Core Grandmaster Insight:
In raw TF-IDF, topic words shared across all models answering the same prompt dominate variance
and cause overfitting to training prompts. By recovering prompt clusters (unsupervised, ARI=0.988)
and subtracting each cluster's mean TF-IDF vector:
    X_centered[i] = X[i] - mean(X[cluster(i)])
topic words cancel out, isolating pure model-specific stylistic/lexical deviations!
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import balanced_accuracy_score

from cv import load_train, evaluate_oof, per_class_recall, simulate_skewed_test_subsets, N_SPLITS
from features import extract_stylometric_features, add_cluster_relative_features
from postprocess import recover_prompt_clusters, hungarian_assign

OOF_DIR = Path("oof")
OOF_DIR.mkdir(exist_ok=True)


def cluster_center_sparse(X: csr_matrix, cluster_ids: np.ndarray) -> csr_matrix:
    """Subtract cluster mean vector from each row (in-cluster topic removal) and L2-normalize."""
    X_csc = X.tocsr().astype(np.float32)
    # Build cluster-averaging indicator matrix M of shape (n, n_clusters)
    unique_cids, inv = np.unique(cluster_ids, return_inverse=True)
    n = X.shape[0]
    counts = np.bincount(inv).astype(np.float32)
    # Compute cluster means via sparse matrix multiply: (n_clusters, n) @ (n, d)
    rows = inv
    cols = np.arange(n)
    vals = 1.0 / counts[inv]
    W = csr_matrix((vals, (rows, cols)), shape=(len(unique_cids), n), dtype=np.float32)
    means = W @ X_csc  # (n_clusters, d)
    # Subtract corresponding cluster mean from each row
    # Note: for n=2700, dense subtraction on SVD or sparse-aware subtraction:
    # Expand means back to rows via indicator matrix I (n, n_clusters)
    I = csr_matrix((np.ones(n, dtype=np.float32), (cols, inv)), shape=(n, len(unique_cids)), dtype=np.float32)
    centered = X_csc - (I @ means)
    return normalize(centered, norm="l2", axis=1)


def run_cv():
    t0 = time.time()
    df, classes, _ = load_train()
    n_classes = len(classes)
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values
    true_pids = df["prompt_id"].values

    print("Extracting stylometric features...", flush=True)
    stylo_raw = extract_stylometric_features(texts)

    # IMPORTANT: Recover prompt clusters STRICTLY per-fold on validation (and per-fold on train)
    # to guarantee zero transductive leakage between train and val!
    oof_lr_c = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_lr_raw_stylo = np.zeros((len(df), n_classes), dtype=np.float64)

    for fold in range(N_SPLITS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        # Recover clusters independently on train fold and val fold
        tr_cids = recover_prompt_clusters(texts[tr_idx], sim_threshold=0.06, max_cluster_size=18)
        va_cids = recover_prompt_clusters(texts[va_idx], sim_threshold=0.06, max_cluster_size=18)

        # Stylometric + cluster-relative features (strictly within fold!)
        tr_stylo = add_cluster_relative_features(stylo_raw.iloc[tr_idx].reset_index(drop=True), texts[tr_idx], tr_cids)
        va_stylo = add_cluster_relative_features(stylo_raw.iloc[va_idx].reset_index(drop=True), texts[va_idx], va_cids)

        scaler = StandardScaler()
        X_tr_stylo = np.clip(scaler.fit_transform(tr_stylo.fillna(0.0).values), -5.0, 5.0)
        X_va_stylo = np.clip(scaler.transform(va_stylo.fillna(0.0).values), -5.0, 5.0)
        # Scale dense block to have balanced norm with TF-IDF blocks
        stylo_scale = 0.08
        X_tr_stylo_sp = csr_matrix(X_tr_stylo * stylo_scale)
        X_va_stylo_sp = csr_matrix(X_va_stylo * stylo_scale)

        # Multi-granularity TF-IDF
        vecs = [
            TfidfVectorizer(analyzer="char", ngram_range=(1, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=90_000, dtype=np.float32),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 6), lowercase=False, sublinear_tf=True, min_df=3, max_features=70_000, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 3), lowercase=False, token_pattern=r"(?u)\b\w+\b|[—–;:,'\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=60_000, dtype=np.float32),
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2, max_features=45_000, dtype=np.float32),
        ]

        tr_raw_blocks, va_raw_blocks = [], []
        tr_ctr_blocks, va_ctr_blocks = [], []
        for vec in vecs:
            Xtr = vec.fit_transform(texts[tr_idx])
            Xva = vec.transform(texts[va_idx])
            tr_raw_blocks.append(Xtr)
            va_raw_blocks.append(Xva)
            tr_ctr_blocks.append(cluster_center_sparse(Xtr, tr_cids))
            va_ctr_blocks.append(cluster_center_sparse(Xva, va_cids))

        # Model A: Raw TF-IDF + Stylometric + Cluster-Relative
        X_tr_A = hstack(tr_raw_blocks + [X_tr_stylo_sp], format="csr")
        X_va_A = hstack(va_raw_blocks + [X_va_stylo_sp], format="csr")
        lr_A = LogisticRegression(C=3.0, max_iter=500, tol=1e-3, random_state=42 + fold)
        lr_A.fit(X_tr_A, y[tr_idx])
        oof_lr_raw_stylo[va_idx] = lr_A.predict_proba(X_va_A)

        # Model B: Cluster-Centered TF-IDF + Raw TF-IDF + Stylometric + Cluster-Relative
        X_tr_B = hstack(tr_raw_blocks + tr_ctr_blocks + [X_tr_stylo_sp], format="csr")
        X_va_B = hstack(va_raw_blocks + va_ctr_blocks + [X_va_stylo_sp], format="csr")
        lr_B = LogisticRegression(C=2.0, max_iter=500, tol=1e-3, random_state=42 + fold)
        lr_B.fit(X_tr_B, y[tr_idx])
        oof_lr_c[va_idx] = lr_B.predict_proba(X_va_B)

        print(f"Fold {fold} done ({time.time() - t0:.1f}s)", flush=True)

    # Evaluate both models (raw & unsupervised Hungarian)
    all_cids = recover_prompt_clusters(texts, sim_threshold=0.06, max_cluster_size=18)

    for name, oof in [("Raw TF-IDF + Stylo + ClRel", oof_lr_raw_stylo), ("Centered + Raw TF-IDF + Stylo + ClRel", oof_lr_c)]:
        print(f"\n=== {name} ===")
        evaluate_oof(y, oof, classes)
        hung_acc = balanced_accuracy_score(y, hungarian_assign(oof, all_cids))
        oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof, true_pids))
        sim = simulate_skewed_test_subsets(y, oof, all_cids, lambda p, g: hungarian_assign(p, g), n_trials=30)
        print(f"  Unsupervised Hungarian BalAcc: {hung_acc:.5f} (Oracle: {oracle_acc:.5f})")
        print(f"  Skewed-test sim: raw={sim['raw_mean']:.5f} -> hung={sim['pp_mean']:.5f} (+{sim['delta_mean']:.5f}, win={sim['win_rate']:.0%})")

    np.save(OOF_DIR / "exp2_raw_stylo_oof.npy", oof_lr_raw_stylo)
    np.save(OOF_DIR / "exp2_centered_stylo_oof.npy", oof_lr_c)

    print("\n=== Per-class recall (Centered + Raw + Stylo, AFTER Hungarian) ===")
    print(per_class_recall(y, hungarian_assign(oof_lr_c, all_cids), classes).round(4).to_string())


if __name__ == "__main__":
    run_cv()
