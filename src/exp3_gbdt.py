"""Exp v3: Diverse GBDT Family (LightGBM + CatBoost + XGBoost) on Stylometric,
Cluster-Relative, and Cluster-Centered TF-IDF SVD features (5-fold GroupKFold).

All SVD / scaling / cluster recovery are computed strictly per-fold to guarantee zero leakage.
"""
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import normalize
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

from cv import load_train, evaluate_oof, per_class_recall, simulate_skewed_test_subsets, N_SPLITS
from features import extract_stylometric_features, add_cluster_relative_features
from postprocess import recover_prompt_clusters, hungarian_assign

warnings.filterwarnings("ignore")
OOF_DIR = Path("oof")
OOF_DIR.mkdir(exist_ok=True)


def cluster_center_dense(X: np.ndarray, cluster_ids: np.ndarray) -> np.ndarray:
    out = X.copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) > 1:
            out[idx] = out[idx] - out[idx].mean(axis=0, keepdims=True)
    return out


def build_fold_features(
    stylo_raw: pd.DataFrame,
    texts: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    svd_dim: int = 48,
):
    tr_cids = recover_prompt_clusters(texts[tr_idx], sim_threshold=0.06, max_cluster_size=18)
    va_cids = recover_prompt_clusters(texts[va_idx], sim_threshold=0.06, max_cluster_size=18)

    tr_df = add_cluster_relative_features(stylo_raw.iloc[tr_idx].reset_index(drop=True), texts[tr_idx], tr_cids)
    va_df = add_cluster_relative_features(stylo_raw.iloc[va_idx].reset_index(drop=True), texts[va_idx], va_cids)

    # Char + cased word TF-IDF -> TruncatedSVD -> both raw and cluster-centered SVD
    vec_char = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=60_000)
    vec_word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=False, token_pattern=r"(?u)\b\w+\b|[—–;:,'\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=40_000)

    X_tr_sp = hstack([vec_char.fit_transform(texts[tr_idx]), vec_word.fit_transform(texts[tr_idx])], format="csr")
    X_va_sp = hstack([vec_char.transform(texts[va_idx]), vec_word.transform(texts[va_idx])], format="csr")

    svd = TruncatedSVD(n_components=svd_dim, random_state=42)
    Z_tr = svd.fit_transform(X_tr_sp).astype(np.float32)
    Z_va = svd.transform(X_va_sp).astype(np.float32)

    Z_tr_c = cluster_center_dense(Z_tr, tr_cids)
    Z_va_c = cluster_center_dense(Z_va, va_cids)

    svd_cols = [f"svd_{i}" for i in range(svd_dim)] + [f"svd_c_{i}" for i in range(svd_dim)]
    X_tr = pd.concat([tr_df, pd.DataFrame(np.hstack([Z_tr, Z_tr_c]), columns=svd_cols)], axis=1)
    X_va = pd.concat([va_df, pd.DataFrame(np.hstack([Z_va, Z_va_c]), columns=svd_cols)], axis=1)
    return X_tr.fillna(0.0).astype(np.float32), X_va.fillna(0.0).astype(np.float32)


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

    oof_lgb = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_xgb = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_cat = np.zeros((len(df), n_classes), dtype=np.float64)

    for fold in range(N_SPLITS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        X_tr, X_va = build_fold_features(stylo_raw, texts, tr_idx, va_idx, svd_dim=48)
        y_tr, y_va = y[tr_idx], y[va_idx]

        # 1. LightGBM
        model_lgb = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            n_estimators=1200,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.5,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        model_lgb.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(60, verbose=False)],
        )
        oof_lgb[va_idx] = model_lgb.predict_proba(X_va)

        # 2. XGBoost
        model_xgb = xgb.XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            n_estimators=1200,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=5,
            subsample=0.8,
            colsample_bytree=0.45,
            reg_alpha=1.0,
            reg_lambda=5.0,
            tree_method="hist",
            early_stopping_rounds=60,
            eval_metric="mlogloss",
            random_state=42 + fold,
            n_jobs=-1,
        )
        model_xgb.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        oof_xgb[va_idx] = model_xgb.predict_proba(X_va)

        # 3. CatBoost
        model_cat = CatBoostClassifier(
            loss_function="MultiClass",
            iterations=1500,
            learning_rate=0.05,
            depth=5,
            l2_leaf_reg=6.0,
            random_seed=42 + fold,
            early_stopping_rounds=80,
            verbose=False,
            thread_count=-1,
        )
        model_cat.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
        oof_cat[va_idx] = model_cat.predict_proba(X_va)

        print(f"Fold {fold} done ({time.time() - t0:.1f}s)", flush=True)

    all_cids = recover_prompt_clusters(texts, sim_threshold=0.06, max_cluster_size=18)

    for name, oof in [
        ("LightGBM", oof_lgb),
        ("XGBoost", oof_xgb),
        ("CatBoost", oof_cat),
        ("GBDT Blend (LGB+XGB+CAT)", (oof_lgb + oof_xgb + oof_cat) / 3.0),
    ]:
        print(f"\n=== {name} ===")
        evaluate_oof(y, oof, classes)
        hung_acc = balanced_accuracy_score(y, hungarian_assign(oof, all_cids))
        oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof, true_pids))
        print(f"  Unsupervised Hungarian BalAcc: {hung_acc:.5f} (Oracle: {oracle_acc:.5f})")

    np.save(OOF_DIR / "exp3_lgb_oof.npy", oof_lgb)
    np.save(OOF_DIR / "exp3_xgb_oof.npy", oof_xgb)
    np.save(OOF_DIR / "exp3_cat_oof.npy", oof_cat)


if __name__ == "__main__":
    run_cv()
