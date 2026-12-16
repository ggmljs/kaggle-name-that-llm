"""Baseline v1: Multi-granularity Char + Word TF-IDF + Logistic Regression (5-fold GroupKFold).

Preserves exact casing and Unicode punctuation (em-dashes, curly vs straight quotes, etc.),
which EDA revealed as strong model fingerprints.
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import LinearSVC

from cv import load_train, evaluate_oof, per_class_recall, N_SPLITS

OOF_DIR = Path("oof")
OOF_DIR.mkdir(exist_ok=True)


def build_vectorizers():
    return [
        (
            "char_2_5",
            TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 5),
                lowercase=False,
                sublinear_tf=True,
                min_df=3,
                max_features=80_000,
                dtype=np.float32,
            ),
        ),
        (
            "word_cased_1_3",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                lowercase=False,
                token_pattern=r"(?u)\b\w+\b|[—–;:,'\"“”‘’!?()]",
                sublinear_tf=True,
                min_df=2,
                max_features=50_000,
                dtype=np.float32,
            ),
        ),
        (
            "word_lower_1_2",
            TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                lowercase=True,
                sublinear_tf=True,
                min_df=2,
                max_features=40_000,
                dtype=np.float32,
            ),
        ),
    ]


def run_cv():
    t0 = time.time()
    df, classes, label2id = load_train()
    n_classes = len(classes)
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values

    oof_lr = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_svc = np.zeros((len(df), n_classes), dtype=np.float64)

    for fold in range(N_SPLITS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        vecs = build_vectorizers()
        X_tr_parts, X_va_parts = [], []
        for _, vec in vecs:
            X_tr_parts.append(vec.fit_transform(texts[tr_idx]))
            X_va_parts.append(vec.transform(texts[va_idx]))

        X_tr = hstack(X_tr_parts, format="csr")
        X_va = hstack(X_va_parts, format="csr")

        # Model 1: Logistic Regression (C=5.0, fast tol)
        lr = LogisticRegression(C=5.0, max_iter=500, tol=1e-3, random_state=42 + fold)
        lr.fit(X_tr, y[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X_va)

        # Model 2: Calibrated LinearSVC (Platt/sigmoid calibration)
        svc = CalibratedClassifierCV(
            LinearSVC(C=0.5, dual="auto", random_state=42 + fold),
            method="sigmoid",
            cv=3,
        )
        svc.fit(X_tr, y[tr_idx])
        oof_svc[va_idx] = svc.predict_proba(X_va)

        print(f"Fold {fold} done ({time.time() - t0:.1f}s)", flush=True)

    print("\n=== TF-IDF LogisticRegression ===")
    evaluate_oof(y, oof_lr, classes)

    print("\n=== TF-IDF Calibrated LinearSVC ===")
    evaluate_oof(y, oof_svc, classes)

    oof_blend = 0.5 * oof_lr + 0.5 * oof_svc
    print("\n=== TF-IDF Blend (0.5 LR + 0.5 SVC) ===")
    evaluate_oof(y, oof_blend, classes)

    print("\n=== Per-class recall (Blend) ===")
    rec = per_class_recall(y, oof_blend.argmax(axis=1), classes)
    print(rec.round(4).to_string())

    np.save(OOF_DIR / "tfidf_lr_oof.npy", oof_lr)
    np.save(OOF_DIR / "tfidf_svc_oof.npy", oof_svc)
    np.save(OOF_DIR / "tfidf_blend_oof.npy", oof_blend)


if __name__ == "__main__":
    run_cv()
