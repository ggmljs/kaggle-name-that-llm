"""Exp v6: Topic-Invariant Forensic Stylometry Model.

Classic authorship attribution (Burrows / Koppel) adapted for LLM fingerprinting:
1. Function-Word + Punctuation Skeleton: mask all content words to `_`, keeping only
   the ~200 English function words + exact Unicode punctuation (`—`, ` — `, `“”‘’`, `"'`, `;`, `:`).
   100% topic-invariant -> zero prompt overfitting!
2. Opening & Closing N-grams: separate TF-IDF on first 120 chars and last 120 chars
   (LLMs have strong hook & closing-sentence signatures).
3. Punctuation-Cadence N-grams: sequence of punctuation + sentence-boundary markers.
4. Combined with Cluster-Centered Char/Word TF-IDF + Stylometric/Cluster-Relative features
   and trained with LogisticRegression + MLPClassifier (neural tabular diversity!).
"""
from pathlib import Path
import re
import time
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import balanced_accuracy_score

from cv import load_train, evaluate_oof, simulate_skewed_test_subsets, N_SPLITS
from features import extract_stylometric_features, add_cluster_relative_features
from postprocess import recover_prompt_clusters, hungarian_assign

OOF_DIR = Path("oof")
OOF_DIR.mkdir(exist_ok=True)

FUNCTION_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on",
    "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we",
    "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when", "make",
    "can", "like", "time", "no", "just", "him", "know", "take", "into", "year", "your", "some",
    "could", "them", "see", "other", "than", "then", "now", "only", "come", "its", "over",
    "also", "back", "after", "use", "two", "how", "our", "first", "well", "way", "even", "new",
    "want", "because", "any", "these", "give", "most", "us", "is", "are", "was", "were", "been",
    "being", "has", "had", "does", "did", "doing", "may", "might", "must", "shall", "should",
    "yet", "still", "however", "rather", "instead", "perhaps", "indeed", "almost", "merely",
    "simply", "actually", "though", "although", "while", "whereas", "beneath", "beyond",
    "within", "across", "through", "between", "toward", "towards", "therefore", "thus", "hence",
    "moreover", "furthermore", "meanwhile", "itself", "themselves", "ourselves", "without",
    "never", "always", "every", "each", "both", "few", "more", "many", "much", "such", "own",
    "same", "too", "very", "here", "where", "why", "before", "under", "again", "once", "during",
    "until", "against", "among", "around", "along", "behind", "beside", "above", "below",
    "off", "down", "away", "ever", "nor", "neither", "either", "whether", "less", "least",
}

TOKEN_RE = re.compile(r"[A-Za-z]+| — |—|–|--|\.\.\.|…|[;:,'\"“”‘’!?().]")


def to_function_skeleton(text: str) -> str:
    toks = TOKEN_RE.findall(text)
    out = []
    for t in toks:
        tl = t.lower()
        if t.isalpha():
            out.append(tl if tl in FUNCTION_WORDS else "_")
        else:
            if t == " — ":
                out.append("SPEM")
            elif t == "—":
                out.append("EM")
            elif t in ("“", "”"):
                out.append("CQD")
            elif t in ("‘", "’"):
                out.append("CQS")
            elif t == '"':
                out.append("SQD")
            elif t == "'":
                out.append("SQS")
            else:
                out.append(t)
    return " ".join(out)


def to_punct_sequence(text: str) -> str:
    return " ".join(re.findall(r" — |—|–|[;:,'\"“”‘’!?().]", text))


def cluster_center_sparse(X: csr_matrix, cluster_ids: np.ndarray) -> csr_matrix:
    X_csr = X.tocsr().astype(np.float32)
    unique_cids, inv = np.unique(cluster_ids, return_inverse=True)
    n = X.shape[0]
    counts = np.bincount(inv).astype(np.float32)
    cols = np.arange(n)
    W = csr_matrix((1.0 / counts[inv], (inv, cols)), shape=(len(unique_cids), n), dtype=np.float32)
    means = W @ X_csr
    I = csr_matrix((np.ones(n, dtype=np.float32), (cols, inv)), shape=(n, len(unique_cids)), dtype=np.float32)
    return normalize(X_csr - (I @ means), norm="l2", axis=1)


def run_cv():
    t0 = time.time()
    df, classes, _ = load_train()
    n_classes = len(classes)
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values
    true_pids = df["prompt_id"].values

    print("Building forensic stylometry views...", flush=True)
    skel_texts = np.array([to_function_skeleton(t) for t in texts])
    punct_texts = np.array([to_punct_sequence(t) for t in texts])
    open_texts = np.array([t[:140] for t in texts])
    close_texts = np.array([t[-140:] for t in texts])
    stylo_raw = extract_stylometric_features(texts)

    oof_lr = np.zeros((len(df), n_classes), dtype=np.float64)
    oof_mlp = np.zeros((len(df), n_classes), dtype=np.float64)

    for fold in range(N_SPLITS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_cids = recover_prompt_clusters(texts[tr_idx], sim_threshold=0.06, max_cluster_size=18)
        va_cids = recover_prompt_clusters(texts[va_idx], sim_threshold=0.06, max_cluster_size=18)

        tr_st = add_cluster_relative_features(stylo_raw.iloc[tr_idx].reset_index(drop=True), texts[tr_idx], tr_cids)
        va_st = add_cluster_relative_features(stylo_raw.iloc[va_idx].reset_index(drop=True), texts[va_idx], va_cids)

        sc = StandardScaler()
        X_tr_st = np.clip(sc.fit_transform(tr_st.fillna(0.0).values), -5, 5)
        X_va_st = np.clip(sc.transform(va_st.fillna(0.0).values), -5, 5)

        views = [
            (skel_texts, TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r"\S+", sublinear_tf=True, min_df=3, max_features=70_000, dtype=np.float32)),
            (punct_texts, TfidfVectorizer(ngram_range=(1, 5), lowercase=False, token_pattern=r"\S+", sublinear_tf=True, min_df=3, max_features=20_000, dtype=np.float32)),
            (open_texts, TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=35_000, dtype=np.float32)),
            (close_texts, TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=35_000, dtype=np.float32)),
        ]

        tr_blocks, va_blocks = [], []
        for arr, vec in views:
            Xtr = vec.fit_transform(arr[tr_idx])
            Xva = vec.transform(arr[va_idx])
            tr_blocks.append(Xtr)
            va_blocks.append(Xva)
            tr_blocks.append(cluster_center_sparse(Xtr, tr_cids))
            va_blocks.append(cluster_center_sparse(Xva, va_cids))

        X_tr = hstack(tr_blocks + [csr_matrix(X_tr_st * 0.10)], format="csr")
        X_va = hstack(va_blocks + [csr_matrix(X_va_st * 0.10)], format="csr")

        lr = LogisticRegression(C=2.5, max_iter=600, tol=1e-3, random_state=42 + fold)
        lr.fit(X_tr, y[tr_idx])
        oof_lr[va_idx] = lr.predict_proba(X_va)

        # Diverse MLP on SVD(forensic views) + Stylo
        svd = TruncatedSVD(n_components=128, random_state=42 + fold)
        Z_tr = svd.fit_transform(hstack(tr_blocks, format="csr"))
        Z_va = svd.transform(hstack(va_blocks, format="csr"))
        sc2 = StandardScaler()
        M_tr = sc2.fit_transform(np.hstack([Z_tr, X_tr_st]))
        M_va = sc2.transform(np.hstack([Z_va, X_va_st]))
        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128),
            alpha=1.5,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            random_state=42 + fold,
        )
        mlp.fit(M_tr, y[tr_idx])
        oof_mlp[va_idx] = mlp.predict_proba(M_va)

        print(f"Fold {fold} done ({time.time() - t0:.1f}s)", flush=True)

    all_cids = recover_prompt_clusters(texts, sim_threshold=0.06, max_cluster_size=18)
    for name, oof in [("Forensic Stylometry LR", oof_lr), ("Forensic Stylometry MLP", oof_mlp)]:
        print(f"\n=== {name} ===")
        evaluate_oof(y, oof, classes)
        hung_acc = balanced_accuracy_score(y, hungarian_assign(oof, all_cids))
        oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof, true_pids))
        print(f"  Unsupervised Hungarian BalAcc: {hung_acc:.5f} (Oracle: {oracle_acc:.5f})")

    np.save(OOF_DIR / "exp6_forensic_lr_oof.npy", oof_lr)
    np.save(OOF_DIR / "exp6_forensic_mlp_oof.npy", oof_mlp)


if __name__ == "__main__":
    run_cv()
