"""Shared notebook cell definitions imported by build_v9.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_notebook"))
from build_notebook import CELL_4_FEATURES, CELL_6_MODELS

MULTI_LLM_CLUSTER_ADDON = """

def multi_llm_hybrid_clusters(
    texts: np.ndarray,
    emb_list: list[np.ndarray],
    alpha_tfidf: float = 0.55,
    sim_threshold: float = 0.24,
    max_cluster_size: int = 18,
) -> np.ndarray:
    n = len(texts)
    if n <= 1:
        return np.zeros(n, dtype=int)
    vec = TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    sim_tfidf = cosine_similarity(vec.fit_transform(texts)).astype(np.float64)

    sim_emb_acc = np.zeros((n, n), dtype=np.float64)
    for emb in emb_list:
        en = normalize(emb.astype(np.float64), norm="l2", axis=1)
        s = en @ en.T
        med = np.median(s)
        sim_emb_acc += np.clip((s - med) / max(1.0 - med, 1e-6), 0.0, 1.0)
    sim_emb = sim_emb_acc / max(len(emb_list), 1)

    sim = alpha_tfidf * sim_tfidf + (1.0 - alpha_tfidf) * sim_emb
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
"""

CELL_4_FEATURES_V9 = CELL_4_FEATURES + MULTI_LLM_CLUSTER_ADDON
