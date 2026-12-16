"""Prompt-cluster recovery (unsupervised) and constrained assignment post-processing.

Key competition structure:
- Each prompt generates at most 1 response per candidate model (max cluster size <= 18).
- In test.csv, `prompt_id` is hidden, but passages answering the same prompt share strong
  lexical/semantic overlap (99.6%+ 1-NN accuracy with word TF-IDF alone).
- Given recovered prompt clusters, we can solve Linear Sum Assignment (Hungarian algorithm)
  on -log(P(model | text)) within each cluster so each passage gets a unique model!
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def recover_prompt_clusters(
    texts: np.ndarray,
    sim_threshold: float = 0.11,
    max_cluster_size: int = 18,
) -> np.ndarray:
    """Unsupervised recovery of prompt clusters from raw texts using TF-IDF cosine +
    average-linkage agglomerative clustering, with a post-split safeguard for clusters > max_cluster_size.
    """
    n = len(texts)
    if n <= 1:
        return np.zeros(n, dtype=int)

    vec = TfidfVectorizer(
        max_features=20000,
        stop_words="english",
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    X = vec.fit_transform(texts)
    sim = cosine_similarity(X).astype(np.float64)
    np.fill_diagonal(sim, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)

    condensed = squareform(dist, checks=False)
    Z = linkage(condensed, method="average")
    labels = fcluster(Z, t=1.0 - sim_threshold, criterion="distance")

    # Safeguard: if any cluster exceeds max_cluster_size, split it recursively using higher threshold
    next_id = int(labels.max()) + 1
    unique_labels = np.unique(labels)
    for lbl in unique_labels:
        idx = np.where(labels == lbl)[0]
        if len(idx) > max_cluster_size:
            sub_dist = dist[np.ix_(idx, idx)]
            sub_Z = linkage(squareform(sub_dist, checks=False), method="average")
            k = int(np.ceil(len(idx) / max_cluster_size))
            sub_lbls = fcluster(sub_Z, t=k, criterion="maxclust")
            for sl in np.unique(sub_lbls):
                labels[idx[sub_lbls == sl]] = next_id
                next_id += 1

    # Re-index cleanly 0..M-1
    _, clean_labels = np.unique(labels, return_inverse=True)
    return clean_labels


def hungarian_assign(
    probs: np.ndarray,
    cluster_ids: np.ndarray,
    temperature: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """Apply Linear Sum Assignment (Hungarian algorithm) within each prompt cluster.

    Maximizes sum_i log(P(y_i | x_i)^temperature) subject to each model appearing at most once
    per prompt cluster. If a cluster has size > n_classes (rare clustering error), falls back
    to greedy assignment for overflow rows.
    """
    n, n_classes = probs.shape
    log_p = np.log(np.clip(probs, eps, 1.0)) * temperature
    preds = np.empty(n, dtype=int)

    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) == 1:
            preds[idx[0]] = int(log_p[idx[0]].argmax())
        elif len(idx) <= n_classes:
            cost = -log_p[idx]  # shape (m, n_classes)
            row_ind, col_ind = linear_sum_assignment(cost)
            preds[idx[row_ind]] = col_ind
        else:
            # Overflow safeguard: assign top-confidence rows via Hungarian, rest argmax
            sub_lp = log_p[idx]
            order = np.argsort(-sub_lp.max(axis=1))
            core = idx[order[:n_classes]]
            overflow = idx[order[n_classes:]]
            row_ind, col_ind = linear_sum_assignment(-log_p[core])
            preds[core[row_ind]] = col_ind
            preds[overflow] = log_p[overflow].argmax(axis=1)

    return preds


def evaluate_clustering_purity(true_pids: np.ndarray, pred_cids: np.ndarray) -> dict:
    """Measure clustering quality against ground-truth prompt_ids."""
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    ari = adjusted_rand_score(true_pids, pred_cids)
    nmi = normalized_mutual_info_score(true_pids, pred_cids)
    n_true = len(np.unique(true_pids))
    n_pred = len(np.unique(pred_cids))

    # Exact cluster match rate (fraction of samples in a 1-to-1 pure cluster)
    pure_samples = 0
    for cid in np.unique(pred_cids):
        idx = np.where(pred_cids == cid)[0]
        if len(np.unique(true_pids[idx])) == 1:
            pure_samples += len(idx)
    purity = pure_samples / len(true_pids)
    return {
        "ARI": float(ari),
        "NMI": float(nmi),
        "purity": float(purity),
        "n_true_clusters": int(n_true),
        "n_pred_clusters": int(n_pred),
    }
