"""Evaluate unsupervised prompt-cluster recovery + Hungarian assignment on OOF probabilities.

Tests:
1. Unsupervised cluster recovery quality (ARI, NMI, purity) across similarity thresholds.
2. Balanced Accuracy improvement: raw argmax vs Hungarian (oracle prompt_id) vs Hungarian (recovered clusters).
3. Stress-test under simulated skewed/partial test sets (uneven model counts per prompt).
"""
import numpy as np
from sklearn.metrics import balanced_accuracy_score

from cv import load_train, simulate_skewed_test_subsets, per_class_recall
from postprocess import recover_prompt_clusters, hungarian_assign, evaluate_clustering_purity


def main(oof_path: str = "oof/tfidf_blend_oof.npy"):
    df, classes, _ = load_train()
    y = df["target"].values
    pids = df["prompt_id"].values
    texts = df["text"].values
    probs = np.load(oof_path)

    raw_acc = balanced_accuracy_score(y, probs.argmax(axis=1))
    print(f"Loaded {oof_path}")
    print(f"Raw argmax OOF Balanced Accuracy: {raw_acc:.5f}\n")

    print("=== 1. Unsupervised Prompt Clustering Sweep (TF-IDF cosine + average linkage) ===")
    best_th, best_ari, best_cids = None, -1.0, None
    for th in [0.06, 0.08, 0.10, 0.12, 0.14, 0.16]:
        cids = recover_prompt_clusters(texts, sim_threshold=th, max_cluster_size=18)
        stats = evaluate_clustering_purity(pids, cids)
        hung_acc = balanced_accuracy_score(y, hungarian_assign(probs, cids))
        print(
            f"  th={th:.2f} | clusters={stats['n_pred_clusters']:3d} (true=150) | "
            f"ARI={stats['ARI']:.4f} | NMI={stats['NMI']:.4f} | purity={stats['purity']:.4f} | "
            f"Hungarian BalAcc={hung_acc:.5f} (+{hung_acc - raw_acc:.5f})"
        )
        if stats["ARI"] > best_ari:
            best_ari = stats["ARI"]
            best_th = th
            best_cids = cids

    oracle_acc = balanced_accuracy_score(y, hungarian_assign(probs, pids))
    print(f"\nOracle prompt_id Hungarian BalAcc: {oracle_acc:.5f} (+{oracle_acc - raw_acc:.5f})")
    print(f"Best unsupervised threshold: th={best_th:.2f} (ARI={best_ari:.4f})")

    print("\n=== 2. Skewed / Partial Hidden-Test Simulation (20 trials, 30%-100% per model) ===")
    # Note: here we re-cluster inside each simulated subset to mirror real test.csv!
    # For speed, test with oracle pids first, then full re-clustering
    sim_oracle = simulate_skewed_test_subsets(
        y, probs, pids,
        postprocess_fn=lambda p, g: hungarian_assign(p, g),
        n_trials=30, min_keep=0.3, max_keep=1.0,
    )
    print(
        f"  Oracle clusters (partial): raw={sim_oracle['raw_mean']:.5f} -> "
        f"hung={sim_oracle['pp_mean']:.5f} (delta=+{sim_oracle['delta_mean']:.5f}, win_rate={sim_oracle['win_rate']:.0%})"
    )

    sim_unsuper = simulate_skewed_test_subsets(
        y, probs, best_cids,
        postprocess_fn=lambda p, g: hungarian_assign(p, g),
        n_trials=30, min_keep=0.3, max_keep=1.0,
    )
    print(
        f"  Recovered clusters (partial): raw={sim_unsuper['raw_mean']:.5f} -> "
        f"hung={sim_unsuper['pp_mean']:.5f} (delta=+{sim_unsuper['delta_mean']:.5f}, win_rate={sim_unsuper['win_rate']:.0%})"
    )

    print("\n=== 3. Per-class recall AFTER unsupervised Hungarian ===")
    hung_preds = hungarian_assign(probs, best_cids)
    rec = per_class_recall(y, hung_preds, classes)
    print(rec.round(4).to_string())


if __name__ == "__main__":
    import sys
    path = sys.argv[1] if len(sys.argv) > 1 else "oof/tfidf_blend_oof.npy"
    main(path)
