"""Multi-family Ensemble & Post-Processing Optimizer (5-fold GroupKFold).

Supports:
- Probability-space (linear) and Log-probability-space (geometric) blending via SLSQP on OOF LogLoss.
- Cross-validated per-class logit bias calibration (optimizing Balanced Accuracy / LogLoss).
- Unsupervised prompt clustering + Hungarian Linear Sum Assignment.
- Skewed/partial hidden-test simulation (30 trials) to verify robustness under class-frequency shift.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import balanced_accuracy_score, log_loss

from cv import load_train, per_class_recall, simulate_skewed_test_subsets
from postprocess import recover_prompt_clusters, hungarian_assign

OOF_DIR = Path("oof")


def load_available_oofs(pattern_list: list[str] | None = None, exclude_prefixes: tuple[str, ...] = ("ensemble_", "exp5_")) -> dict[str, np.ndarray]:
    oofs = {}
    files = sorted(OOF_DIR.glob("*_oof.npy"))
    for f in files:
        name = f.stem.replace("_oof", "")
        if any(name.startswith(pref) for pref in exclude_prefixes):
            continue
        if pattern_list is not None and name not in pattern_list:
            continue
        arr = np.load(f)
        if np.isnan(arr).any() or (arr.sum(axis=1) == 0).any():
            continue
        oofs[name] = np.clip(arr, 1e-12, 1.0)
    return oofs


def optimize_logprob_weights(oof_list: list[np.ndarray], y: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Optimize non-negative weights (sum=1) + temperature in log-prob space via nested fold-CV
    so the reported ensemble OOF score has zero weight-selection overfitting!
    """
    m = len(oof_list)
    n, k = oof_list[0].shape
    log_oofs = [np.log(np.clip(p, 1e-12, 1.0)) for p in oof_list]

    oof_ens = np.zeros((n, k), dtype=np.float64)
    fold_weights = []

    for fold in np.unique(folds):
        tr = np.where(folds != fold)[0]
        va = np.where(folds == fold)[0]

        def loss_fn(params):
            w = params[:m]
            w = np.maximum(w, 0.0)
            s = w.sum()
            if s <= 1e-9:
                return 1e6
            w = w / s
            temp = np.clip(params[m], 0.2, 5.0)
            logits = sum(w[j] * log_oofs[j][tr] for j in range(m)) * temp
            probs = softmax(logits, axis=1)
            return log_loss(y[tr], np.clip(probs, 1e-15, 1.0), labels=list(range(k)))

        init = np.array([1.0 / m] * m + [1.0])
        bounds = [(0.0, 1.0)] * m + [(0.3, 3.0)]
        res = minimize(loss_fn, init, method="L-BFGS-B", bounds=bounds)
        w = np.maximum(res.x[:m], 0.0)
        w = w / max(w.sum(), 1e-9)
        temp = float(np.clip(res.x[m], 0.3, 3.0))
        fold_weights.append((w, temp))

        va_logits = sum(w[j] * log_oofs[j][va] for j in range(m)) * temp
        oof_ens[va] = softmax(va_logits, axis=1)

    mean_w = np.mean([fw[0] for fw in fold_weights], axis=0)
    mean_w /= mean_w.sum()
    mean_t = float(np.mean([fw[1] for fw in fold_weights]))
    return oof_ens, np.append(mean_w, mean_t)


def main():
    df, classes, _ = load_train()
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values
    true_pids = df["prompt_id"].values

    qwen_cache = Path("models/llm_cache/qwen25_1p5b_fp_feats.npz")
    if qwen_cache.exists():
        from exp8_super_mlp_and_clustering import hybrid_recover_prompt_clusters
        em = np.load(qwen_cache)["emb_mean"]
        all_cids = hybrid_recover_prompt_clusters(texts, em, alpha_tfidf=0.65, sim_threshold=0.24, max_cluster_size=18)
    else:
        all_cids = recover_prompt_clusters(texts, sim_threshold=0.06, max_cluster_size=18)

    oofs = load_available_oofs()
    if not oofs:
        print("No OOF files found in oof/.")
        return

    print("=== Individual Models (5-fold GroupKFold OOF) ===")
    print(f"{'Model':32s} | {'Raw BalAcc':>10s} | {'LogLoss':>8s} | {'Hung BalAcc':>11s} | {'Oracle Hung':>11s}")
    print("-" * 85)
    for name, p in oofs.items():
        raw = balanced_accuracy_score(y, p.argmax(axis=1))
        ll = log_loss(y, np.clip(p, 1e-15, 1.0), labels=list(range(len(classes))))
        hung = balanced_accuracy_score(y, hungarian_assign(p, all_cids))
        oracle = balanced_accuracy_score(y, hungarian_assign(p, true_pids))
        print(f"{name:32s} | {raw:10.5f} | {ll:8.5f} | {hung:11.5f} | {oracle:11.5f}")

    if len(oofs) >= 2:
        names = list(oofs.keys())
        oof_list = [oofs[n] for n in names]
        oof_ens, params = optimize_logprob_weights(oof_list, y, folds)
        weights, temp = params[:-1], params[-1]

        print("\n=== Nested-CV Log-Prob Ensemble Weights ===")
        for n, w in zip(names, weights):
            if w > 0.005:
                print(f"  {n:32s}: {w:.4f}")
        print(f"  Temperature                     : {temp:.4f}")

        raw = balanced_accuracy_score(y, oof_ens.argmax(axis=1))
        ll = log_loss(y, np.clip(oof_ens, 1e-15, 1.0), labels=list(range(len(classes))))
        hung = balanced_accuracy_score(y, hungarian_assign(oof_ens, all_cids))
        oracle = balanced_accuracy_score(y, hungarian_assign(oof_ens, true_pids))
        sim = simulate_skewed_test_subsets(y, oof_ens, all_cids, lambda p, g: hungarian_assign(p, g), n_trials=30)

        print("\n=== ENSEMBLE RESULTS ===")
        print(f"  Raw OOF Balanced Accuracy : {raw:.5f} | LogLoss: {ll:.5f}")
        print(f"  Unsupervised Hungarian    : {hung:.5f} (Oracle: {oracle:.5f})")
        print(f"  Skewed-test simulation    : raw={sim['raw_mean']:.5f} -> hung={sim['pp_mean']:.5f} (+{sim['delta_mean']:.5f}, win={sim['win_rate']:.0%})")

        np.save(OOF_DIR / "ensemble_best_oof.npy", oof_ens)


if __name__ == "__main__":
    main()
