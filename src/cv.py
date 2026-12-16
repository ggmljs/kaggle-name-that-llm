"""Leakage-free GroupKFold CV utilities and competition evaluation metrics.

Competition: Kaggle Name That LLM
Metric: Balanced Accuracy (macro-averaged recall across 18 candidate models).
Validation: 5-fold GroupKFold grouped by `prompt_id` (since test prompts are unseen).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import GroupKFold

DATA_DIR = Path("data")
N_SPLITS = 5


def load_train() -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    df = pd.read_csv(DATA_DIR / "train.csv")
    classes = sorted(df["model"].unique().tolist())
    label2id = {m: i for i, m in enumerate(classes)}
    df["target"] = df["model"].map(label2id).astype(int)

    # Deterministic 5-fold GroupKFold on prompt_id
    # Sort prompt_ids deterministically with fixed shuffle so folds are balanced in prompt order
    rng = np.random.default_rng(42)
    unique_prompts = np.array(sorted(df["prompt_id"].unique()))
    perm = rng.permutation(len(unique_prompts))
    prompt_to_fold = {unique_prompts[idx]: int(i % N_SPLITS) for i, idx in enumerate(perm)}
    df["fold"] = df["prompt_id"].map(prompt_to_fold).astype(int)
    return df, classes, label2id


def evaluate_oof(y_true: np.ndarray, oof_probs: np.ndarray, classes: list[str], verbose: bool = True) -> dict:
    preds = oof_probs.argmax(axis=1)
    bal_acc = balanced_accuracy_score(y_true, preds)
    ll = log_loss(y_true, np.clip(oof_probs, 1e-15, 1.0), labels=list(range(len(classes))))
    if verbose:
        print(f"OOF Balanced Accuracy: {bal_acc:.5f} | LogLoss: {ll:.5f}")
    return {"balanced_accuracy": float(bal_acc), "log_loss": float(ll)}


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray, classes: list[str]) -> pd.Series:
    recalls = {}
    for i, c in enumerate(classes):
        mask = (y_true == i)
        recalls[c] = float((y_pred[mask] == i).mean()) if mask.any() else np.nan
    return pd.Series(recalls).sort_values()


def simulate_skewed_test_subsets(
    y_true: np.ndarray,
    probs: np.ndarray,
    prompt_ids: np.ndarray,
    postprocess_fn,
    n_trials: int = 20,
    min_keep: float = 0.3,
    max_keep: float = 1.0,
    seed: int = 42,
) -> dict:
    """Simulate uneven test model frequencies (partial prompt clusters, skewed class counts)
    to verify that post-processing improves Balanced Accuracy under realistic hidden-test shift.
    """
    rng = np.random.default_rng(seed)
    n_classes = probs.shape[1]
    raw_scores = []
    pp_scores = []

    for _ in range(n_trials):
        # Sample a random retention rate per model class to mimic uneven test distribution
        keep_rates = rng.uniform(min_keep, max_keep, size=n_classes)
        keep_mask = np.zeros(len(y_true), dtype=bool)
        for c in range(n_classes):
            idx = np.where(y_true == c)[0]
            k = max(5, int(round(len(idx) * keep_rates[c])))
            chosen = rng.choice(idx, size=k, replace=False)
            keep_mask[chosen] = True

        sub_y = y_true[keep_mask]
        sub_p = probs[keep_mask]
        sub_pids = prompt_ids[keep_mask]

        raw_pred = sub_p.argmax(axis=1)
        pp_pred = postprocess_fn(sub_p, sub_pids)

        raw_scores.append(balanced_accuracy_score(sub_y, raw_pred))
        pp_scores.append(balanced_accuracy_score(sub_y, pp_pred))

    return {
        "raw_mean": float(np.mean(raw_scores)),
        "pp_mean": float(np.mean(pp_scores)),
        "delta_mean": float(np.mean(pp_scores) - np.mean(raw_scores)),
        "win_rate": float(np.mean(np.array(pp_scores) > np.array(raw_scores))),
    }
