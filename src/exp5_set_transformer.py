"""Exp v5: Permutation-Equivariant Set-Transformer (Cross-Passage Attention Meta-Learner).

Takes Level-1 OOF log-probabilities from diverse model families + key typographic/cluster-relative
features for all m <= 18 passages in a prompt cluster, and applies multi-head self-attention ACROSS
passages in the same prompt cluster.

Key anti-overfitting & hidden-test generalization tricks:
1. Random cluster subsampling during training (m ~ Uniform[4, 18]) so the network generalizes
   cleanly to partial/skewed hidden test prompt clusters!
2. Residual skip connection from the learned weighted Level-1 log-prob average (so it starts at
   our best ensemble and only learns genuine cross-passage comparative refinements!).
3. Strict 5-fold GroupKFold on prompt_id + unsupervised cluster recovery at inference time.
"""
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler

from cv import load_train, evaluate_oof, simulate_skewed_test_subsets, N_SPLITS
from features import extract_stylometric_features, add_cluster_relative_features
from postprocess import recover_prompt_clusters, hungarian_assign

OOF_DIR = Path("oof")


class SetMetaTransformer(nn.Module):
    def __init__(self, in_dim: int, n_models: int, n_classes: int = 18, d_model: int = 128, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.25):
        super().__init__()
        self.n_models = n_models
        self.n_classes = n_classes
        # Learnable skip weights over the Level-1 model log-probs
        self.model_weights = nn.Parameter(torch.zeros(n_models))
        self.temp = nn.Parameter(torch.tensor(1.5))

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, n_classes),
        )
        # Small residual gate initialized near 0 so training starts smoothly from weighted ensemble
        self.res_scale = nn.Parameter(torch.tensor(0.2))

    def forward(self, x_feat: torch.Tensor, l1_logprobs: torch.Tensor, pad_mask: torch.Tensor | None = None):
        # l1_logprobs: (B, M, n_models, n_classes)
        w = torch.softmax(self.model_weights, dim=0).view(1, 1, -1, 1)
        base_logits = (l1_logprobs * w).sum(dim=2) * self.temp.clamp(0.3, 4.0)  # (B, M, C)

        h = self.in_proj(x_feat)  # (B, M, D)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        delta_logits = self.head(h)
        return base_logits + self.res_scale * delta_logits


def run_set_transformer(model_names: list[str], epochs: int = 120, seed: int = 42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df, classes, _ = load_train()
    n_classes = len(classes)
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values
    true_pids = df["prompt_id"].values

    # Load Level-1 OOFs
    l1_list = []
    used_names = []
    for name in model_names:
        p = OOF_DIR / f"{name}_oof.npy"
        if p.exists():
            arr = np.load(p)
            if not np.isnan(arr).any():
                l1_list.append(np.log(np.clip(arr, 1e-12, 1.0)).astype(np.float32))
                used_names.append(name)
    print(f"Using {len(used_names)} Level-1 models: {used_names}", flush=True)
    l1_all = np.stack(l1_list, axis=1)  # (N, n_models, C)

    # Compact high-signal typographic + length features
    stylo_raw = extract_stylometric_features(texts)
    key_cols = [
        "char_len", "word_len", "sent_cnt", "words_per_sent", "word_len_mean",
        "em_dash_rate", "spaced_em_rate", "unspaced_em_rate", "semicolon_rate",
        "colon_rate", "comma_rate", "curly_ratio", "has_curly", "has_straight",
        "has_em_dash", "has_spaced_em", "ttr", "antithesis_rate",
    ]
    all_cids = recover_prompt_clusters(texts, sim_threshold=0.06, max_cluster_size=18)

    oof_preds = np.zeros((len(df), n_classes), dtype=np.float64)
    t0 = time.time()

    for fold in range(N_SPLITS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_cids = recover_prompt_clusters(texts[tr_idx], sim_threshold=0.06, max_cluster_size=18)
        va_cids = recover_prompt_clusters(texts[va_idx], sim_threshold=0.06, max_cluster_size=18)

        tr_st = add_cluster_relative_features(stylo_raw.iloc[tr_idx].reset_index(drop=True), texts[tr_idx], tr_cids)
        va_st = add_cluster_relative_features(stylo_raw.iloc[va_idx].reset_index(drop=True), texts[va_idx], va_cids)
        keep_cols = [c for c in tr_st.columns if c in key_cols or c.endswith("_cl_z") or c.endswith("_cl_rank")]

        sc = StandardScaler()
        X_tr_st = np.clip(sc.fit_transform(tr_st[keep_cols].fillna(0.0).values), -5, 5).astype(np.float32)
        X_va_st = np.clip(sc.transform(va_st[keep_cols].fillna(0.0).values), -5, 5).astype(np.float32)

        # Concatenate flattened Level-1 log-probs + key stylometric/cluster features
        X_tr_full = np.hstack([l1_all[tr_idx].reshape(len(tr_idx), -1), X_tr_st])
        X_va_full = np.hstack([l1_all[va_idx].reshape(len(va_idx), -1), X_va_st])

        # Group indices by cluster
        tr_clusters = [np.where(tr_cids == c)[0] for c in np.unique(tr_cids)]
        va_clusters = [np.where(va_cids == c)[0] for c in np.unique(va_cids)]

        model = SetMetaTransformer(
            in_dim=X_tr_full.shape[1],
            n_models=len(used_names),
            n_classes=n_classes,
            d_model=128,
            n_heads=4,
            n_layers=2,
            dropout=0.30,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        crit = nn.CrossEntropyLoss(label_smoothing=0.02)

        rng = np.random.default_rng(seed + fold)
        best_ll = 1e9
        best_va_probs = None

        for ep in range(1, epochs + 1):
            model.train()
            rng.shuffle(tr_clusters)
            for cl in tr_clusters:
                # Subsample cluster 50% of the time for skewed-test robustness!
                if len(cl) > 5 and rng.random() < 0.5:
                    m = int(rng.integers(4, len(cl) + 1))
                    sub = rng.choice(cl, size=m, replace=False)
                else:
                    sub = cl

                xf = torch.tensor(X_tr_full[sub], dtype=torch.float32, device=device).unsqueeze(0)
                lp = torch.tensor(l1_all[tr_idx[sub]], dtype=torch.float32, device=device).unsqueeze(0)
                yt = torch.tensor(y[tr_idx[sub]], dtype=torch.long, device=device)

                opt.zero_grad()
                logits = model(xf, lp).squeeze(0)
                loss = crit(logits, yt)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sched.step()

            # Eval on val clusters
            model.eval()
            va_probs = np.zeros((len(va_idx), n_classes), dtype=np.float64)
            with torch.no_grad():
                for cl in va_clusters:
                    xf = torch.tensor(X_va_full[cl], dtype=torch.float32, device=device).unsqueeze(0)
                    lp = torch.tensor(l1_all[va_idx[cl]], dtype=torch.float32, device=device).unsqueeze(0)
                    logits = model(xf, lp).squeeze(0)
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()
                    va_probs[cl] = probs

            va_ll = log_loss(y[va_idx], np.clip(va_probs, 1e-15, 1.0), labels=list(range(n_classes)))
            if va_ll < best_ll:
                best_ll = va_ll
                best_va_probs = va_probs

        oof_preds[va_idx] = best_va_probs
        print(f"Fold {fold} best val_ll={best_ll:.4f} ({time.time()-t0:.1f}s)", flush=True)

    print("\n=== Exp v5: Set-Transformer Cross-Passage Meta-Learner ===")
    evaluate_oof(y, oof_preds, classes)
    hung_acc = balanced_accuracy_score(y, hungarian_assign(oof_preds, all_cids))
    oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof_preds, true_pids))
    sim = simulate_skewed_test_subsets(y, oof_preds, all_cids, lambda p, g: hungarian_assign(p, g), n_trials=30)
    print(f"  Unsupervised Hungarian BalAcc: {hung_acc:.5f} (Oracle: {oracle_acc:.5f})")
    print(f"  Skewed-test sim: raw={sim['raw_mean']:.5f} -> hung={sim['pp_mean']:.5f} (+{sim['delta_mean']:.5f}, win={sim['win_rate']:.0%})")
    np.save(OOF_DIR / "exp5_set_transformer_oof.npy", oof_preds)


if __name__ == "__main__":
    default_models = [
        "exp2_centered_stylo",
        "exp2_raw_stylo",
        "exp3_cat",
        "exp3_lgb",
        "exp3_xgb",
        "tfidf_lr",
        "qwen25_1p5b_fp",
    ]
    run_set_transformer(default_models)
