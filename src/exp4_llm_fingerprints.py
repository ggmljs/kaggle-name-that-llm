"""Exp v4: Causal LLM Token Log-Prob / Perplexity Fingerprints + Cluster-Centered Hidden States.

Why this is a massive signal for "Name That LLM":
1. Every frontier LLM has a distinct token-level likelihood profile (mean/std/quantiles of NLL,
   top-k rank histogram, entropy, surprise spikes) when scored by a reference Causal LLM.
2. The reference LLM's last-layer hidden states (mean-pooled, std-pooled, last-token) capture
   deep prose voice & syntax; subtracting each prompt cluster's mean hidden state removes topic
   variance with zero overfitting!

Runs fast in bf16 on RTX 4060 (8GB VRAM) with batching and caches features to disk for
re-use across Linear, GBDT, MLP, and Set-Transformer meta-models.
"""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.metrics import balanced_accuracy_score

from cv import load_train, evaluate_oof, simulate_skewed_test_subsets, N_SPLITS
from postprocess import recover_prompt_clusters, hungarian_assign

CACHE_DIR = Path("models/llm_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OOF_DIR = Path("oof")
OOF_DIR.mkdir(exist_ok=True)


def cluster_center_dense(X: np.ndarray, cluster_ids: np.ndarray, l2_norm: bool = True) -> np.ndarray:
    out = X.copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) > 1:
            out[idx] = out[idx] - out[idx].mean(axis=0, keepdims=True)
    if l2_norm:
        out = normalize(out, norm="l2", axis=1)
    return out


@torch.no_grad()
def extract_causal_llm_features(model_name: str, texts: np.ndarray, batch_size: int = 8, max_len: int = 384):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Loading {model_name} on {device} ({dtype})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        use_kernels=False,
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)
    model.eval()

    n = len(texts)
    hidden_size = model.config.hidden_size
    emb_mean = np.zeros((n, hidden_size), dtype=np.float32)
    emb_last = np.zeros((n, hidden_size), dtype=np.float32)
    emb_mid = np.zeros((n, hidden_size), dtype=np.float32)
    ppl_feats = []

    t0 = time.time()
    # Process in length-sorted order for minimal padding waste!
    lengths = np.array([len(t) for t in texts])
    order = np.argsort(lengths)

    ppl_arr = np.zeros((n, 24), dtype=np.float32)
    for start in range(0, n, batch_size):
        batch_idx = order[start : start + batch_size]
        batch_texts = [texts[i] for i in batch_idx]
        enc = tokenizer(
            batch_texts,
            truncation=True,
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        ).to(device)

        out = model(**enc, output_hidden_states=True, use_cache=False)
        logits = out.logits.float()  # (B, L, V)
        h_last_layer = out.hidden_states[-1].float()  # (B, L, H)
        h_mid_layer = out.hidden_states[len(out.hidden_states) // 2].float()

        input_ids = enc["input_ids"]
        attn = enc["attention_mask"]

        # Shift for next-token prediction
        shift_logits = logits[:, :-1, :]
        shift_labels = input_ids[:, 1:]
        shift_mask = attn[:, 1:].bool()

        log_probs = F.log_softmax(shift_logits, dim=-1)
        # Token NLL
        tok_logp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        tok_nll = -tok_logp  # (B, L-1)

        # Entropy at each position: -sum p log p
        probs = log_probs.exp()
        tok_ent = -(probs * log_probs).sum(dim=-1)  # (B, L-1)

        # Max prob & margin
        top2 = shift_logits.topk(2, dim=-1).values
        tok_margin = top2[:, :, 0] - top2[:, :, 1]

        # Exact rank of true token (how many tokens have strictly higher logit)
        true_logits = shift_logits.gather(-1, shift_labels.unsqueeze(-1))
        tok_rank = (shift_logits > true_logits).sum(dim=-1).float()  # 0 = top-1

        for bi, orig_i in enumerate(batch_idx):
            m = shift_mask[bi]
            nll = tok_nll[bi][m].cpu().numpy()
            ent = tok_ent[bi][m].cpu().numpy()
            rk = tok_rank[bi][m].cpu().numpy()
            mg = tok_margin[bi][m].cpu().numpy()

            valid_len = int(attn[bi].sum().item())
            h_l = h_last_layer[bi, :valid_len]
            h_m = h_mid_layer[bi, :valid_len]
            emb_mean[orig_i] = h_l.mean(dim=0).cpu().numpy()
            emb_last[orig_i] = h_l[-1].cpu().numpy()
            emb_mid[orig_i] = h_m.mean(dim=0).cpu().numpy()

            if len(nll) < 2:
                continue
            half = len(nll) // 2
            ppl_arr[orig_i] = np.array([
                nll.mean(), nll.std(), np.median(nll),
                np.percentile(nll, 10), np.percentile(nll, 25),
                np.percentile(nll, 75), np.percentile(nll, 90), np.percentile(nll, 95),
                nll[:half].mean(), nll[half:].mean(), nll[half:].mean() - nll[:half].mean(),
                ent.mean(), ent.std(), np.median(ent),
                (nll - ent).mean(),  # excess surprise over entropy!
                (rk == 0).mean(), (rk < 5).mean(), (rk < 10).mean(), (rk < 50).mean(), (rk < 100).mean(),
                np.log1p(rk).mean(), np.log1p(rk).std(),
                mg.mean(), mg.std(),
            ], dtype=np.float32)

        if (start // batch_size) % 30 == 0:
            print(f"  Processed {min(start + batch_size, n)}/{n} ({time.time()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    return emb_mean, emb_last, emb_mid, ppl_arr


def run_cv(args):
    df, classes, _ = load_train()
    n_classes = len(classes)
    y = df["target"].values
    folds = df["fold"].values
    texts = df["text"].values
    true_pids = df["prompt_id"].values

    cache_file = CACHE_DIR / f"{args.tag}_feats.npz"
    if cache_file.exists() and not args.recompute:
        print(f"Loading cached features from {cache_file}...", flush=True)
        d = np.load(cache_file)
        emb_mean, emb_last, emb_mid, ppl_arr = d["emb_mean"], d["emb_last"], d["emb_mid"], d["ppl_arr"]
    else:
        emb_mean, emb_last, emb_mid, ppl_arr = extract_causal_llm_features(
            args.model_name, texts, batch_size=args.batch_size, max_len=args.max_len
        )
        np.savez_compressed(cache_file, emb_mean=emb_mean, emb_last=emb_last, emb_mid=emb_mid, ppl_arr=ppl_arr)
        print(f"Saved cache to {cache_file}", flush=True)

    # Evaluate 5-fold GroupKFold LogisticRegression on Cluster-Centered + Raw LLM features
    oof_probs = np.zeros((len(df), n_classes), dtype=np.float64)
    for fold in range(N_SPLITS):
        tr_idx = np.where(folds != fold)[0]
        va_idx = np.where(folds == fold)[0]

        tr_cids = recover_prompt_clusters(texts[tr_idx], sim_threshold=0.06, max_cluster_size=18)
        va_cids = recover_prompt_clusters(texts[va_idx], sim_threshold=0.06, max_cluster_size=18)

        # Build feature matrix: cluster-centered mean/mid/last hidden states + raw hidden states + ppl stats
        def build_X(idx, cids):
            em = normalize(emb_mean[idx], norm="l2", axis=1)
            em_c = cluster_center_dense(emb_mean[idx], cids, l2_norm=True)
            el = normalize(emb_last[idx], norm="l2", axis=1)
            el_c = cluster_center_dense(emb_last[idx], cids, l2_norm=True)
            emd = normalize(emb_mid[idx], norm="l2", axis=1)
            emd_c = cluster_center_dense(emb_mid[idx], cids, l2_norm=True)
            ppl = ppl_arr[idx]
            ppl_c = cluster_center_dense(ppl, cids, l2_norm=False)
            return em, em_c, el, el_c, emd, emd_c, ppl, ppl_c

        tr_parts = build_X(tr_idx, tr_cids)
        va_parts = build_X(va_idx, va_cids)

        # Standardize PPL features
        sc = StandardScaler()
        tr_ppl = np.clip(sc.fit_transform(np.hstack([tr_parts[6], tr_parts[7]])), -5, 5) * 0.15
        va_ppl = np.clip(sc.transform(np.hstack([va_parts[6], va_parts[7]])), -5, 5) * 0.15

        X_tr = np.hstack([tr_parts[0], tr_parts[1] * 1.5, tr_parts[2] * 0.5, tr_parts[3] * 0.8, tr_parts[4] * 0.7, tr_parts[5] * 1.2, tr_ppl])
        X_va = np.hstack([va_parts[0], va_parts[1] * 1.5, va_parts[2] * 0.5, va_parts[3] * 0.8, va_parts[4] * 0.7, va_parts[5] * 1.2, va_ppl])

        clf = LogisticRegression(C=args.C, max_iter=1000, tol=1e-3, random_state=42 + fold)
        clf.fit(X_tr, y[tr_idx])
        oof_probs[va_idx] = clf.predict_proba(X_va)

    print(f"\n=== Causal LLM Fingerprints: {args.tag} (C={args.C}) ===")
    evaluate_oof(y, oof_probs, classes)
    all_cids = recover_prompt_clusters(texts, sim_threshold=0.06, max_cluster_size=18)
    hung_acc = balanced_accuracy_score(y, hungarian_assign(oof_probs, all_cids))
    oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof_probs, true_pids))
    sim = simulate_skewed_test_subsets(y, oof_probs, all_cids, lambda p, g: hungarian_assign(p, g), n_trials=30)
    print(f"  Unsupervised Hungarian BalAcc: {hung_acc:.5f} (Oracle: {oracle_acc:.5f})")
    print(f"  Skewed-test sim: raw={sim['raw_mean']:.5f} -> hung={sim['pp_mean']:.5f} (+{sim['delta_mean']:.5f}, win={sim['win_rate']:.0%})")

    np.save(OOF_DIR / f"{args.tag}_oof.npy", oof_probs)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--tag", type=str, default="qwen25_1p5b_fp")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_len", type=int, default=384)
    p.add_argument("--C", type=float, default=1.0)
    p.add_argument("--recompute", action="store_true")
    run_cv(p.parse_args())
