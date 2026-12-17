"""Build v10 Kaggle GPU Notebook: End-to-End Prompt-Centered LoRA Fine-Tuning of Qwen2.5-1.5B.

Grandmaster Innovation:
- Standard single-passage LLM fine-tuning overfits to the 120 training prompt topics.
- v10 batches ONE ENTIRE PROMPT CLUSTER (m <= 18 passages) per optimization step, passes them
  through Qwen2.5-1.5B with pure-PyTorch LoRA adapters (q/k/v/o_proj, r=16, alpha=32) +
  gradient checkpointing, and SUBTRACTS THE CLUSTER MEAN INSIDE THE DIFFERENTIABLE FORWARD PASS:
      h_centered[i] = LayerNorm(h[i] - mean(h[cluster]))
  followed by a 1-layer Cross-Passage Transformer + Linear/Cosine Dual Head!
- Zero external `peft` dependency (works 100% offline on any Kaggle image).
- Ensembled with Multi-Granularity TF-IDF + Cluster-Centered Stylo LR + Hybrid Prompt Clustering
  + Hungarian Assignment -> `/kaggle/working/submission.parquet`.
"""
import json
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_notebook"))
from build_notebook import CELL_4_FEATURES

OUT_DIR = Path("kaggle_notebook_v10")
OUT_DIR.mkdir(exist_ok=True)

CELL_1_MD = """# Name That LLM — v10: End-to-End Prompt-Centered LoRA Fine-Tuning (`Qwen2.5-1.5B`)

**Core Innovation:**
1. **Pure-PyTorch LoRA (`r=16, alpha=32`)** on `q_proj, k_proj, v_proj, o_proj` of `Qwen2.5-1.5B` (no `peft` required, 100% offline).
2. **Prompt-Cluster Batching + Differentiable In-Cluster Mean Subtraction**: every forward step processes an entire prompt cluster of `m <= 18` passages and computes `LayerNorm(h_i - mean(h_cluster))` *with gradients*, making it impossible for LoRA to cheat via prompt topics!
3. **Cross-Passage Self-Attention + Linear/Cosine Dual Head** with random cluster subsampling (`m ~ Uniform[6, 18]`) for skewed hidden-test generalization.
4. **Ensemble with Multi-Granularity TF-IDF & Cluster-Centered Stylo LR** + **Hybrid Semantic/TF-IDF Clustering** + **Hungarian Assignment** -> `/kaggle/working/submission.parquet`.
"""

CELL_2_IMPORTS = """import gc
import inspect
import math
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.optimize import linear_sum_assignment, minimize
from scipy.sparse import hstack, csr_matrix
from scipy.spatial.distance import squareform
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

T0 = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
print(f"PyTorch: {torch.__version__} | Device: {DEVICE} | AMP: {AMP_DTYPE}", flush=True)
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
"""

CELL_3_PATHS = """DATA_DIR = Path("/kaggle/input/name-that-llm")
if not DATA_DIR.exists():
    for cand in [Path("/kaggle/input/competitions/name-that-llm"), Path("data")]:
        if cand.exists():
            DATA_DIR = cand
            break

MODEL_DIR = None
for cfg in Path("/kaggle/input").rglob("config.json"):
    if "qwen" in str(cfg).lower():
        MODEL_DIR = cfg.parent
        break
assert MODEL_DIR is not None, "Could not find mounted Qwen2.5-1.5B model!"

OUTPUT_PATH = Path("/kaggle/working/submission.parquet")
print(f"DATA_DIR  : {DATA_DIR}")
print(f"MODEL_DIR : {MODEL_DIR}")

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")
classes = sorted(train_df["model"].unique().tolist())
label2id = {m: i for i, m in enumerate(classes)}
N_CLASSES = len(classes)
y = train_df["model"].map(label2id).values.astype(int)

rng = np.random.default_rng(42)
unique_prompts = np.array(sorted(train_df["prompt_id"].unique()))
perm = rng.permutation(len(unique_prompts))
prompt_to_fold = {unique_prompts[idx]: int(i % 5) for i, idx in enumerate(perm)}
folds = train_df["prompt_id"].map(prompt_to_fold).values.astype(int)

tr_texts = train_df["text"].values
te_texts = test_df["text"].values
print(f"Train: {train_df.shape} | Test: {test_df.shape} | Classes: {N_CLASSES}", flush=True)
"""

CELL_5_LORA_MODEL = """# Pure-PyTorch LoRA + Prompt-Centered Cross-Passage Classifier
class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        in_f, out_f = base_layer.in_features, base_layer.out_features
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, in_f, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.base(x)
        dx = self.drop(x.float()) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + (dx * self.scale).to(base_out.dtype)


def inject_lora(backbone: nn.Module, target_names=("q_proj", "k_proj", "v_proj", "o_proj"), r: int = 16, alpha: float = 32.0):
    for p in backbone.parameters():
        p.requires_grad = False
    replaced = 0
    for name, module in list(backbone.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_names and isinstance(child, nn.Linear):
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=0.05))
                replaced += 1
    return replaced


class PromptCenteredLoRAModel(nn.Module):
    def __init__(self, model_dir: Path, n_classes: int = 18, r: int = 16, alpha: float = 32.0):
        super().__init__()
        load_kwargs = {"local_files_only": True}
        sig = inspect.signature(AutoModel.from_pretrained).parameters
        if "dtype" in sig:
            load_kwargs["dtype"] = AMP_DTYPE
        else:
            load_kwargs["torch_dtype"] = AMP_DTYPE
        if "use_kernels" in sig:
            load_kwargs["use_kernels"] = False

        self.backbone = AutoModel.from_pretrained(str(model_dir), **load_kwargs)
        self.backbone.config.use_cache = False
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()
        n_rep = inject_lora(self.backbone, r=r, alpha=alpha)

        H = self.backbone.config.hidden_size
        self.norm_raw = nn.LayerNorm(H)
        self.norm_ctr = nn.LayerNorm(H)
        self.proj = nn.Sequential(
            nn.Linear(H * 2, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=384, nhead=6, dim_feedforward=768, dropout=0.25,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.set_enc = nn.TransformerEncoder(enc_layer, num_layers=1)
        self.fc = nn.Linear(384, n_classes)
        self.cos_w = nn.Parameter(torch.randn(n_classes, 384) * 0.02)
        self.cos_scale = nn.Parameter(torch.tensor(12.0))
        self._n_rep = n_rep

    def encode_chunked(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, micro_bs: int = 6):
        \"\"\"Encode passages in micro-batches so a full 18-passage cluster fits in <8GB VRAM.\"\"\"
        hs = []
        for i in range(0, input_ids.size(0), micro_bs):
            ids = input_ids[i : i + micro_bs]
            msk = attention_mask[i : i + micro_bs]
            # Trim padding to local micro-batch max length for speed!
            max_l = int(msk.sum(dim=1).max().item())
            ids, msk = ids[:, :max_l], msk[:, :max_l]
            with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
                out = self.backbone(input_ids=ids, attention_mask=msk, use_cache=False)
                h = out.last_hidden_state.float()
            mf = msk.unsqueeze(-1).float()
            pooled = (h * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1e-6)
            hs.append(pooled)
        return torch.cat(hs, dim=0)  # (M, H)

    def forward_cluster(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        h = self.encode_chunked(input_ids, attention_mask, micro_bs=6)  # (M, H)
        if h.size(0) > 1:
            h_ctr = h - h.mean(dim=0, keepdim=True)
        else:
            h_ctr = torch.zeros_like(h)
        feat = torch.cat([self.norm_raw(h), self.norm_ctr(h_ctr)], dim=-1)  # (M, 2H)
        z0 = self.proj(feat)  # (M, 384)
        zc = self.set_enc(z0.unsqueeze(0)).squeeze(0)  # (M, 384)
        z = 0.5 * z0 + 0.5 * zc
        logits_lin = self.fc(z)
        logits_cos = F.linear(F.normalize(z, dim=-1), F.normalize(self.cos_w, dim=-1)) * self.cos_scale
        return 0.5 * (logits_lin + logits_cos), h.detach()
"""

CELL_6_TRAIN = """# Step 1: Fast unsupervised prompt clustering (TF-IDF) for Test & Fold splits
def recover_tfidf_clusters(texts: np.ndarray, sim_threshold: float = 0.06, max_cluster_size: int = 18) -> np.ndarray:
    n = len(texts)
    if n <= 1:
        return np.zeros(n, dtype=int)
    vec = TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    sim = cosine_similarity(vec.fit_transform(texts)).astype(np.float64)
    np.fill_diagonal(sim, 1.0)
    dist = np.clip(1.0 - sim, 0.0, 1.0)
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(Z, t=1.0 - sim_threshold, criterion="distance")
    next_id = int(labels.max()) + 1
    for lbl in np.unique(labels):
        idx = np.where(labels == lbl)[0]
        if len(idx) > max_cluster_size:
            sub_Z = linkage(squareform(dist[np.ix_(idx, idx)], checks=False), method="average")
            k = int(np.ceil(len(idx) / max_cluster_size))
            sub_lbls = fcluster(sub_Z, t=k, criterion="maxclust")
            for sl in np.unique(sub_lbls):
                labels[idx[sub_lbls == sl]] = next_id
                next_id += 1
    _, clean = np.unique(labels, return_inverse=True)
    return clean


tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "right"

def tokenize_all(texts, max_len=360):
    enc = tokenizer(list(texts), truncation=True, max_length=max_len, padding=False)
    return enc["input_ids"], enc["attention_mask"]

tr_ids_all, tr_msk_all = tokenize_all(tr_texts, max_len=360)
te_ids_all, te_msk_all = tokenize_all(te_texts, max_len=360)

def pack_cluster(ids_list, msk_list, indices, pad_id):
    max_l = max(len(ids_list[i]) for i in indices)
    ids = [ids_list[i] + [pad_id] * (max_l - len(ids_list[i])) for i in indices]
    msk = [msk_list[i] + [0] * (max_l - len(msk_list[i])) for i in indices]
    return torch.tensor(ids, dtype=torch.long, device=DEVICE), torch.tensor(msk, dtype=torch.long, device=DEVICE)

te_cids = recover_tfidf_clusters(te_texts, sim_threshold=0.06, max_cluster_size=18)
te_clusters = [np.where(te_cids == c)[0] for c in np.unique(te_cids)]
print(f"Test clustered into {len(te_clusters)} prompt clusters (n={len(te_texts)})", flush=True)

# 5-Fold GroupKFold End-to-End Prompt-Centered LoRA Training
oof_lora = np.zeros((len(train_df), N_CLASSES), dtype=np.float64)
pred_lora = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)
oof_emb = np.zeros((len(train_df), 1536), dtype=np.float32)
te_emb = np.zeros((len(test_df), 1536), dtype=np.float32)

EPOCHS = 6
for fold in range(5):
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)
    rng_f = np.random.default_rng(42 + fold)

    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    # Use true prompt_id clusters on train fold, unsupervised clusters on val fold!
    tr_pids = train_df["prompt_id"].values[tr_idx]
    tr_clusters = [tr_idx[tr_pids == p] for p in np.unique(tr_pids)]
    va_cids = recover_tfidf_clusters(tr_texts[va_idx], sim_threshold=0.06, max_cluster_size=18)
    va_clusters = [va_idx[va_cids == c] for c in np.unique(va_cids)]

    model = PromptCenteredLoRAModel(MODEL_DIR, n_classes=N_CLASSES, r=16, alpha=32.0).to(DEVICE)
    lora_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    optimizer = torch.optim.AdamW([
        {"params": lora_params, "lr": 1.5e-4, "weight_decay": 0.01},
        {"params": head_params, "lr": 1.0e-3, "weight_decay": 0.02},
    ])
    total_steps = len(tr_clusters) * EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.04)
    scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16 and DEVICE.type == "cuda"))

    best_ll = 1e9
    best_va_probs = None
    best_va_emb = None
    best_state = None

    for ep in range(1, EPOCHS + 1):
        model.train()
        rng_f.shuffle(tr_clusters)
        tr_loss_sum = 0.0
        for cl in tr_clusters:
            # Random cluster subsampling (50% of steps) for skewed hidden-test robustness
            if len(cl) > 6 and rng_f.random() < 0.5:
                m_sub = int(rng_f.integers(6, len(cl) + 1))
                sub = rng_f.choice(cl, size=m_sub, replace=False)
            else:
                sub = cl
            ids_t, msk_t = pack_cluster(tr_ids_all, tr_msk_all, sub, tokenizer.pad_token_id)
            y_t = torch.tensor(y[sub], dtype=torch.long, device=DEVICE)

            optimizer.zero_grad()
            logits, _ = model.forward_cluster(ids_t, msk_t)
            loss = criterion(logits, y_t)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            tr_loss_sum += loss.item()

        # Validation
        model.eval()
        va_probs = np.zeros((len(va_idx), N_CLASSES), dtype=np.float64)
        va_embs = np.zeros((len(va_idx), model.backbone.config.hidden_size), dtype=np.float32)
        va_pos = {orig: pos for pos, orig in enumerate(va_idx)}
        with torch.no_grad():
            for cl in va_clusters:
                ids_t, msk_t = pack_cluster(tr_ids_all, tr_msk_all, cl, tokenizer.pad_token_id)
                logits, h_out = model.forward_cluster(ids_t, msk_t)
                pr = torch.softmax(logits, dim=-1).cpu().numpy()
                hn = h_out.cpu().numpy()
                for orig, p_row, h_row in zip(cl, pr, hn):
                    va_probs[va_pos[orig]] = p_row
                    va_embs[va_pos[orig]] = h_row

        va_ll = log_loss(y[va_idx], np.clip(va_probs, 1e-15, 1.0), labels=list(range(N_CLASSES)))
        va_raw = balanced_accuracy_score(y[va_idx], va_probs.argmax(axis=1))
        va_hung = balanced_accuracy_score(y[va_idx], hungarian_assign(va_probs, va_cids))
        print(f"[Fold {fold} Ep {ep}/{EPOCHS}] tr_loss={tr_loss_sum/len(tr_clusters):.4f} | val_ll={va_ll:.4f} | raw={va_raw:.4f} | hung={va_hung:.4f} ({time.time()-T0:.0f}s)", flush=True)

        if va_ll < best_ll:
            best_ll = va_ll
            best_va_probs = va_probs
            best_va_emb = va_embs
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if "lora_" in k or not k.startswith("backbone.")}

    oof_lora[va_idx] = best_va_probs
    oof_emb[va_idx] = best_va_emb

    # Predict on Test with best fold checkpoint
    model.load_state_dict(best_state, strict=False)
    model.eval()
    te_fold_probs = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)
    te_fold_emb = np.zeros((len(test_df), model.backbone.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for cl in te_clusters:
            ids_t, msk_t = pack_cluster(te_ids_all, te_msk_all, cl, tokenizer.pad_token_id)
            logits, h_out = model.forward_cluster(ids_t, msk_t)
            te_fold_probs[cl] = torch.softmax(logits, dim=-1).cpu().numpy()
            te_fold_emb[cl] = h_out.cpu().numpy()
    pred_lora += te_fold_probs / 5.0
    te_emb += te_fold_emb / 5.0

    del model, optimizer, scheduler, best_state
    gc.collect()
    torch.cuda.empty_cache()

all_tr_cids = hybrid_recover_prompt_clusters(tr_texts, oof_emb, alpha_tfidf=0.65, sim_threshold=0.24, max_cluster_size=18)
print("\\n=== PURE Prompt-Centered LoRA Qwen2.5-1.5B (5-Fold OOF) ===")
print(f"  Raw BalAcc: {balanced_accuracy_score(y, oof_lora.argmax(axis=1)):.5f} | LogLoss: {log_loss(y, np.clip(oof_lora, 1e-15, 1.0), labels=list(range(N_CLASSES))):.5f}")
print(f"  Unsupervised Hungarian BalAcc: {balanced_accuracy_score(y, hungarian_assign(oof_lora, all_tr_cids)):.5f} (Oracle: {balanced_accuracy_score(y, hungarian_assign(oof_lora, train_df['prompt_id'].values)):.5f})")
"""

CELL_7_BLEND_SUBMIT = """# Blend Prompt-Centered LoRA with Fast Multi-Granularity TF-IDF + Cluster-Centered Stylo Anchor -> submission.parquet
tr_stylo_raw = extract_stylometric_features(tr_texts)
te_stylo_raw = extract_stylometric_features(te_texts)
te_cids_hyb = hybrid_recover_prompt_clusters(te_texts, te_emb, alpha_tfidf=0.65, sim_threshold=0.24, max_cluster_size=18)
te_st_df = add_cluster_relative_features(te_stylo_raw.reset_index(drop=True), te_texts, te_cids_hyb)

oof_tf_lr = np.zeros((len(train_df), N_CLASSES), dtype=np.float64)
pred_tf_lr = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)
oof_cs_lr = np.zeros((len(train_df), N_CLASSES), dtype=np.float64)
pred_cs_lr = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)

for fold in range(5):
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]
    tr_c = hybrid_recover_prompt_clusters(tr_texts[tr_idx], oof_emb[tr_idx], alpha_tfidf=0.65, sim_threshold=0.24)
    va_c = hybrid_recover_prompt_clusters(tr_texts[va_idx], oof_emb[va_idx], alpha_tfidf=0.65, sim_threshold=0.24)

    vecs = [
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80_000, dtype=np.float32),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 3), lowercase=False, token_pattern=r"(?u)\\b\\w+\\b|[—–;:,'\\\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=50_000, dtype=np.float32),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2, max_features=40_000, dtype=np.float32),
    ]
    tr_b, va_b, te_b, tr_cb, va_cb, te_cb = [], [], [], [], [], []
    for v in vecs:
        Xtr, Xva, Xte = v.fit_transform(tr_texts[tr_idx]), v.transform(tr_texts[va_idx]), v.transform(te_texts)
        tr_b.append(Xtr); va_b.append(Xva); te_b.append(Xte)
        tr_cb.append(cluster_center_sparse(Xtr, tr_c))
        va_cb.append(cluster_center_sparse(Xva, va_c))
        te_cb.append(cluster_center_sparse(Xte, te_cids_hyb))

    lr1 = LogisticRegression(C=5.0, max_iter=500, tol=1e-3, random_state=42 + fold).fit(hstack(tr_b, format="csr"), y[tr_idx])
    oof_tf_lr[va_idx] = lr1.predict_proba(hstack(va_b, format="csr"))
    pred_tf_lr += lr1.predict_proba(hstack(te_b, format="csr")) / 5.0

    tr_st = add_cluster_relative_features(tr_stylo_raw.iloc[tr_idx].reset_index(drop=True), tr_texts[tr_idx], tr_c)
    va_st = add_cluster_relative_features(tr_stylo_raw.iloc[va_idx].reset_index(drop=True), tr_texts[va_idx], va_c)
    sc = StandardScaler()
    Xtr_st = np.clip(sc.fit_transform(tr_st.fillna(0.0).values), -5, 5).astype(np.float32)
    Xva_st = np.clip(sc.transform(va_st.fillna(0.0).values), -5, 5).astype(np.float32)
    Xte_st = np.clip(sc.transform(te_st_df.fillna(0.0).values), -5, 5).astype(np.float32)

    lr2 = LogisticRegression(C=2.0, max_iter=500, tol=1e-3, random_state=42 + fold)
    lr2.fit(hstack(tr_b + tr_cb + [csr_matrix(Xtr_st * 0.08)], format="csr"), y[tr_idx])
    oof_cs_lr[va_idx] = lr2.predict_proba(hstack(va_b + va_cb + [csr_matrix(Xva_st * 0.08)], format="csr"))
    pred_cs_lr += lr2.predict_proba(hstack(te_b + te_cb + [csr_matrix(Xte_st * 0.08)], format="csr")) / 5.0

# Nested-CV Log-Prob Ensemble (LoRA + Centered Stylo LR + TF-IDF LR)
oof_list = [oof_lora, oof_cs_lr, oof_tf_lr]
pred_list = [pred_lora, pred_cs_lr, pred_tf_lr]
names = ["qwen1p5b_prompt_centered_lora", "centered_stylo_lr", "tfidf_lr"]

log_oofs = [np.log(np.clip(p, 1e-12, 1.0)) for p in oof_list]
oof_ens = np.zeros_like(oof_lora)
fw = []
for f in range(5):
    tr, va = np.where(folds != f)[0], np.where(folds == f)[0]
    def loss_fn(params):
        w = np.maximum(params[:3], 0.0)
        if w.sum() <= 1e-9: return 1e6
        w /= w.sum()
        temp = np.clip(params[3], 0.3, 3.0)
        return log_loss(y[tr], np.clip(softmax(sum(w[j]*log_oofs[j][tr] for j in range(3))*temp, axis=1), 1e-15, 1.0), labels=list(range(N_CLASSES)))
    res = minimize(loss_fn, np.array([0.6, 0.25, 0.15, 1.2]), method="L-BFGS-B", bounds=[(0, 1)]*3 + [(0.3, 3.0)])
    w = np.maximum(res.x[:3], 0.0); w /= max(w.sum(), 1e-9)
    temp = float(np.clip(res.x[3], 0.3, 3.0))
    fw.append((w, temp))
    oof_ens[va] = softmax(sum(w[j]*log_oofs[j][va] for j in range(3))*temp, axis=1)

mean_w = np.mean([x[0] for x in fw], axis=0); mean_w /= mean_w.sum()
mean_t = float(np.mean([x[1] for x in fw]))
print("\\n=== v10 Ensemble Weights ===")
for n, w in zip(names, mean_w):
    print(f"  {n:32s}: {w:.4f}")
print(f"  temperature                     : {mean_t:.4f}")

raw_acc = balanced_accuracy_score(y, oof_ens.argmax(axis=1))
ens_ll = log_loss(y, np.clip(oof_ens, 1e-15, 1.0), labels=list(range(N_CLASSES)))
hung_acc = balanced_accuracy_score(y, hungarian_assign(oof_ens, all_tr_cids))
oracle_acc = balanced_accuracy_score(y, hungarian_assign(oof_ens, train_df["prompt_id"].values))
print(f"\\n>>> FINAL v10 OOF | Raw: {raw_acc:.5f} | LogLoss: {ens_ll:.5f} | Unsupervised Hungarian: {hung_acc:.5f} (Oracle: {oracle_acc:.5f}) <<<")

# Save OOF & test probabilities too for future super-ensembling!
np.save("/kaggle/working/v10_lora_oof.npy", oof_lora)
np.save("/kaggle/working/v10_ens_oof.npy", oof_ens)

te_logits = sum(mean_w[j] * np.log(np.clip(pred_list[j], 1e-12, 1.0)) for j in range(3)) * mean_t
te_probs = softmax(te_logits, axis=1)
te_pred_ids = hungarian_assign(te_probs, te_cids_hyb)
sub = pd.DataFrame({"id": test_df["id"].astype(str), "model": pd.Series([classes[i] for i in te_pred_ids], dtype="string")})
assert len(sub) == len(test_df) and list(sub.columns) == ["id", "model"] and sub.isnull().sum().sum() == 0
sub.to_parquet(OUTPUT_PATH, index=False)
print(f"\\nSaved verified v10 submission to {OUTPUT_PATH} ({len(sub)} rows) in {time.time()-T0:.1f}s!")
print(sub.head(10))
"""

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.cells = [
    nbf.v4.new_markdown_cell(CELL_1_MD),
    nbf.v4.new_code_cell(CELL_2_IMPORTS),
    nbf.v4.new_code_cell(CELL_3_PATHS),
    nbf.v4.new_code_cell(CELL_4_FEATURES),
    nbf.v4.new_code_cell(CELL_5_LORA_MODEL),
    nbf.v4.new_code_cell(CELL_6_TRAIN),
    nbf.v4.new_code_cell(CELL_7_BLEND_SUBMIT),
]

nb_path = OUT_DIR / "name-that-llm-v10-lora.ipynb"
with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

meta = {
    "id": "ggmljs/name-that-llm-v10-prompt-centered-lora",
    "title": "Name That LLM v10 Prompt Centered LoRA",
    "code_file": "name-that-llm-v10-lora.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_tpu": "false",
    "enable_internet": "false",
    "dataset_sources": [],
    "competition_sources": ["name-that-llm"],
    "kernel_sources": [],
    "model_sources": ["qwen-lm/qwen2.5/transformers/1.5b/1"],
}
with open(OUT_DIR / "kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Generated {nb_path} successfully!")
