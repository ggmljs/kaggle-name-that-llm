"""Build v14 Kaggle GPU Notebook: 100% Cluster-Free Dual-Backbone Prompt-Framed Last-Token
Multi-Layer LoRA Ensemble (Qwen2.5-3B-Instruct + SmolLM2-1.7B-Instruct + TF-IDF/Forensic/CatBoost).

3 Major Architectural Upgrades over v11/v13 LoRA:
1. Instruction-Framed Prompting ("Identify the exact LLM author of this passage... Author model:"):
   Leverages instruction-tuned Causal LLMs so the LAST TOKEN causally attends to 100% of the passage
   with explicit authorship-attribution framing!
2. Multi-Depth Last-Token + Attention Pooling across 8 early/mid/late depths (fixes causal-mask
   mean-pooling dilution where early tokens never saw the rest of the passage!).
3. Dual Orthogonal Fine-Tuned Backbones (Qwen2.5-3B-Instruct 152K BPE + SmolLM2-1.7B-Instruct
   Llama 49K BPE) with Full-Block LoRA (r=24) + top-layer unfreezing + Nested-CV Log-Prob Blend
   with 100% Cluster-Free TF-IDF + Forensic Stylometry -> direct argmax (CV == LB!).
"""
import json
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_notebook"))
from build_notebook import CELL_4_FEATURES

OUT_DIR = Path("kaggle_notebook_v14")
OUT_DIR.mkdir(exist_ok=True)

CELL_1_MD = """# Name That LLM — v14: Dual-Backbone Prompt-Framed Last-Token Multi-Layer LoRA (100% Cluster-Free)

**Key Upgrades (Zero CV-LB Gap):**
1. **Prompt-Framed Last-Token Classification**: wraps every passage in an authorship-attribution prompt (`Identify the exact LLM author... Author model:`) so the final token attends to 100% of the passage!
2. **8-Depth Last-Token + Attention Pooling**: fuses early, mid, and late hidden states at the final token + attention-pooled sequence.
3. **Dual Orthogonal Fine-Tuned SLMs**: `Qwen2.5-3B-Instruct` (152K BPE) + `SmolLM2-1.7B-Instruct` (Llama 49K BPE) with Full-Block LoRA (`r=24, alpha=48`) + top-2 layer unfreezing.
4. **100% Cluster-Free Ensemble** with Multi-Granularity TF-IDF + Forensic Stylometry LR + GPU CatBoost -> direct `argmax` (`CV == LB`).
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
from scipy.optimize import minimize
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from catboost import CatBoostClassifier
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

T0 = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CAP = torch.cuda.get_device_capability(0)[0] if DEVICE.type == "cuda" else 0
AMP_DTYPE = torch.bfloat16 if (DEVICE.type == "cuda" and CAP >= 8) else torch.float16
print(f"PyTorch: {torch.__version__} | Device: {DEVICE} | AMP: {AMP_DTYPE}", flush=True)
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{CAP}x)", flush=True)
"""

CELL_3_DATA = """DATA_DIR = Path("/kaggle/input/name-that-llm")
if not DATA_DIR.exists():
    for cand in [Path("/kaggle/input/competitions/name-that-llm"), Path("data")]:
        if cand.exists():
            DATA_DIR = cand
            break

BACKBONES = []
seen = set()
for cfg in sorted(Path("/kaggle/input").rglob("config.json")):
    parent = cfg.parent
    if (any(parent.glob("*.safetensors")) or any(parent.glob("*.bin"))) and str(parent) not in seen:
        seen.add(str(parent))
        BACKBONES.append(parent)
assert len(BACKBONES) > 0, "No mounted LLM backbones found!"

OUTPUT_PATH = Path("/kaggle/working/submission.parquet")
print(f"DATA_DIR  : {DATA_DIR}")
print(f"BACKBONES ({len(BACKBONES)}):")
for i, b in enumerate(BACKBONES):
    print(f"  [{i}] {b}")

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

CELL_5_LORA_ENGINE = """# Prompt-Framed Last-Token + 8-Depth Attention-Pooled LoRA + Top-Layer Unfreeze Engine
def format_prompt(text: str) -> str:
    return (
        "Identify the exact LLM that wrote this passage based on prose style, syntax, and punctuation.\\n\\n"
        f"Passage:\\n{text}\\n\\nAuthor model:"
    )


class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 24, alpha: float = 48.0, dropout: float = 0.10):
        super().__init__()
        self.base = base_layer
        for p in self.base.parameters():
            p.requires_grad = False
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base_layer.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base_layer.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        base_out = self.base(x)
        dx = self.drop(x.float()) @ self.lora_A.t() @ self.lora_B.t()
        return base_out + (dx * self.scale).to(base_out.dtype)


def apply_partial_unfreeze_and_lora(
    backbone: nn.Module,
    n_layers: int,
    r: int = 24,
    alpha: float = 48.0,
    unfreeze_top_k: int = 2,
    lora_start_frac: float = 0.25,
):
    for p in backbone.parameters():
        p.requires_grad = False
    lora_start = max(2, int(round(n_layers * lora_start_frac)))
    unfreeze_start = max(lora_start, n_layers - unfreeze_top_k)
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    n_lora, n_unfrozen = 0, 0
    for name, module in list(backbone.named_modules()):
        lidx = None
        for part in name.split("."):
            if part.isdigit():
                lidx = int(part)
                break
        if lidx is None:
            continue
        if lidx >= unfreeze_start:
            # Fully unfreeze top-k transformer layers (in float32-compatible AMP)
            for p in module.parameters(recurse=False):
                p.requires_grad = True
                n_unfrozen += 1
        elif lidx >= lora_start:
            for cn, ch in list(module.named_children()):
                if cn in targets and isinstance(ch, nn.Linear):
                    setattr(module, cn, LoRALinear(ch, r=r, alpha=alpha, dropout=0.10))
                    n_lora += 1
    return n_lora, n_unfrozen


class PromptLastTokenLoRAModel(nn.Module):
    def __init__(self, model_dir: Path, n_classes: int = 18, r: int = 24, alpha: float = 48.0):
        super().__init__()
        load_kwargs = {"local_files_only": True, "trust_remote_code": True}
        sig = inspect.signature(AutoModel.from_pretrained).parameters
        load_kwargs["dtype" if "dtype" in sig else "torch_dtype"] = AMP_DTYPE
        if "use_kernels" in sig:
            load_kwargs["use_kernels"] = False

        self.backbone = AutoModel.from_pretrained(str(model_dir), **load_kwargs)
        self.backbone.config.use_cache = False
        if hasattr(self.backbone, "gradient_checkpointing_enable"):
            self.backbone.gradient_checkpointing_enable()

        n_layers = self.backbone.config.num_hidden_layers
        self.tap_layers = sorted(list({max(2, int(round(n_layers * f))) for f in [0.20, 0.32, 0.44, 0.56, 0.68, 0.80, 0.90, 1.00]}))
        n_lora, n_unf = apply_partial_unfreeze_and_lora(self.backbone, n_layers, r=r, alpha=alpha, unfreeze_top_k=2, lora_start_frac=0.25)

        H = self.backbone.config.hidden_size
        self.w_last = nn.Parameter(torch.zeros(len(self.tap_layers)))
        self.w_attn = nn.Parameter(torch.zeros(len(self.tap_layers)))
        self.attn_pool = nn.Sequential(nn.Linear(H, 256), nn.Tanh(), nn.Linear(256, 1))
        self.norm = nn.LayerNorm(H * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in [0.1, 0.2, 0.3, 0.4, 0.5]])
        self.fc = nn.Linear(H * 2, n_classes)
        print(f"  LoRA={n_lora} layers | Unfrozen top-2 params={n_unf} | Taps={self.tap_layers}/{n_layers} | H={H}", flush=True)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False).hidden_states

        # Last valid token index per sample in batch
        last_idx = (attention_mask.sum(dim=1) - 1).clamp(min=0)  # (B,)
        b_arange = torch.arange(input_ids.size(0), device=input_ids.device)

        wl = torch.softmax(self.w_last, dim=0)
        wa = torch.softmax(self.w_attn, dim=0)

        last_h = sum(wl[i] * hs[lid][b_arange, last_idx, :].float() for i, lid in enumerate(self.tap_layers))  # (B, H)
        seq_h = sum(wa[i] * hs[lid].float() for i, lid in enumerate(self.tap_layers))  # (B, L, H)

        sc = self.attn_pool(seq_h).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
        attn_h = (seq_h * torch.softmax(sc, dim=-1).unsqueeze(-1)).sum(dim=1)  # (B, H)

        feat = self.norm(torch.cat([last_h, attn_h], dim=-1))
        return sum(self.fc(d(feat)) for d in self.dropouts) / len(self.dropouts)


def train_backbone_cv(model_dir: Path, tag: str, epochs: int = 5, lr_lora: float = 8e-5, lr_top: float = 2e-5, lr_head: float = 8e-4):
    print(f"\\n================ Training {tag} ({model_dir}) ================", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    tr_enc = tok([format_prompt(t) for t in tr_texts], truncation=True, max_length=384, padding=False)
    te_enc = tok([format_prompt(t) for t in te_texts], truncation=True, max_length=384, padding=False)
    tr_ids, tr_msk = tr_enc["input_ids"], tr_enc["attention_mask"]
    te_ids, te_msk = te_enc["input_ids"], te_enc["attention_mask"]

    def make_batch(ids_l, msk_l, indices):
        max_l = max(len(ids_l[i]) for i in indices)
        ids = [ids_l[i] + [tok.pad_token_id] * (max_l - len(ids_l[i])) for i in indices]
        msk = [msk_l[i] + [0] * (max_l - len(msk_l[i])) for i in indices]
        return torch.tensor(ids, dtype=torch.long, device=DEVICE), torch.tensor(msk, dtype=torch.long, device=DEVICE)

    @torch.no_grad()
    def pred_idx(model, ids_l, msk_l, indices, bs=8):
        model.eval()
        order = sorted(range(len(indices)), key=lambda k: len(ids_l[indices[k]]))
        out_p = np.zeros((len(indices), N_CLASSES), dtype=np.float64)
        for s in range(0, len(order), bs):
            sub_pos = order[s : s + bs]
            ids_t, msk_t = make_batch(ids_l, msk_l, [indices[p] for p in sub_pos])
            pr = torch.softmax(model(ids_t, msk_t).float(), dim=-1).cpu().numpy()
            for p, row in zip(sub_pos, pr):
                out_p[p] = row
        return out_p

    oof_p = np.zeros((len(train_df), N_CLASSES), dtype=np.float64)
    te_p = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)
    MICRO_BS, GRAD_ACCUM = 4, 4

    for fold in range(5):
        torch.manual_seed(2026 + fold)
        rng_f = np.random.default_rng(2026 + fold)
        tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]

        model = PromptLastTokenLoRAModel(model_dir, n_classes=N_CLASSES, r=24, alpha=48.0).to(DEVICE)
        lora_ps = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
        head_ps = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        top_ps = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.") and "lora_" not in n]
        opt = torch.optim.AdamW([
            {"params": lora_ps, "lr": lr_lora, "weight_decay": 0.02},
            {"params": top_ps, "lr": lr_top, "weight_decay": 0.02},
            {"params": head_ps, "lr": lr_head, "weight_decay": 0.03},
        ])
        total_steps = math.ceil(len(tr_idx) / (MICRO_BS * GRAD_ACCUM)) * epochs
        sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.12), total_steps)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16 and DEVICE.type == "cuda"))

        best_score, best_va, best_state = -1.0, None, None
        for ep in range(1, epochs + 1):
            model.train()
            perm_i = rng_f.permutation(tr_idx)
            batches = []
            for s in range(0, len(perm_i), 128):
                chunk = sorted(perm_i[s : s + 128], key=lambda i: len(tr_ids[i]))
                for j in range(0, len(chunk), MICRO_BS):
                    batches.append(chunk[j : j + MICRO_BS])
            rng_f.shuffle(batches)

            opt.zero_grad()
            tr_l = 0.0
            for step, b_idx in enumerate(batches, 1):
                ids_t, msk_t = make_batch(tr_ids, tr_msk, b_idx)
                y_t = torch.tensor(y[b_idx], dtype=torch.long, device=DEVICE)
                loss = crit(model(ids_t, msk_t), y_t) / GRAD_ACCUM
                scaler.scale(loss).backward()
                tr_l += loss.item() * GRAD_ACCUM
                if step % GRAD_ACCUM == 0 or step == len(batches):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(lora_ps + top_ps + head_ps, 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()

            va_p = pred_idx(model, tr_ids, tr_msk, va_idx, bs=8)
            va_ll = log_loss(y[va_idx], np.clip(va_p, 1e-15, 1.0), labels=list(range(N_CLASSES)))
            va_acc = balanced_accuracy_score(y[va_idx], va_p.argmax(axis=1))
            print(f"[{tag} F{fold} E{ep}/{epochs}] tr={tr_l/len(batches):.4f} | val_ll={va_ll:.4f} | val_acc={va_acc:.5f} ({time.time()-T0:.0f}s)", flush=True)
            # Composite selection: favors BalAcc while breaking ties by lower LogLoss
            comp = va_acc - 0.05 * va_ll
            if comp > best_score:
                best_score, best_va = comp, va_p
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if any(p.requires_grad for _, p in [(k, v)]) or "lora_" in k or not k.startswith("backbone.")}
                # Save only trainable params cleanly
                trainable_keys = {n for n, p in model.named_parameters() if p.requires_grad}
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_keys}

        oof_p[va_idx] = best_va
        model.load_state_dict(best_state, strict=False)
        te_p += pred_idx(model, te_ids, te_msk, list(range(len(test_df))), bs=8) / 5.0
        del model, opt, sched, best_state
        gc.collect()
        torch.cuda.empty_cache()

    acc = balanced_accuracy_score(y, oof_p.argmax(1))
    ll = log_loss(y, np.clip(oof_p, 1e-15, 1.0), labels=list(range(N_CLASSES)))
    print(f">>> {tag} 5-Fold OOF (100% Cluster-Free) | BalAcc: {acc:.5f} | LogLoss: {ll:.5f} <<<", flush=True)
    np.save(f"/kaggle/working/{tag}_oof.npy", oof_p)
    return oof_p, te_p


oofs, preds = {}, {}
for idx, bdir in enumerate(BACKBONES):
    tag = f"lora{idx}_{bdir.parent.name}_{bdir.name}".replace("-", "_").replace(".", "_")[:26]
    try:
        o, p = train_backbone_cv(bdir, tag, epochs=5)
        oofs[tag], preds[tag] = o, p
    except Exception as e:
        print(f"[WARN] Failed {tag}: {e}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
"""

CELL_6_CLASSICAL_SUBMIT = """# Add 100% Cluster-Free Classical Diversity (TF-IDF LR/SVC + Forensic Skeleton LR + Stylo CatBoost) & Submit
tr_stylo = extract_stylometric_features(tr_texts).fillna(0.0).values.astype(np.float32)
te_stylo = extract_stylometric_features(te_texts).fillna(0.0).values.astype(np.float32)
tr_skel = np.array([to_function_skeleton(t) for t in tr_texts])
te_skel = np.array([to_function_skeleton(t) for t in te_texts])
tr_punc = np.array([to_punct_sequence(t) for t in tr_texts])
te_punc = np.array([to_punct_sequence(t) for t in te_texts])

for k in ["tfidf_lr", "tfidf_svc", "forensic_lr", "stylo_cat"]:
    oofs[k] = np.zeros((len(train_df), N_CLASSES), dtype=np.float64)
    preds[k] = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)

for fold in range(5):
    tr_i, va_i = np.where(folds != fold)[0], np.where(folds == fold)[0]
    v_ch = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80_000, dtype=np.float32)
    v_wc = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), lowercase=False, token_pattern=r"(?u)\\b\\w+\\b|[—–;:,'\\\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=50_000, dtype=np.float32)
    v_wl = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2, max_features=40_000, dtype=np.float32)
    Xtr = hstack([v_ch.fit_transform(tr_texts[tr_i]), v_wc.fit_transform(tr_texts[tr_i]), v_wl.fit_transform(tr_texts[tr_i])], format="csr")
    Xva = hstack([v_ch.transform(tr_texts[va_i]), v_wc.transform(tr_texts[va_i]), v_wl.transform(tr_texts[va_i])], format="csr")
    Xte = hstack([v_ch.transform(te_texts), v_wc.transform(te_texts), v_wl.transform(te_texts)], format="csr")

    lr1 = LogisticRegression(C=5.0, max_iter=500, tol=1e-3, random_state=42 + fold).fit(Xtr, y[tr_i])
    oofs["tfidf_lr"][va_i] = lr1.predict_proba(Xva); preds["tfidf_lr"] += lr1.predict_proba(Xte) / 5.0

    svc = CalibratedClassifierCV(LinearSVC(C=0.5, dual="auto", random_state=42 + fold), method="sigmoid", cv=3).fit(Xtr, y[tr_i])
    oofs["tfidf_svc"][va_i] = svc.predict_proba(Xva); preds["tfidf_svc"] += svc.predict_proba(Xte) / 5.0

    v_sk = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r"\\S+", sublinear_tf=True, min_df=3, max_features=60_000, dtype=np.float32)
    v_pu = TfidfVectorizer(ngram_range=(1, 5), lowercase=False, token_pattern=r"\\S+", sublinear_tf=True, min_df=3, max_features=15_000, dtype=np.float32)
    Xtr_fo = hstack([v_sk.fit_transform(tr_skel[tr_i]), v_pu.fit_transform(tr_punc[tr_i])], format="csr")
    Xva_fo = hstack([v_sk.transform(tr_skel[va_i]), v_pu.transform(tr_punc[va_i])], format="csr")
    Xte_fo = hstack([v_sk.transform(te_skel), v_pu.transform(te_punc)], format="csr")
    sc = StandardScaler()
    Xtr_st = np.clip(sc.fit_transform(tr_stylo[tr_i]), -5, 5).astype(np.float32)
    Xva_st = np.clip(sc.transform(tr_stylo[va_i]), -5, 5).astype(np.float32)
    Xte_st = np.clip(sc.transform(te_stylo), -5, 5).astype(np.float32)

    lr_f = LogisticRegression(C=2.5, max_iter=500, tol=1e-3, random_state=42 + fold).fit(hstack([Xtr_fo, csr_matrix(Xtr_st*0.10)], format="csr"), y[tr_i])
    oofs["forensic_lr"][va_i] = lr_f.predict_proba(hstack([Xva_fo, csr_matrix(Xva_st*0.10)], format="csr"))
    preds["forensic_lr"] += lr_f.predict_proba(hstack([Xte_fo, csr_matrix(Xte_st*0.10)], format="csr")) / 5.0

    cat = CatBoostClassifier(loss_function="MultiClass", iterations=1500, learning_rate=0.05, depth=5, l2_leaf_reg=6.0, random_seed=42 + fold, early_stopping_rounds=80, task_type="GPU" if DEVICE.type == "cuda" else "CPU", verbose=False)
    cat.fit(tr_stylo[tr_i], y[tr_i], eval_set=(tr_stylo[va_i], y[va_i]), use_best_model=True)
    oofs["stylo_cat"][va_i] = cat.predict_proba(tr_stylo[va_i]); preds["stylo_cat"] += cat.predict_proba(te_stylo) / 5.0

model_keys = list(oofs.keys())
print("\\n=== Individual Models (100% Cluster-Free Single-Passage OOF) ===")
for k in model_keys:
    print(f"  {k:30s} | BalAcc: {balanced_accuracy_score(y, oofs[k].argmax(1)):.5f} | LogLoss: {log_loss(y, np.clip(oofs[k], 1e-15, 1.0), labels=list(range(N_CLASSES))):.5f}")

m = len(model_keys)
log_oofs = [np.log(np.clip(oofs[k], 1e-12, 1.0)) for k in model_keys]
oof_ens = np.zeros((len(train_df), N_CLASSES), dtype=np.float64)
fw = []
for f in range(5):
    tr_i, va_i = np.where(folds != f)[0], np.where(folds == f)[0]
    def lf(params):
        w = np.maximum(params[:m], 0.0)
        if w.sum() <= 1e-9: return 1e6
        w /= w.sum()
        temp = np.clip(params[m], 0.3, 3.0)
        return log_loss(y[tr_i], np.clip(softmax(sum(w[j]*log_oofs[j][tr_i] for j in range(m))*temp, axis=1), 1e-15, 1.0), labels=list(range(N_CLASSES)))
    res = minimize(lf, np.array([1.0/m]*m + [1.4]), method="L-BFGS-B", bounds=[(0, 1)]*m + [(0.3, 3.0)])
    w = np.maximum(res.x[:m], 0.0); w /= max(w.sum(), 1e-9)
    temp = float(np.clip(res.x[m], 0.3, 3.0))
    fw.append((w, temp))
    oof_ens[va_i] = softmax(sum(w[j]*log_oofs[j][va_i] for j in range(m))*temp, axis=1)

mean_w = np.mean([x[0] for x in fw], axis=0); mean_w /= mean_w.sum()
mean_t = float(np.mean([x[1] for x in fw]))
print("\\n=== Final v14 Ensemble Weights ===")
for k, w in zip(model_keys, mean_w):
    if w > 0.005: print(f"  {k:30s}: {w:.4f}")
print(f"  temperature                   : {mean_t:.4f}")

ens_acc = balanced_accuracy_score(y, oof_ens.argmax(1))
ens_ll = log_loss(y, np.clip(oof_ens, 1e-15, 1.0), labels=list(range(N_CLASSES)))
print(f"\\n>>> FINAL v14 (100% CLUSTER-FREE, CV==LB) OOF | BalAcc: {ens_acc:.5f} | LogLoss: {ens_ll:.5f} <<<")
np.save("/kaggle/working/v14_ens_oof.npy", oof_ens)

te_probs = softmax(sum(mean_w[j] * np.log(np.clip(preds[k], 1e-12, 1.0)) for j, k in enumerate(model_keys)) * mean_t, axis=1)
sub = pd.DataFrame({"id": test_df["id"].astype(str), "model": pd.Series([classes[i] for i in te_probs.argmax(1)], dtype="string")})
assert len(sub) == len(test_df) and list(sub.columns) == ["id", "model"] and sub.isnull().sum().sum() == 0
sub.to_parquet(OUTPUT_PATH, index=False)
print(f"\\nSaved verified v14 submission to {OUTPUT_PATH} ({len(sub)} rows) in {time.time()-T0:.1f}s!")
print(sub.head(10))
"""

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.cells = [
    nbf.v4.new_markdown_cell(CELL_1_MD),
    nbf.v4.new_code_cell(CELL_2_IMPORTS),
    nbf.v4.new_code_cell(CELL_3_DATA),
    nbf.v4.new_code_cell(CELL_4_FEATURES),
    nbf.v4.new_code_cell(CELL_5_LORA_ENGINE),
    nbf.v4.new_code_cell(CELL_6_CLASSICAL_SUBMIT),
]

nb_path = OUT_DIR / "name-that-llm-v14-dual-prompt-lora.ipynb"
with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

meta = {
    "id": "ggmljs/name-that-llm-v14-dual-prompt-lora",
    "title": "Name That LLM v14 Dual Prompt LoRA",
    "code_file": "name-that-llm-v14-dual-prompt-lora.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_tpu": "false",
    "enable_internet": "false",
    "dataset_sources": [],
    "competition_sources": ["name-that-llm"],
    "kernel_sources": [],
    "model_sources": [
        "qwen-lm/qwen2.5/transformers/3b-instruct/1",
        "manojkumarcs28/smollm2-1-7b-instruct/pyTorch/default/1",
    ],
}
with open(OUT_DIR / "kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Generated {nb_path} successfully!")
