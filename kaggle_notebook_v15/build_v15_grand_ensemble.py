"""Build v15 Kaggle GPU Notebook: 100% Cluster-Free Grand Super-Ensemble (Target ~0.50+ CV == LB!).

Combines ALL winning orthogonal components in one self-contained ~5.5h Tesla T4 notebook:
  Part A (~20 min): 5 Orthogonal Multi-Layer LLMs (Qwen2.5-7B, Qwen2.5-3B, Qwen2.5-1.5B-Inst,
                    SmolLM2-1.7B-Inst, Phi-3.5-mini-inst) -> 6 early/mid depths + 24 PPL/rank features each.
  Part B (~2.3h)  : SmolLM2-1.7B-Instruct Prompt-Framed Last-Token 8-Depth LoRA (0.4008 single!).
  Part C (~2.5h)  : Qwen2.5-3B Base Multi-Layer Full-Block LoRA (0.3975 single, complementary Base!).
  Part D (~15 min): 5-LLM SuperGatedMLP (5-seed Linear+Cosine) + GPU CatBoost + LightGBM
                    + Per-LLM LRs + Multi-Granularity TF-IDF (LR/SVC) + Forensic Stylometry LR.
  Part E          : Nested-CV Log-Prob Grand Ensemble (14 models) -> direct argmax (CV == LB!).
"""
import json
import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_notebook"))
from build_notebook import CELL_4_FEATURES
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_notebook_v13"))
from build_v13_super_clusterfree import CELL_2_IMPORTS, CELL_5_PART_A_EXTRACT

OUT_DIR = Path("kaggle_notebook_v15")
OUT_DIR.mkdir(exist_ok=True)

CELL_1_MD = """# Name That LLM — v15: 100% Cluster-Free 14-Model Grand Super-Ensemble

**All Proven Winning Families Unified (Zero CV-LB Gap):**
1. **5 Orthogonal Multi-Layer Frozen LLMs** (`Qwen2.5-7B`, `Qwen2.5-3B`, `Qwen2.5-1.5B-Instruct`, `SmolLM2-1.7B-Instruct`, `Phi-3.5-mini-instruct`) — 6 early/mid depths + 24 token-level PPL/entropy/rank features + Cross-LLM PPL ratios.
2. **Fine-Tuned Backbone #1**: `SmolLM2-1.7B-Instruct` Prompt-Framed Last-Token + 8-Depth Attention LoRA (`r=24`, Llama 49K BPE).
3. **Fine-Tuned Backbone #2**: `Qwen2.5-3B` Base Multi-Layer Full-Block LoRA (`r=16`, Qwen 152K BPE).
4. **Neural + GBDT + Forensic/Lexical Diversity**: 5-seed `SuperGatedMLP`, GPU CatBoost, LightGBM, Multi-Granularity TF-IDF (LR & Calibrated SVC), Topic-Invariant Forensic Stylometry LR.
5. **Nested-CV Log-Prob Grand Ensemble** -> direct `argmax` (`CV == LB`) -> `/kaggle/working/submission.parquet`.
"""

CELL_3_PATHS_V15 = """DATA_DIR = Path("/kaggle/input/name-that-llm")
if not DATA_DIR.exists():
    for cand in [Path("/kaggle/input/competitions/name-that-llm"), Path("data")]:
        if cand.exists():
            DATA_DIR = cand
            break

MODEL_DIRS = []
seen = set()
for cfg in sorted(Path("/kaggle/input").rglob("config.json")):
    parent = cfg.parent
    if (any(parent.glob("*.safetensors")) or any(parent.glob("*.bin"))) and str(parent) not in seen:
        seen.add(str(parent))
        MODEL_DIRS.append(parent)
assert len(MODEL_DIRS) > 0, "No mounted LLM weights found!"

SMOLLM_DIR, QWEN3B_DIR = None, None
for md in MODEL_DIRS:
    s = str(md).lower()
    if "smollm" in s:
        SMOLLM_DIR = md
    elif "qwen2.5" in s and "/3b/" in s:
        QWEN3B_DIR = md

OUTPUT_PATH = Path("/kaggle/working/submission.parquet")
print(f"DATA_DIR   : {DATA_DIR} | Mounted LLMs: {len(MODEL_DIRS)}")
for i, md in enumerate(MODEL_DIRS):
    print(f"  [{i}] {md}")
print(f"LoRA #1 (SmolLM2): {SMOLLM_DIR}")
print(f"LoRA #2 (Qwen3B) : {QWEN3B_DIR}")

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

CELL_6_DUAL_LORA = """# Part B & C: Dual Orthogonal Fine-Tuned LoRA Backbones (SmolLM2-1.7B-Instruct + Qwen2.5-3B Base)
class LoRALinear(nn.Module):
    def __init__(self, base_layer: nn.Linear, r: int = 24, alpha: float = 48.0, dropout: float = 0.08):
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


def inject_full_lora(backbone: nn.Module, n_layers: int, r: int = 24, alpha: float = 48.0, start_frac: float = 0.25):
    for p in backbone.parameters():
        p.requires_grad = False
    lora_start = max(2, int(round(n_layers * start_frac)))
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    n_rep = 0
    for name, module in list(backbone.named_modules()):
        lidx = None
        for part in name.split("."):
            if part.isdigit():
                lidx = int(part)
                break
        if lidx is None or lidx < lora_start:
            continue
        for cn, ch in list(module.named_children()):
            if cn in targets and isinstance(ch, nn.Linear):
                setattr(module, cn, LoRALinear(ch, r=r, alpha=alpha, dropout=0.08))
                n_rep += 1
    return n_rep


class DualPoolLoRAModel(nn.Module):
    def __init__(self, model_dir: Path, n_classes: int = 18, r: int = 24, alpha: float = 48.0, use_last_token: bool = True):
        super().__init__()
        self.use_last_token = use_last_token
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
        fracs = [0.20, 0.32, 0.44, 0.56, 0.68, 0.80, 0.90, 1.00] if use_last_token else [0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.78, 0.90]
        self.tap_layers = sorted(list({max(2, int(round(n_layers * f))) for f in fracs}))
        n_rep = inject_full_lora(self.backbone, n_layers, r=r, alpha=alpha, start_frac=0.25)

        H = self.backbone.config.hidden_size
        self.w_a = nn.Parameter(torch.zeros(len(self.tap_layers)))
        self.w_b = nn.Parameter(torch.zeros(len(self.tap_layers)))
        self.attn_pool = nn.Sequential(nn.Linear(H, 256), nn.Tanh(), nn.Linear(256, 1))
        self.norm = nn.LayerNorm(H * 2)
        self.dropouts = nn.ModuleList([nn.Dropout(p) for p in [0.1, 0.2, 0.3, 0.4, 0.5]])
        self.fc = nn.Linear(H * 2, n_classes)

    def forward(self, input_ids, attention_mask):
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE, enabled=(DEVICE.type == "cuda")):
            hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True, use_cache=False).hidden_states
        wa = torch.softmax(self.w_a, dim=0)
        wb = torch.softmax(self.w_b, dim=0)
        seq_h = sum(wb[i] * hs[lid].float() for i, lid in enumerate(self.tap_layers))
        sc = self.attn_pool(seq_h).squeeze(-1).masked_fill(attention_mask == 0, -1e4)
        attn_h = (seq_h * torch.softmax(sc, dim=-1).unsqueeze(-1)).sum(dim=1)
        if self.use_last_token:
            last_idx = (attention_mask.sum(dim=1) - 1).clamp(min=0)
            b_ar = torch.arange(input_ids.size(0), device=input_ids.device)
            first_h = sum(wa[i] * hs[lid][b_ar, last_idx, :].float() for i, lid in enumerate(self.tap_layers))
        else:
            mask = attention_mask.unsqueeze(-1).float()
            h_m = sum(wa[i] * hs[lid].float() for i, lid in enumerate(self.tap_layers))
            first_h = (h_m * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        feat = self.norm(torch.cat([first_h, attn_h], dim=-1))
        return sum(self.fc(d(feat)) for d in self.dropouts) / len(self.dropouts)


def run_lora_cv(model_dir: Path, tag: str, use_prompt: bool, r: int, alpha: float, lr_lora: float, epochs: int = 4, seed_base: int = 42):
    print(f"\\n=== Training {tag} (use_prompt={use_prompt}, r={r}, lr={lr_lora}, ep={epochs}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    def fmt(t):
        if use_prompt:
            return f"Identify the exact LLM that wrote this passage based on prose style, syntax, and punctuation.\\n\\nPassage:\\n{t}\\n\\nAuthor model:"
        return t

    tr_enc = tok([fmt(t) for t in tr_texts], truncation=True, max_length=368, padding=False)
    te_enc = tok([fmt(t) for t in te_texts], truncation=True, max_length=368, padding=False)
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
        torch.manual_seed(seed_base + fold)
        rng_f = np.random.default_rng(seed_base + fold)
        tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]

        model = DualPoolLoRAModel(model_dir, n_classes=N_CLASSES, r=r, alpha=alpha, use_last_token=use_prompt).to(DEVICE)
        lora_ps = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
        head_ps = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
        opt = torch.optim.AdamW([
            {"params": lora_ps, "lr": lr_lora, "weight_decay": 0.02},
            {"params": head_ps, "lr": lr_lora * 8.0, "weight_decay": 0.03},
        ])
        total_steps = math.ceil(len(tr_idx) / (MICRO_BS * GRAD_ACCUM)) * epochs
        sched = get_cosine_schedule_with_warmup(opt, int(total_steps * 0.12), total_steps)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16 and DEVICE.type == "cuda"))

        best_comp, best_va, best_state = -1e9, None, None
        trainable_keys = {n for n, p in model.named_parameters() if p.requires_grad}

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
                    torch.nn.utils.clip_grad_norm_(lora_ps + head_ps, 1.0)
                    scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()

            va_p = pred_idx(model, tr_ids, tr_msk, va_idx, bs=8)
            va_ll = log_loss(y[va_idx], np.clip(va_p, 1e-15, 1.0), labels=list(range(N_CLASSES)))
            va_acc = balanced_accuracy_score(y[va_idx], va_p.argmax(1))
            print(f"[{tag} F{fold} E{ep}/{epochs}] tr={tr_l/len(batches):.4f} | val_ll={va_ll:.4f} | val_acc={va_acc:.5f} ({time.time()-T0:.0f}s)", flush=True)
            comp = va_acc - 0.06 * va_ll
            if comp > best_comp:
                best_comp, best_va = comp, va_p
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_keys}

        oof_p[va_idx] = best_va
        model.load_state_dict(best_state, strict=False)
        te_p += pred_idx(model, te_ids, te_msk, list(range(len(test_df))), bs=8) / 5.0
        del model, opt, sched, best_state
        gc.collect()
        torch.cuda.empty_cache()

    print(f">>> {tag} 5-Fold OOF | BalAcc: {balanced_accuracy_score(y, oof_p.argmax(1)):.5f} | LL: {log_loss(y, np.clip(oof_p, 1e-15, 1)):.5f} <<<", flush=True)
    return oof_p, te_p


lora_oofs, lora_preds = {}, {}
if SMOLLM_DIR is not None:
    o, p = run_lora_cv(SMOLLM_DIR, "smollm2_prompt_lora", use_prompt=True, r=24, alpha=48.0, lr_lora=8e-5, epochs=5, seed_base=2026)
    lora_oofs["smollm2_prompt_lora"], lora_preds["smollm2_prompt_lora"] = o, p
if QWEN3B_DIR is not None:
    o, p = run_lora_cv(QWEN3B_DIR, "qwen3b_base_lora", use_prompt=False, r=16, alpha=32.0, lr_lora=1.0e-4, epochs=4, seed_base=42)
    lora_oofs["qwen3b_base_lora"], lora_preds["qwen3b_base_lora"] = o, p
"""

CELL_7_GRAND_ENSEMBLE = """# Part D & E: 5-LLM Multi-Layer Heads + GBDTs + TF-IDF/Forensic + 14-Model Grand Super-Ensemble -> submission.parquet
class SuperGatedMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 18, hidden: int = 640, dropout: float = 0.45):
        super().__init__()
        self.in_drop = nn.Dropout(0.20)
        self.proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.res1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.res2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.fc = nn.Linear(hidden, n_classes)
        self.cos_w = nn.Parameter(torch.randn(n_classes, hidden) * 0.02)
        self.cos_scale = nn.Parameter(torch.tensor(12.0))

    def forward(self, x):
        h = self.proj(self.in_drop(x))
        h = h + 0.5 * self.res1(h)
        h = h + 0.5 * self.res2(h)
        return 0.5 * (self.fc(h) + F.linear(F.normalize(h, dim=-1), F.normalize(self.cos_w, dim=-1)) * self.cos_scale)


def make_cross_llm_ppl_ratios(ppl_list):
    if len(ppl_list) < 2:
        return np.zeros((len(ppl_list[0]), 0), dtype=np.float32)
    cols = []
    for i in range(len(ppl_list)):
        for j in range(i + 1, len(ppl_list)):
            nll_i, nll_j = ppl_list[i][:, 0], ppl_list[j][:, 0]
            ent_i, ent_j = ppl_list[i][:, 11], ppl_list[j][:, 11]
            top1_i, top1_j = ppl_list[i][:, 15], ppl_list[j][:, 15]
            cols.extend([nll_i - nll_j, nll_i / np.clip(nll_j, 0.1, None), ent_i - ent_j, top1_i - top1_j])
    return np.column_stack(cols).astype(np.float32)


def norm_global_layers(tr_e, va_e, te_e):
    tr_p, va_p, te_p = [], [], []
    for ti in range(tr_e.shape[1]):
        A_tr, A_va, A_te = tr_e[:, ti].astype(np.float32), va_e[:, ti].astype(np.float32), te_e[:, ti].astype(np.float32)
        m = A_tr.mean(axis=0, keepdims=True)
        tr_p.append(normalize(A_tr - m, norm="l2", axis=1))
        va_p.append(normalize(A_va - m, norm="l2", axis=1))
        te_p.append(normalize(A_te - m, norm="l2", axis=1))
    return np.hstack(tr_p), np.hstack(va_p), np.hstack(te_p)


tr_stylo = extract_stylometric_features(tr_texts).fillna(0.0).values.astype(np.float32)
te_stylo = extract_stylometric_features(te_texts).fillna(0.0).values.astype(np.float32)
tr_skel = np.array([to_function_skeleton(t) for t in tr_texts])
te_skel = np.array([to_function_skeleton(t) for t in te_texts])
tr_punc = np.array([to_punct_sequence(t) for t in tr_texts])
te_punc = np.array([to_punct_sequence(t) for t in te_texts])

per_llm_keys = [f"lr_{f['tag']}" for f in llm_feats]
model_keys = list(lora_oofs.keys()) + ["tfidf_lr", "tfidf_svc", "forensic_lr"] + per_llm_keys + [
    "fused_lr", "fused_super_mlp", "fused_cat", "fused_lgb"
]
oofs = {k: np.zeros((len(train_df), N_CLASSES), dtype=np.float64) for k in model_keys}
preds = {k: np.zeros((len(test_df), N_CLASSES), dtype=np.float64) for k in model_keys}
for k in lora_oofs:
    oofs[k], preds[k] = lora_oofs[k], lora_preds[k]

for fold in range(5):
    tr_idx, va_idx = np.where(folds != fold)[0], np.where(folds == fold)[0]

    v_ch = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80_000, dtype=np.float32)
    v_wc = TfidfVectorizer(analyzer="word", ngram_range=(1, 3), lowercase=False, token_pattern=r"(?u)\\b\\w+\\b|[—–;:,'\\\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=50_000, dtype=np.float32)
    v_wl = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2, max_features=40_000, dtype=np.float32)
    Xtr_tf = hstack([v_ch.fit_transform(tr_texts[tr_idx]), v_wc.fit_transform(tr_texts[tr_idx]), v_wl.fit_transform(tr_texts[tr_idx])], format="csr")
    Xva_tf = hstack([v_ch.transform(tr_texts[va_idx]), v_wc.transform(tr_texts[va_idx]), v_wl.transform(tr_texts[va_idx])], format="csr")
    Xte_tf = hstack([v_ch.transform(te_texts), v_wc.transform(te_texts), v_wl.transform(te_texts)], format="csr")

    lr1 = LogisticRegression(C=5.0, max_iter=500, tol=1e-3, random_state=42 + fold).fit(Xtr_tf, y[tr_idx])
    oofs["tfidf_lr"][va_idx] = lr1.predict_proba(Xva_tf); preds["tfidf_lr"] += lr1.predict_proba(Xte_tf) / 5.0

    svc = CalibratedClassifierCV(LinearSVC(C=0.5, dual="auto", random_state=42 + fold), method="sigmoid", cv=3).fit(Xtr_tf, y[tr_idx])
    oofs["tfidf_svc"][va_idx] = svc.predict_proba(Xva_tf); preds["tfidf_svc"] += svc.predict_proba(Xte_tf) / 5.0

    v_sk = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r"\\S+", sublinear_tf=True, min_df=3, max_features=60_000, dtype=np.float32)
    v_pu = TfidfVectorizer(ngram_range=(1, 5), lowercase=False, token_pattern=r"\\S+", sublinear_tf=True, min_df=3, max_features=15_000, dtype=np.float32)
    Xtr_fo = hstack([v_sk.fit_transform(tr_skel[tr_idx]), v_pu.fit_transform(tr_punc[tr_idx])], format="csr")
    Xva_fo = hstack([v_sk.transform(tr_skel[va_idx]), v_pu.transform(tr_punc[va_idx])], format="csr")
    Xte_fo = hstack([v_sk.transform(te_skel), v_pu.transform(te_punc)], format="csr")

    sc_st = StandardScaler()
    Xtr_st = np.clip(sc_st.fit_transform(tr_stylo[tr_idx]), -5, 5).astype(np.float32)
    Xva_st = np.clip(sc_st.transform(tr_stylo[va_idx]), -5, 5).astype(np.float32)
    Xte_st = np.clip(sc_st.transform(te_stylo), -5, 5).astype(np.float32)

    lr_fo = LogisticRegression(C=2.5, max_iter=500, tol=1e-3, random_state=42 + fold).fit(hstack([Xtr_fo, csr_matrix(Xtr_st * 0.10)], format="csr"), y[tr_idx])
    oofs["forensic_lr"][va_idx] = lr_fo.predict_proba(hstack([Xva_fo, csr_matrix(Xva_st * 0.10)], format="csr"))
    preds["forensic_lr"] += lr_fo.predict_proba(hstack([Xte_fo, csr_matrix(Xte_st * 0.10)], format="csr")) / 5.0

    svd_tf = TruncatedSVD(n_components=96, random_state=42 + fold)
    Ztr_tf = normalize(svd_tf.fit_transform(Xtr_tf).astype(np.float32), norm="l2", axis=1)
    Zva_tf = normalize(svd_tf.transform(Xva_tf).astype(np.float32), norm="l2", axis=1)
    Zte_tf = normalize(svd_tf.transform(Xte_tf).astype(np.float32), norm="l2", axis=1)

    svd_fo = TruncatedSVD(n_components=48, random_state=42 + fold)
    Ztr_fo = normalize(svd_fo.fit_transform(Xtr_fo).astype(np.float32), norm="l2", axis=1)
    Zva_fo = normalize(svd_fo.transform(Xva_fo).astype(np.float32), norm="l2", axis=1)
    Zte_fo = normalize(svd_fo.transform(Xte_fo).astype(np.float32), norm="l2", axis=1)

    tr_fused, va_fused, te_fused = [Xtr_st * 0.12, Ztr_tf, Ztr_fo * 0.8], [Xva_st * 0.12, Zva_tf, Zva_fo * 0.8], [Xte_st * 0.12, Zte_tf, Zte_fo * 0.8]
    tr_tab, va_tab, te_tab = [tr_stylo[tr_idx]], [tr_stylo[va_idx]], [te_stylo]
    tr_ppls, va_ppls, te_ppls = [], [], []

    for fobj in llm_feats:
        Etr, Eva, Ete = norm_global_layers(fobj["tr_e"][tr_idx], fobj["tr_e"][va_idx], fobj["te_e"])
        ptr, pva, pte = fobj["tr_p"][tr_idx], fobj["tr_p"][va_idx], fobj["te_p"]
        tr_ppls.append(ptr); va_ppls.append(pva); te_ppls.append(pte)

        sc_p = StandardScaler()
        P_tr = np.clip(sc_p.fit_transform(ptr), -5, 5).astype(np.float32)
        P_va = np.clip(sc_p.transform(pva), -5, 5).astype(np.float32)
        P_te = np.clip(sc_p.transform(pte), -5, 5).astype(np.float32)

        key = f"lr_{fobj['tag']}"
        clf_l = LogisticRegression(C=1.5, max_iter=800, tol=1e-3, random_state=42 + fold).fit(np.hstack([Etr, P_tr * 0.18]), y[tr_idx])
        oofs[key][va_idx] = clf_l.predict_proba(np.hstack([Eva, P_va * 0.18]))
        preds[key] += clf_l.predict_proba(np.hstack([Ete, P_te * 0.18])) / 5.0

        svd_l = TruncatedSVD(n_components=384, random_state=42 + fold)
        S_tr = normalize(svd_l.fit_transform(Etr).astype(np.float32), norm="l2", axis=1)
        S_va = normalize(svd_l.transform(Eva).astype(np.float32), norm="l2", axis=1)
        S_te = normalize(svd_l.transform(Ete).astype(np.float32), norm="l2", axis=1)
        tr_fused.extend([S_tr * 1.5, P_tr * 0.18]); va_fused.extend([S_va * 1.5, P_va * 0.18]); te_fused.extend([S_te * 1.5, P_te * 0.18])
        tr_tab.extend([ptr, S_tr[:, :48]]); va_tab.extend([pva, S_va[:, :48]]); te_tab.extend([pte, S_te[:, :48]])

    if len(llm_feats) >= 2:
        r_tr, r_va, r_te = make_cross_llm_ppl_ratios(tr_ppls), make_cross_llm_ppl_ratios(va_ppls), make_cross_llm_ppl_ratios(te_ppls)
        sc_r = StandardScaler()
        tr_fused.append(np.clip(sc_r.fit_transform(r_tr), -5, 5).astype(np.float32) * 0.25)
        va_fused.append(np.clip(sc_r.transform(r_va), -5, 5).astype(np.float32) * 0.25)
        te_fused.append(np.clip(sc_r.transform(r_te), -5, 5).astype(np.float32) * 0.25)
        tr_tab.append(r_tr); va_tab.append(r_va); te_tab.append(r_te)

    Xtr_all, Xva_all, Xte_all = np.hstack(tr_fused).astype(np.float32), np.hstack(va_fused).astype(np.float32), np.hstack(te_fused).astype(np.float32)
    lr_f = LogisticRegression(C=2.0, max_iter=1000, tol=1e-3, random_state=42 + fold).fit(Xtr_all, y[tr_idx])
    oofs["fused_lr"][va_idx] = lr_f.predict_proba(Xva_all); preds["fused_lr"] += lr_f.predict_proba(Xte_all) / 5.0

    Xtr_t, ytr_t = torch.tensor(Xtr_all, device=DEVICE), torch.tensor(y[tr_idx], dtype=torch.long, device=DEVICE)
    Xva_t, Xte_t = torch.tensor(Xva_all, device=DEVICE), torch.tensor(Xte_all, device=DEVICE)
    p_va_mlp, p_te_mlp = np.zeros((len(va_idx), N_CLASSES)), np.zeros((len(test_df), N_CLASSES))
    for s in range(5):
        torch.manual_seed(100 + fold * 10 + s)
        m = SuperGatedMLP(Xtr_all.shape[1], n_classes=N_CLASSES, hidden=640, dropout=0.45).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.2e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_ll, best_va, best_te = 1e9, None, None
        for ep in range(50):
            m.train()
            perm_t = torch.randperm(len(Xtr_all), device=DEVICE)
            for i in range(0, len(Xtr_all), 64):
                idx = perm_t[i:i+64]
                opt.zero_grad(); crit(m(Xtr_t[idx]), ytr_t[idx]).backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad(): pr_va = torch.softmax(m(Xva_t), dim=-1).cpu().numpy()
            ll = log_loss(y[va_idx], np.clip(pr_va, 1e-15, 1.0), labels=list(range(N_CLASSES)))
            if ll < best_ll:
                best_ll, best_va = ll, pr_va
                with torch.no_grad(): best_te = torch.softmax(m(Xte_t), dim=-1).cpu().numpy()
        p_va_mlp += best_va / 5.0; p_te_mlp += best_te / 5.0
    oofs["fused_super_mlp"][va_idx] = p_va_mlp; preds["fused_super_mlp"] += p_te_mlp / 5.0

    Xtr_tab, Xva_tab, Xte_tab = np.hstack(tr_tab), np.hstack(va_tab), np.hstack(te_tab)
    cat = CatBoostClassifier(loss_function="MultiClass", iterations=1800, learning_rate=0.05, depth=5, l2_leaf_reg=6.0, random_seed=42 + fold, early_stopping_rounds=80, task_type="GPU" if DEVICE.type == "cuda" else "CPU", verbose=False)
    cat.fit(Xtr_tab, y[tr_idx], eval_set=(Xva_tab, y[va_idx]), use_best_model=True)
    oofs["fused_cat"][va_idx] = cat.predict_proba(Xva_tab); preds["fused_cat"] += cat.predict_proba(Xte_tab) / 5.0

    m_lgb = lgb.LGBMClassifier(objective="multiclass", num_class=N_CLASSES, n_estimators=1500, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.45, reg_alpha=1.0, reg_lambda=5.0, random_state=42 + fold, n_jobs=-1, verbose=-1)
    m_lgb.fit(Xtr_tab, y[tr_idx], eval_set=[(Xva_tab, y[va_idx])], callbacks=[lgb.early_stopping(60, verbose=False)])
    oofs["fused_lgb"][va_idx] = m_lgb.predict_proba(Xva_tab); preds["fused_lgb"] += m_lgb.predict_proba(Xte_tab) / 5.0
    print(f"Part D Fold {fold} done ({time.time()-T0:.1f}s)", flush=True)

print("\\n=== Individual Models (100% Cluster-Free Single-Passage OOF) ===")
for k in model_keys:
    print(f"  {k:32s} | BalAcc: {balanced_accuracy_score(y, oofs[k].argmax(1)):.5f} | LogLoss: {log_loss(y, np.clip(oofs[k], 1e-15, 1.0), labels=list(range(N_CLASSES))):.5f}")

m = len(model_keys)
log_oofs = [np.log(np.clip(oofs[k], 1e-12, 1.0)) for k in model_keys]
oof_ens = np.zeros((len(train_df), N_CLASSES), dtype=np.float64)
fw = []
for f in range(5):
    tr_i, va_i = np.where(folds != f)[0], np.where(folds == f)[0]
    def loss_fn(params):
        w = np.maximum(params[:m], 0.0)
        if w.sum() <= 1e-9: return 1e6
        w /= w.sum()
        temp = np.clip(params[m], 0.3, 3.0)
        return log_loss(y[tr_i], np.clip(softmax(sum(w[j]*log_oofs[j][tr_i] for j in range(m))*temp, axis=1), 1e-15, 1.0), labels=list(range(N_CLASSES)))
    res = minimize(loss_fn, np.array([1.0/m]*m + [1.5]), method="L-BFGS-B", bounds=[(0, 1)]*m + [(0.3, 3.0)])
    w = np.maximum(res.x[:m], 0.0); w /= max(w.sum(), 1e-9)
    temp = float(np.clip(res.x[m], 0.3, 3.0))
    fw.append((w, temp))
    oof_ens[va_i] = softmax(sum(w[j]*log_oofs[j][va_i] for j in range(m))*temp, axis=1)

mean_w = np.mean([x[0] for x in fw], axis=0); mean_w /= mean_w.sum()
mean_t = float(np.mean([x[1] for x in fw]))
print("\\n=== Final v15 Grand Super-Ensemble Weights ===")
for k, w in zip(model_keys, mean_w):
    if w > 0.005: print(f"  {k:32s}: {w:.4f}")
print(f"  temperature                     : {mean_t:.4f}")

ens_acc = balanced_accuracy_score(y, oof_ens.argmax(axis=1))
ens_ll = log_loss(y, np.clip(oof_ens, 1e-15, 1.0), labels=list(range(N_CLASSES)))
print(f"\\n>>> FINAL v15 (100% CLUSTER-FREE, CV==LB) OOF | BalAcc: {ens_acc:.5f} | LogLoss: {ens_ll:.5f} <<<")
np.save("/kaggle/working/v15_ens_oof.npy", oof_ens)

te_probs = softmax(sum(mean_w[j] * np.log(np.clip(preds[k], 1e-12, 1.0)) for j, k in enumerate(model_keys)) * mean_t, axis=1)
sub = pd.DataFrame({"id": test_df["id"].astype(str), "model": pd.Series([classes[i] for i in te_probs.argmax(axis=1)], dtype="string")})
assert len(sub) == len(test_df) and list(sub.columns) == ["id", "model"] and sub.isnull().sum().sum() == 0
sub.to_parquet(OUTPUT_PATH, index=False)
print(f"\\nSaved verified v15 submission to {OUTPUT_PATH} ({len(sub)} rows) in {time.time()-T0:.1f}s!")
print(sub.head(10))
"""

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.cells = [
    nbf.v4.new_markdown_cell(CELL_1_MD),
    nbf.v4.new_code_cell(CELL_2_IMPORTS),
    nbf.v4.new_code_cell(CELL_3_PATHS_V15),
    nbf.v4.new_code_cell(CELL_4_FEATURES),
    nbf.v4.new_code_cell(CELL_5_PART_A_EXTRACT),
    nbf.v4.new_code_cell(CELL_6_DUAL_LORA),
    nbf.v4.new_code_cell(CELL_7_GRAND_ENSEMBLE),
]

nb_path = OUT_DIR / "name-that-llm-v15-grand-ensemble.ipynb"
with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

meta = {
    "id": "ggmljs/name-that-llm-v15-grand-ensemble",
    "title": "Name That LLM v15 Grand Ensemble",
    "code_file": "name-that-llm-v15-grand-ensemble.ipynb",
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
        "qwen-lm/qwen2.5/transformers/7b/1",
        "qwen-lm/qwen2.5/transformers/3b/1",
        "qwen-lm/qwen2.5/transformers/1.5b-instruct/1",
        "manojkumarcs28/smollm2-1-7b-instruct/pyTorch/default/1",
        "Microsoft/phi-3/pyTorch/phi-3.5-mini-instruct/2",
    ],
}
with open(OUT_DIR / "kernel-metadata.json", "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Generated {nb_path} successfully!")
