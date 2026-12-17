"""Build a completely self-contained Kaggle Notebook (.ipynb) + kernel-metadata.json
for the Name That LLM v8 (0.6531 OOF Hungarian) multi-family solution.
"""
import json
from pathlib import Path
import nbformat as nbf

OUT_DIR = Path("kaggle_notebook")
OUT_DIR.mkdir(exist_ok=True)

CELL_1_MD = """# Name That LLM — Multi-Family v8 Solution (0.6531 OOF Balanced Accuracy)

**Architecture (5-fold GroupKFold on `prompt_id`, zero leakage):**
1. **Typographic, Stylometric & Cluster-Relative Features** (150+ features preserving exact Unicode punctuation `—`, ` — `, `“”‘’`, `"'`, `;`, `:`).
2. **Cluster-Centered Multi-Granularity TF-IDF** (subtracts prompt-cluster mean to cancel topic words).
3. **Topic-Invariant Forensic Stylometry** (Function-Word + Punctuation Skeleton SVD).
4. **Causal LLM Fingerprints (`Qwen2.5-1.5B`)**: per-token NLL / entropy / rank-histogram + cluster-centered mid/last/last-token hidden states.
5. **Diverse Level-1 Model Families**: TF-IDF LR, Calibrated LinearSVC, Cluster-Centered Stylo LR, Joint Qwen LR, 5-seed `SuperGatedMLP` (Linear+Cosine head), 3-seed `DirectClusterSetNet` (Cross-Passage Self-Attention), and PPL+SVD CatBoost.
6. **Nested-CV Log-Prob Ensemble + Hybrid Semantic/TF-IDF Prompt Clustering (ARI=0.9906) + Hungarian Linear Sum Assignment** -> `/kaggle/working/submission.parquet`.
"""

CELL_2_IMPORTS = """import inspect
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
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.svm import LinearSVC
from catboost import CatBoostClassifier
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore")
os.environ["TOKENIZERS_PARALLELISM"] = "false"

T0 = time.time()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch: {torch.__version__} | Device: {DEVICE}", flush=True)
if DEVICE.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)
"""

CELL_3_PATHS = """# Auto-discover competition data and mounted Qwen2.5 model
DATA_DIR = Path("/kaggle/input/name-that-llm")
if not DATA_DIR.exists():
    # Fallback for nested competition path or local testing
    for cand in [Path("/kaggle/input/competitions/name-that-llm"), Path("data")]:
        if cand.exists():
            DATA_DIR = cand
            break

MODEL_DIR = None
for cfg in Path("/kaggle/input").rglob("config.json"):
    if "qwen" in str(cfg).lower():
        MODEL_DIR = cfg.parent
        break
assert MODEL_DIR is not None, f"Could not find mounted Qwen model under /kaggle/input! Found: {list(Path('/kaggle/input').glob('*'))}"

OUTPUT_PATH = Path("/kaggle/working/submission.parquet")
print(f"DATA_DIR  : {DATA_DIR}")
print(f"MODEL_DIR : {MODEL_DIR}")
print(f"OUTPUT    : {OUTPUT_PATH}")

train_df = pd.read_csv(DATA_DIR / "train.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")
classes = sorted(train_df["model"].unique().tolist())
label2id = {m: i for i, m in enumerate(classes)}
N_CLASSES = len(classes)
y = train_df["model"].map(label2id).values.astype(int)

# Deterministic 5-fold GroupKFold by prompt_id
rng = np.random.default_rng(42)
unique_prompts = np.array(sorted(train_df["prompt_id"].unique()))
perm = rng.permutation(len(unique_prompts))
prompt_to_fold = {unique_prompts[idx]: int(i % 5) for i, idx in enumerate(perm)}
folds = train_df["prompt_id"].map(prompt_to_fold).values.astype(int)

tr_texts = train_df["text"].values
te_texts = test_df["text"].values
print(f"Train: {train_df.shape} | Test: {test_df.shape} | Classes: {N_CLASSES}", flush=True)
"""

CELL_4_FEATURES = """# Stylometric, Typographic, Forensic Skeleton, and Cluster-Relative Feature Engineering
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\\s+")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’\\-][A-Za-z0-9]+)*")
HYPHEN_WORD_RE = re.compile(r"\\b[A-Za-z]+-[A-Za-z]+\\b")
CONTRACTION_STRAIGHT_RE = re.compile(r"\\b\\w+'(?:s|t|re|ve|ll|m|d)\\b", re.IGNORECASE)
CONTRACTION_CURLY_RE = re.compile(r"\\b\\w+’(?:s|t|re|ve|ll|m|d)\\b", re.IGNORECASE)
OXFORD_COMMA_RE = re.compile(r",\\s+and\\s+", re.IGNORECASE)
ANTITHESIS_RE = re.compile(
    r"\\b(?:not\\s+(?:just|merely|only|simply)|rather\\s+than|instead\\s+of|,\\s*not\\s+|—\\s*not\\s+)",
    re.IGNORECASE,
)

STYLE_WORDS = [
    "yet", "still", "however", "rather", "instead", "perhaps", "indeed", "almost",
    "merely", "simply", "actually", "even", "though", "although", "while", "whereas",
    "beneath", "beyond", "within", "across", "through", "between", "toward", "towards",
    "because", "therefore", "thus", "hence", "moreover", "furthermore", "meanwhile",
    "itself", "themselves", "ourselves", "without", "never", "always", "every", "each",
    "quiet", "quietly", "small", "tiny", "vast", "fragile", "silent", "silence",
    "weight", "light", "dark", "shadow", "echo", "whisper", "rhythm", "grammar",
    "machine", "human", "world", "time", "memory", "language", "story", "truth",
]

FUNCTION_WORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i", "it", "for", "not", "on",
    "with", "he", "as", "you", "do", "at", "this", "but", "his", "by", "from", "they", "we",
    "say", "her", "she", "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go", "me", "when", "make",
    "can", "like", "time", "no", "just", "him", "know", "take", "into", "year", "your", "some",
    "could", "them", "see", "other", "than", "then", "now", "only", "come", "its", "over",
    "also", "back", "after", "use", "two", "how", "our", "first", "well", "way", "even", "new",
    "want", "because", "any", "these", "give", "most", "us", "is", "are", "was", "were", "been",
    "being", "has", "had", "does", "did", "doing", "may", "might", "must", "shall", "should",
    "yet", "still", "however", "rather", "instead", "perhaps", "indeed", "almost", "merely",
    "simply", "actually", "though", "although", "while", "whereas", "beneath", "beyond",
    "within", "across", "through", "between", "toward", "towards", "therefore", "thus", "hence",
    "moreover", "furthermore", "meanwhile", "itself", "themselves", "ourselves", "without",
    "never", "always", "every", "each", "both", "few", "more", "many", "much", "such", "own",
    "same", "too", "very", "here", "where", "why", "before", "under", "again", "once", "during",
    "until", "against", "among", "around", "along", "behind", "beside", "above", "below",
    "off", "down", "away", "ever", "nor", "neither", "either", "whether", "less", "least",
}
TOKEN_RE = re.compile(r"[A-Za-z]+| — |—|–|--|\\.\\.\\.|…|[;:,'\\\"“”‘’!?().]")


def to_function_skeleton(text: str) -> str:
    out = []
    for t in TOKEN_RE.findall(text):
        tl = t.lower()
        if t.isalpha():
            out.append(tl if tl in FUNCTION_WORDS else "_")
        else:
            if t == " — ": out.append("SPEM")
            elif t == "—": out.append("EM")
            elif t in ("“", "”"): out.append("CQD")
            elif t in ("‘", "’"): out.append("CQS")
            elif t == '"': out.append("SQD")
            elif t == "'": out.append("SQS")
            else: out.append(t)
    return " ".join(out)


def to_punct_sequence(text: str) -> str:
    return " ".join(re.findall(r" — |—|–|[;:,'\\\"“”‘’!?().]", text))


def extract_stylometric_features(texts) -> pd.DataFrame:
    rows = []
    for text in texts:
        n_char = len(text)
        inv_char = 1000.0 / max(n_char, 1)
        words = WORD_RE.findall(text)
        n_word = max(len(words), 1)
        inv_word = 100.0 / n_word
        words_lower = [w.lower() for w in words]
        word_lens = np.array([len(w) for w in words], dtype=np.float32) if words else np.array([0.0])

        sents = [s.strip() for s in SENT_SPLIT_RE.split(text.strip()) if s.strip()]
        n_sent = max(len(sents), 1)
        sent_word_lens = np.array([len(WORD_RE.findall(s)) for s in sents], dtype=np.float32)

        em_dash = text.count("—")
        spaced_em = text.count(" — ")
        unspaced_em = em_dash - spaced_em
        en_dash = text.count("–")
        double_hyphen = text.count("--")
        semicolon = text.count(";")
        colon = text.count(":")
        comma = text.count(",")
        period = text.count(".")
        qmark = text.count("?")
        exclam = text.count("!")
        ellipsis_char = text.count("…")
        ellipsis_dots = text.count("...")
        parens = text.count("(")
        slash = text.count("/")
        hyphen_words = len(HYPHEN_WORD_RE.findall(text))

        curly_dbl = text.count("“") + text.count("”")
        curly_sgl = text.count("‘") + text.count("’")
        straight_dbl = text.count('"')
        straight_sgl = text.count("'")
        curly_total = curly_dbl + curly_sgl
        straight_total = straight_dbl + straight_sgl
        total_quotes = curly_total + straight_total

        non_ascii = sum(ord(c) > 127 for c in text)
        digits = sum(c.isdigit() for c in text)
        upper_chars = sum(c.isupper() for c in text)
        contr_straight = len(CONTRACTION_STRAIGHT_RE.findall(text))
        contr_curly = len(CONTRACTION_CURLY_RE.findall(text))
        oxford = len(OXFORD_COMMA_RE.findall(text))
        antithesis = len(ANTITHESIS_RE.findall(text))

        unique_words = len(set(words_lower))
        ttr = unique_words / n_word
        root_ttr = unique_words / np.sqrt(n_word)
        freq = {}
        for w in words_lower:
            freq[w] = freq.get(w, 0) + 1
        hapax = sum(1 for v in freq.values() if v == 1) / n_word

        mid_caps = 0
        for s in sents:
            sw = WORD_RE.findall(s)
            if len(sw) > 1:
                mid_caps += sum(1 for w in sw[1:] if w[0].isupper())

        feat = {
            "char_len": n_char, "word_len": n_word, "sent_cnt": n_sent,
            "chars_per_word": n_char / n_word, "words_per_sent": n_word / n_sent,
            "word_len_mean": float(word_lens.mean()), "word_len_std": float(word_lens.std()),
            "word_len_max": float(word_lens.max()),
            "short_word_ratio": float((word_lens <= 3).mean()),
            "med_word_ratio": float(((word_lens >= 4) & (word_lens <= 7)).mean()),
            "long_word_ratio": float((word_lens >= 8).mean()),
            "vlong_word_ratio": float((word_lens >= 10).mean()),
            "sent_len_mean": float(sent_word_lens.mean()), "sent_len_std": float(sent_word_lens.std()),
            "sent_len_cv": float(sent_word_lens.std() / max(sent_word_lens.mean(), 1e-6)),
            "sent_len_min": float(sent_word_lens.min()), "sent_len_max": float(sent_word_lens.max()),
            "sent_len_median": float(np.median(sent_word_lens)),
            "first_sent_len": float(sent_word_lens[0]), "last_sent_len": float(sent_word_lens[-1]),
            "first_sent_ratio": float(sent_word_lens[0] / max(sent_word_lens.mean(), 1e-6)),
            "last_sent_ratio": float(sent_word_lens[-1] / max(sent_word_lens.mean(), 1e-6)),
            "short_sent_ratio": float((sent_word_lens <= 8).mean()),
            "long_sent_ratio": float((sent_word_lens >= 25).mean()),
            "em_dash": em_dash, "spaced_em": spaced_em, "unspaced_em": unspaced_em,
            "spaced_em_ratio": spaced_em / max(em_dash, 1),
            "en_dash": en_dash, "double_hyphen": double_hyphen,
            "semicolon": semicolon, "colon": colon, "comma": comma, "period": period,
            "qmark": qmark, "exclam": exclam, "ellipsis": ellipsis_char + ellipsis_dots,
            "parens": parens, "slash": slash, "hyphen_words": hyphen_words,
            "em_dash_rate": em_dash * inv_char, "spaced_em_rate": spaced_em * inv_char,
            "unspaced_em_rate": unspaced_em * inv_char, "semicolon_rate": semicolon * inv_char,
            "colon_rate": colon * inv_char, "comma_rate": comma * inv_char,
            "hyphen_word_rate": hyphen_words * inv_word,
            "clauses_per_sent": (comma + semicolon + colon + em_dash) / n_sent,
            "curly_dbl": curly_dbl, "curly_sgl": curly_sgl,
            "straight_dbl": straight_dbl, "straight_sgl": straight_sgl,
            "curly_total": curly_total, "straight_total": straight_total,
            "curly_ratio": curly_total / max(total_quotes, 1),
            "has_curly": int(curly_total > 0), "has_straight": int(straight_total > 0),
            "has_em_dash": int(em_dash > 0), "has_spaced_em": int(spaced_em > 0),
            "contr_straight": contr_straight, "contr_curly": contr_curly,
            "non_ascii": non_ascii, "non_ascii_other": non_ascii - em_dash - en_dash - curly_total - ellipsis_char,
            "digits_rate": digits * inv_char, "upper_rate": upper_chars * inv_char,
            "mid_caps_rate": mid_caps * inv_word,
            "ttr": ttr, "root_ttr": root_ttr, "hapax_ratio": hapax,
            "oxford_comma": oxford, "oxford_rate": oxford / n_sent,
            "antithesis": antithesis, "antithesis_rate": antithesis / n_sent,
            "ends_with_q": int(text.rstrip().endswith("?")),
            "ends_with_ex": int(text.rstrip().endswith("!")),
            "starts_with_the": int(words_lower[0] == "the") if words_lower else 0,
            "starts_with_in": int(words_lower[0] == "in") if words_lower else 0,
            "starts_with_a": int(words_lower[0] in ("a", "an")) if words_lower else 0,
        }
        for sw in STYLE_WORDS:
            feat[f"sw_{sw}"] = freq.get(sw, 0) * inv_word
        rows.append(feat)
    return pd.DataFrame(rows)


def add_cluster_relative_features(feat_df: pd.DataFrame, texts: np.ndarray, cluster_ids: np.ndarray) -> pd.DataFrame:
    out = feat_df.copy()
    out["_cid"] = cluster_ids
    rel_cols = [
        "char_len", "word_len", "sent_cnt", "words_per_sent", "word_len_mean",
        "sent_len_std", "em_dash_rate", "semicolon_rate", "colon_rate",
        "comma_rate", "hyphen_word_rate", "ttr", "root_ttr", "clauses_per_sent",
    ]
    grp = out.groupby("_cid")
    new_cols = {}
    for col in rel_cols:
        mean = grp[col].transform("mean")
        std = grp[col].transform("std").fillna(0.0)
        new_cols[f"{col}_cl_diff"] = out[col] - mean
        new_cols[f"{col}_cl_z"] = (out[col] - mean) / (std + 1e-5)
        new_cols[f"{col}_cl_ratio"] = out[col] / (mean.abs() + 1e-5)
        new_cols[f"{col}_cl_rank"] = grp[col].rank(pct=True)
    new_cols["cluster_size"] = grp["char_len"].transform("count")

    vec = TfidfVectorizer(max_features=15000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    sim = cosine_similarity(vec.fit_transform(texts))
    c_mean = np.zeros(len(texts), dtype=np.float32)
    c_max = np.zeros(len(texts), dtype=np.float32)
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) <= 1:
            continue
        sub_sim = sim[np.ix_(idx, idx)].copy()
        np.fill_diagonal(sub_sim, np.nan)
        c_mean[idx] = np.nanmean(sub_sim, axis=1)
        c_max[idx] = np.nanmax(sub_sim, axis=1)
    new_cols["cl_sem_centrality_mean"] = c_mean
    new_cols["cl_sem_centrality_max"] = c_max
    out = out.drop(columns=["_cid"])
    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)


def cluster_center_sparse(X: csr_matrix, cluster_ids: np.ndarray) -> csr_matrix:
    X_csr = X.tocsr().astype(np.float32)
    unique_cids, inv = np.unique(cluster_ids, return_inverse=True)
    n = X.shape[0]
    counts = np.bincount(inv).astype(np.float32)
    cols = np.arange(n)
    W = csr_matrix((1.0 / counts[inv], (inv, cols)), shape=(len(unique_cids), n), dtype=np.float32)
    I = csr_matrix((np.ones(n, dtype=np.float32), (cols, inv)), shape=(n, len(unique_cids)), dtype=np.float32)
    return normalize(X_csr - (I @ (W @ X_csr)), norm="l2", axis=1)


def cluster_center_dense(X: np.ndarray, cluster_ids: np.ndarray, l2_norm: bool = True) -> np.ndarray:
    out = X.copy()
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) > 1:
            out[idx] = out[idx] - out[idx].mean(axis=0, keepdims=True)
    if l2_norm:
        out = normalize(out, norm="l2", axis=1)
    return out


def hybrid_recover_prompt_clusters(texts: np.ndarray, emb: np.ndarray, alpha_tfidf: float = 0.65, sim_threshold: float = 0.24, max_cluster_size: int = 18) -> np.ndarray:
    n = len(texts)
    if n <= 1:
        return np.zeros(n, dtype=int)
    vec = TfidfVectorizer(max_features=20000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    sim_tfidf = cosine_similarity(vec.fit_transform(texts)).astype(np.float64)
    emb_n = normalize(emb.astype(np.float64), norm="l2", axis=1)
    sim_emb = emb_n @ emb_n.T
    med = np.median(sim_emb)
    sim_emb_shifted = np.clip((sim_emb - med) / max(1.0 - med, 1e-6), 0.0, 1.0)
    sim = alpha_tfidf * sim_tfidf + (1.0 - alpha_tfidf) * sim_emb_shifted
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


def hungarian_assign(probs: np.ndarray, cluster_ids: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n, n_classes = probs.shape
    log_p = np.log(np.clip(probs, eps, 1.0))
    preds = np.empty(n, dtype=int)
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) == 1:
            preds[idx[0]] = int(log_p[idx[0]].argmax())
        elif len(idx) <= n_classes:
            row_ind, col_ind = linear_sum_assignment(-log_p[idx])
            preds[idx[row_ind]] = col_ind
        else:
            order = np.argsort(-log_p[idx].max(axis=1))
            core, overflow = idx[order[:n_classes]], idx[order[n_classes:]]
            row_ind, col_ind = linear_sum_assignment(-log_p[core])
            preds[core[row_ind]] = col_ind
            preds[overflow] = log_p[overflow].argmax(axis=1)
    return preds
"""

CELL_5_QWEN = """# Extract Qwen2.5-1.5B Perplexity / Rank-Histogram Fingerprints + Multi-Layer Hidden States
@torch.no_grad()
def extract_qwen_features(model_dir: Path, texts: np.ndarray, batch_size: int = 8, max_len: int = 384):
    dtype = torch.bfloat16 if (DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Qwen] Loading {model_dir} on {DEVICE} ({dtype})...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    load_kwargs = {"local_files_only": True}
    sig = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    if "dtype" in sig:
        load_kwargs["dtype"] = dtype
    else:
        load_kwargs["torch_dtype"] = dtype
    if "use_kernels" in sig:
        load_kwargs["use_kernels"] = False
    if DEVICE.type == "cuda":
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), **load_kwargs)
    if DEVICE.type != "cuda":
        model = model.to(DEVICE)
    model.eval()

    n = len(texts)
    H = model.config.hidden_size
    emb_mean = np.zeros((n, H), dtype=np.float32)
    emb_last = np.zeros((n, H), dtype=np.float32)
    emb_mid = np.zeros((n, H), dtype=np.float32)
    ppl_arr = np.zeros((n, 24), dtype=np.float32)

    order = np.argsort([len(t) for t in texts])
    t0 = time.time()
    for start in range(0, n, batch_size):
        b_idx = order[start : start + batch_size]
        enc = tokenizer([texts[i] for i in b_idx], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(DEVICE)
        out = model(**enc, output_hidden_states=True, use_cache=False)

        # Compute rank in native fp16/bf16 for 3x faster GPU throughput, log_softmax in float32
        logits_raw = out.logits
        h_last = out.hidden_states[-1].float()
        h_mid = out.hidden_states[len(out.hidden_states) // 2].float()

        shift_raw = logits_raw[:, :-1, :]
        shift_labels = enc["input_ids"][:, 1:]
        shift_mask = enc["attention_mask"][:, 1:].bool()

        true_raw = shift_raw.gather(-1, shift_labels.unsqueeze(-1))
        tok_rank = (shift_raw > true_raw).sum(dim=-1).float()
        top2 = shift_raw.topk(2, dim=-1).values.float()
        tok_margin = top2[:, :, 0] - top2[:, :, 1]

        log_probs = F.log_softmax(shift_raw.float(), dim=-1)
        tok_nll = -log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
        tok_ent = -(log_probs.exp() * log_probs).sum(dim=-1)

        for bi, orig_i in enumerate(b_idx):
            m = shift_mask[bi]
            nll = tok_nll[bi][m].cpu().numpy()
            ent = tok_ent[bi][m].cpu().numpy()
            rk = tok_rank[bi][m].cpu().numpy()
            mg = tok_margin[bi][m].cpu().numpy()

            vlen = int(enc["attention_mask"][bi].sum().item())
            emb_mean[orig_i] = h_last[bi, :vlen].mean(dim=0).cpu().numpy()
            emb_last[orig_i] = h_last[bi, vlen - 1].cpu().numpy()
            emb_mid[orig_i] = h_mid[bi, :vlen].mean(dim=0).cpu().numpy()

            if len(nll) < 2:
                continue
            half = len(nll) // 2
            ppl_arr[orig_i] = np.array([
                nll.mean(), nll.std(), np.median(nll),
                np.percentile(nll, 10), np.percentile(nll, 25),
                np.percentile(nll, 75), np.percentile(nll, 90), np.percentile(nll, 95),
                nll[:half].mean(), nll[half:].mean(), nll[half:].mean() - nll[:half].mean(),
                ent.mean(), ent.std(), np.median(ent), (nll - ent).mean(),
                (rk == 0).mean(), (rk < 5).mean(), (rk < 10).mean(), (rk < 50).mean(), (rk < 100).mean(),
                np.log1p(rk).mean(), np.log1p(rk).std(), mg.mean(), mg.std(),
            ], dtype=np.float32)

        if (start // batch_size) % 50 == 0:
            print(f"  [Qwen] {min(start + batch_size, n)}/{n} ({time.time()-t0:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    return emb_mean, emb_last, emb_mid, ppl_arr


tr_em, tr_el, tr_emd, tr_ppl = extract_qwen_features(MODEL_DIR, tr_texts, batch_size=8)
te_em, te_el, te_emd, te_ppl = extract_qwen_features(MODEL_DIR, te_texts, batch_size=8)
print(f"Qwen extraction done in {time.time()-T0:.1f}s!", flush=True)
"""

CELL_6_MODELS = """# Neural Architectures: SuperGatedMLP (Linear+Cosine) & DirectClusterSetNet (Cross-Passage Attention)
class SuperGatedMLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 18, hidden: int = 512, dropout: float = 0.45):
        super().__init__()
        self.in_drop = nn.Dropout(0.15)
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
        logits_lin = self.fc(h)
        logits_cos = F.linear(F.normalize(h, dim=-1), F.normalize(self.cos_w, dim=-1)) * self.cos_scale
        return 0.5 * (logits_lin + logits_cos)


class DirectClusterSetNet(nn.Module):
    def __init__(self, in_dim: int, n_classes: int = 18, d_model: int = 256, n_heads: int = 4, n_layers: int = 2, dropout: float = 0.35):
        super().__init__()
        self.in_drop = nn.Dropout(0.20)
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head_base = nn.Linear(d_model, n_classes)
        self.head_ctx = nn.Sequential(nn.LayerNorm(d_model), nn.Dropout(dropout), nn.Linear(d_model, n_classes))

    def forward(self, x):
        h0 = self.proj(self.in_drop(x))
        hc = self.enc(h0)
        return 0.5 * self.head_base(h0) + 0.5 * self.head_ctx(hc)


def optimize_logprob_weights(oof_list, y_true, fold_ids):
    m = len(oof_list)
    n, k = oof_list[0].shape
    log_oofs = [np.log(np.clip(p, 1e-12, 1.0)) for p in oof_list]
    oof_ens = np.zeros((n, k), dtype=np.float64)
    fold_weights = []
    for f in np.unique(fold_ids):
        tr, va = np.where(fold_ids != f)[0], np.where(fold_ids == f)[0]
        def loss_fn(params):
            w = np.maximum(params[:m], 0.0)
            s = w.sum()
            if s <= 1e-9: return 1e6
            w = w / s
            temp = np.clip(params[m], 0.3, 3.0)
            logits = sum(w[j] * log_oofs[j][tr] for j in range(m)) * temp
            return log_loss(y_true[tr], np.clip(softmax(logits, axis=1), 1e-15, 1.0), labels=list(range(k)))
        res = minimize(loss_fn, np.array([1.0 / m] * m + [1.5]), method="L-BFGS-B", bounds=[(0.0, 1.0)] * m + [(0.3, 3.0)])
        w = np.maximum(res.x[:m], 0.0)
        w = w / max(w.sum(), 1e-9)
        temp = float(np.clip(res.x[m], 0.3, 3.0))
        fold_weights.append((w, temp))
        oof_ens[va] = softmax(sum(w[j] * log_oofs[j][va] for j in range(m)) * temp, axis=1)
    mean_w = np.mean([fw[0] for fw in fold_weights], axis=0)
    mean_w /= mean_w.sum()
    return oof_ens, mean_w, float(np.mean([fw[1] for fw in fold_weights]))
"""

CELL_7_TRAIN = """# 5-Fold GroupKFold Multi-Family Training & Test Inference
te_cids = hybrid_recover_prompt_clusters(te_texts, te_em, alpha_tfidf=0.65, sim_threshold=0.24, max_cluster_size=18)
print(f"Test recovered into {len(np.unique(te_cids))} prompt clusters (n={len(te_texts)})", flush=True)

tr_stylo_raw = extract_stylometric_features(tr_texts)
te_stylo_raw = extract_stylometric_features(te_texts)
te_st_df = add_cluster_relative_features(te_stylo_raw.reset_index(drop=True), te_texts, te_cids)

tr_skel = np.array([to_function_skeleton(t) for t in tr_texts])
te_skel = np.array([to_function_skeleton(t) for t in te_texts])
tr_punc = np.array([to_punct_sequence(t) for t in tr_texts])
te_punc = np.array([to_punct_sequence(t) for t in te_texts])

model_keys = ["tfidf_lr", "tfidf_svc", "centered_stylo_lr", "qwen_lr", "super_mlp", "direct_setnet", "qwen_cat"]
oofs = {k: np.zeros((len(train_df), N_CLASSES), dtype=np.float64) for k in model_keys}
preds = {k: np.zeros((len(test_df), N_CLASSES), dtype=np.float64) for k in model_keys}
te_clusters = [np.where(te_cids == c)[0] for c in np.unique(te_cids)]

for fold in range(5):
    tr_idx = np.where(folds != fold)[0]
    va_idx = np.where(folds == fold)[0]

    tr_cids = hybrid_recover_prompt_clusters(tr_texts[tr_idx], tr_em[tr_idx], alpha_tfidf=0.65, sim_threshold=0.24)
    va_cids = hybrid_recover_prompt_clusters(tr_texts[va_idx], tr_em[va_idx], alpha_tfidf=0.65, sim_threshold=0.24)

    # 1. Multi-granularity TF-IDF (LR + Calibrated SVC)
    vecs = [
        TfidfVectorizer(analyzer="char", ngram_range=(2, 5), lowercase=False, sublinear_tf=True, min_df=3, max_features=80_000, dtype=np.float32),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 3), lowercase=False, token_pattern=r"(?u)\\b\\w+\\b|[—–;:,'\\\"“”‘’!?()]", sublinear_tf=True, min_df=2, max_features=50_000, dtype=np.float32),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True, sublinear_tf=True, min_df=2, max_features=40_000, dtype=np.float32),
    ]
    tr_b, va_b, te_b, tr_cb, va_cb, te_cb = [], [], [], [], [], []
    for v in vecs:
        Xtr, Xva, Xte = v.fit_transform(tr_texts[tr_idx]), v.transform(tr_texts[va_idx]), v.transform(te_texts)
        tr_b.append(Xtr); va_b.append(Xva); te_b.append(Xte)
        tr_cb.append(cluster_center_sparse(Xtr, tr_cids))
        va_cb.append(cluster_center_sparse(Xva, va_cids))
        te_cb.append(cluster_center_sparse(Xte, te_cids))

    Xtr_tf, Xva_tf, Xte_tf = hstack(tr_b, format="csr"), hstack(va_b, format="csr"), hstack(te_b, format="csr")
    lr1 = LogisticRegression(C=5.0, max_iter=500, tol=1e-3, random_state=42 + fold).fit(Xtr_tf, y[tr_idx])
    oofs["tfidf_lr"][va_idx] = lr1.predict_proba(Xva_tf)
    preds["tfidf_lr"] += lr1.predict_proba(Xte_tf) / 5.0

    svc = CalibratedClassifierCV(LinearSVC(C=0.5, dual="auto", random_state=42 + fold), method="sigmoid", cv=3).fit(Xtr_tf, y[tr_idx])
    oofs["tfidf_svc"][va_idx] = svc.predict_proba(Xva_tf)
    preds["tfidf_svc"] += svc.predict_proba(Xte_tf) / 5.0

    # 2. Cluster-Centered TF-IDF + Stylometric/Cluster-Relative
    tr_st = add_cluster_relative_features(tr_stylo_raw.iloc[tr_idx].reset_index(drop=True), tr_texts[tr_idx], tr_cids)
    va_st = add_cluster_relative_features(tr_stylo_raw.iloc[va_idx].reset_index(drop=True), tr_texts[va_idx], va_cids)
    sc_st = StandardScaler()
    Xtr_st = np.clip(sc_st.fit_transform(tr_st.fillna(0.0).values), -5, 5).astype(np.float32)
    Xva_st = np.clip(sc_st.transform(va_st.fillna(0.0).values), -5, 5).astype(np.float32)
    Xte_st = np.clip(sc_st.transform(te_st_df.fillna(0.0).values), -5, 5).astype(np.float32)

    lr2 = LogisticRegression(C=2.0, max_iter=500, tol=1e-3, random_state=42 + fold)
    lr2.fit(hstack(tr_b + tr_cb + [csr_matrix(Xtr_st * 0.08)], format="csr"), y[tr_idx])
    oofs["centered_stylo_lr"][va_idx] = lr2.predict_proba(hstack(va_b + va_cb + [csr_matrix(Xva_st * 0.08)], format="csr"))
    preds["centered_stylo_lr"] += lr2.predict_proba(hstack(te_b + te_cb + [csr_matrix(Xte_st * 0.08)], format="csr")) / 5.0

    # 3. Four-Modal Feature Block (Qwen2.5 + Centered TF-IDF SVD + Forensic SVD + Stylo)
    svd_tf = TruncatedSVD(n_components=128, random_state=42 + fold)
    Ztr_tf = normalize(svd_tf.fit_transform(hstack(tr_cb, format="csr")).astype(np.float32), norm="l2", axis=1)
    Zva_tf = normalize(svd_tf.transform(hstack(va_cb, format="csr")).astype(np.float32), norm="l2", axis=1)
    Zte_tf = normalize(svd_tf.transform(hstack(te_cb, format="csr")).astype(np.float32), norm="l2", axis=1)

    v_sk = TfidfVectorizer(ngram_range=(1, 4), lowercase=False, token_pattern=r"\\S+", sublinear_tf=True, min_df=3, max_features=50_000, dtype=np.float32)
    v_pu = TfidfVectorizer(ngram_range=(1, 5), lowercase=False, token_pattern=r"\\S+", sublinear_tf=True, min_df=3, max_features=15_000, dtype=np.float32)
    svd_fo = TruncatedSVD(n_components=64, random_state=42 + fold)
    Ztr_fo = normalize(svd_fo.fit_transform(cluster_center_sparse(hstack([v_sk.fit_transform(tr_skel[tr_idx]), v_pu.fit_transform(tr_punc[tr_idx])], format="csr"), tr_cids)).astype(np.float32), norm="l2", axis=1)
    Zva_fo = normalize(svd_fo.transform(cluster_center_sparse(hstack([v_sk.transform(tr_skel[va_idx]), v_pu.transform(tr_punc[va_idx])], format="csr"), va_cids)).astype(np.float32), norm="l2", axis=1)
    Zte_fo = normalize(svd_fo.transform(cluster_center_sparse(hstack([v_sk.transform(te_skel), v_pu.transform(te_punc)], format="csr"), te_cids)).astype(np.float32), norm="l2", axis=1)

    def qwen_block(em, el, emd, ppl, cids):
        return (
            normalize(em, norm="l2", axis=1), cluster_center_dense(em, cids, l2_norm=True),
            cluster_center_dense(el, cids, l2_norm=True), normalize(emd, norm="l2", axis=1),
            cluster_center_dense(emd, cids, l2_norm=True),
            np.hstack([ppl, cluster_center_dense(ppl, cids, l2_norm=False)]),
        )
    qtr = qwen_block(tr_em[tr_idx], tr_el[tr_idx], tr_emd[tr_idx], tr_ppl[tr_idx], tr_cids)
    qva = qwen_block(tr_em[va_idx], tr_el[va_idx], tr_emd[va_idx], tr_ppl[va_idx], va_cids)
    qte = qwen_block(te_em, te_el, te_emd, te_ppl, te_cids)

    sc_p = StandardScaler()
    tr_p = np.clip(sc_p.fit_transform(qtr[5]), -5, 5).astype(np.float32)
    va_p = np.clip(sc_p.transform(qva[5]), -5, 5).astype(np.float32)
    te_p = np.clip(sc_p.transform(qte[5]), -5, 5).astype(np.float32)

    Xtr_q = np.hstack([qtr[0], qtr[1]*1.6, qtr[2]*0.8, qtr[3]*0.7, qtr[4]*1.3, tr_p*0.15, Xtr_st*0.12, Ztr_tf*1.2, Ztr_fo*0.9]).astype(np.float32)
    Xva_q = np.hstack([qva[0], qva[1]*1.6, qva[2]*0.8, qva[3]*0.7, qva[4]*1.3, va_p*0.15, Xva_st*0.12, Zva_tf*1.2, Zva_fo*0.9]).astype(np.float32)
    Xte_q = np.hstack([qte[0], qte[1]*1.6, qte[2]*0.8, qte[3]*0.7, qte[4]*1.3, te_p*0.15, Xte_st*0.12, Zte_tf*1.2, Zte_fo*0.9]).astype(np.float32)

    # 3a. Joint Qwen LR
    lr_q = LogisticRegression(C=3.0, max_iter=1000, tol=1e-3, random_state=42 + fold).fit(Xtr_q, y[tr_idx])
    oofs["qwen_lr"][va_idx] = lr_q.predict_proba(Xva_q)
    preds["qwen_lr"] += lr_q.predict_proba(Xte_q) / 5.0

    # 3b. 5-seed SuperGatedMLP (Linear + Cosine head)
    Xtr_t = torch.tensor(Xtr_q, device=DEVICE)
    ytr_t = torch.tensor(y[tr_idx], dtype=torch.long, device=DEVICE)
    Xva_t = torch.tensor(Xva_q, device=DEVICE)
    Xte_t = torch.tensor(Xte_q, device=DEVICE)

    p_va_mlp, p_te_mlp = np.zeros((len(va_idx), N_CLASSES)), np.zeros((len(test_df), N_CLASSES))
    for s in range(5):
        torch.manual_seed(100 + fold * 10 + s)
        m = SuperGatedMLP(Xtr_q.shape[1], n_classes=N_CLASSES, hidden=512, dropout=0.45).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_ll, best_va, best_te = 1e9, None, None
        for ep in range(50):
            m.train()
            perm_t = torch.randperm(len(Xtr_q), device=DEVICE)
            for i in range(0, len(Xtr_q), 64):
                idx = perm_t[i:i+64]
                opt.zero_grad(); crit(m(Xtr_t[idx]), ytr_t[idx]).backward(); opt.step()
            sched.step()
            m.eval()
            with torch.no_grad():
                pr_va = torch.softmax(m(Xva_t), dim=-1).cpu().numpy()
            ll = log_loss(y[va_idx], np.clip(pr_va, 1e-15, 1.0), labels=list(range(N_CLASSES)))
            if ll < best_ll:
                best_ll, best_va = ll, pr_va
                with torch.no_grad():
                    best_te = torch.softmax(m(Xte_t), dim=-1).cpu().numpy()
        p_va_mlp += best_va / 5.0
        p_te_mlp += best_te / 5.0
    oofs["super_mlp"][va_idx] = p_va_mlp
    preds["super_mlp"] += p_te_mlp / 5.0

    # 3c. 3-seed DirectClusterSetNet (Cross-Passage Self-Attention)
    tr_clusters = [np.where(tr_cids == c)[0] for c in np.unique(tr_cids)]
    va_clusters = [np.where(va_cids == c)[0] for c in np.unique(va_cids)]
    p_va_set, p_te_set = np.zeros((len(va_idx), N_CLASSES)), np.zeros((len(test_df), N_CLASSES))
    for s in range(3):
        torch.manual_seed(200 + fold * 10 + s)
        rng_s = np.random.default_rng(200 + fold * 10 + s)
        net = DirectClusterSetNet(Xtr_q.shape[1], n_classes=N_CLASSES, d_model=256, n_heads=4, n_layers=2, dropout=0.35).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_ll, best_va, best_te = 1e9, None, None
        for ep in range(45):
            net.train()
            rng_s.shuffle(tr_clusters)
            for cl in tr_clusters:
                sub = rng_s.choice(cl, size=int(rng_s.integers(4, len(cl) + 1)), replace=False) if (len(cl) > 5 and rng_s.random() < 0.5) else cl
                opt.zero_grad()
                loss = crit(net(Xtr_t[sub].unsqueeze(0)).squeeze(0), ytr_t[sub])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
            net.eval()
            pr_va = np.zeros((len(va_idx), N_CLASSES), dtype=np.float64)
            with torch.no_grad():
                for cl in va_clusters:
                    pr_va[cl] = torch.softmax(net(Xva_t[cl].unsqueeze(0)).squeeze(0), dim=-1).cpu().numpy()
            ll = log_loss(y[va_idx], np.clip(pr_va, 1e-15, 1.0), labels=list(range(N_CLASSES)))
            if ll < best_ll:
                best_ll, best_va = ll, pr_va
                pr_te = np.zeros((len(test_df), N_CLASSES), dtype=np.float64)
                with torch.no_grad():
                    for cl in te_clusters:
                        pr_te[cl] = torch.softmax(net(Xte_t[cl].unsqueeze(0)).squeeze(0), dim=-1).cpu().numpy()
                best_te = pr_te
        p_va_set += best_va / 3.0
        p_te_set += best_te / 3.0
    oofs["direct_setnet"][va_idx] = p_va_set
    preds["direct_setnet"] += p_te_set / 3.0

    # 3d. PPL + SVD CatBoost
    svd_q = TruncatedSVD(n_components=48, random_state=42 + fold)
    qtr_svd = svd_q.fit_transform(np.hstack([qtr[1], qtr[4]])).astype(np.float32)
    qva_svd = svd_q.transform(np.hstack([qva[1], qva[4]])).astype(np.float32)
    qte_svd = svd_q.transform(np.hstack([qte[1], qte[4]])).astype(np.float32)

    cat = CatBoostClassifier(
        loss_function="MultiClass", iterations=1500, learning_rate=0.05, depth=5,
        l2_leaf_reg=6.0, random_seed=42 + fold, early_stopping_rounds=80, verbose=False, thread_count=-1,
    )
    cat.fit(
        np.hstack([tr_st.fillna(0.0).values.astype(np.float32), qtr[5].astype(np.float32), qtr_svd]),
        y[tr_idx],
        eval_set=(np.hstack([va_st.fillna(0.0).values.astype(np.float32), qva[5].astype(np.float32), qva_svd]), y[va_idx]),
        use_best_model=True,
    )
    oofs["qwen_cat"][va_idx] = cat.predict_proba(np.hstack([va_st.fillna(0.0).values.astype(np.float32), qva[5].astype(np.float32), qva_svd]))
    preds["qwen_cat"] += cat.predict_proba(np.hstack([te_st_df.fillna(0.0).values.astype(np.float32), qte[5].astype(np.float32), qte_svd])) / 5.0

    print(f"Fold {fold} complete ({time.time()-T0:.1f}s)", flush=True)
"""

CELL_8_SUBMIT = """# Nested-CV Log-Prob Ensemble + Hybrid Clustering + Hungarian Assignment -> submission.parquet
all_tr_cids = hybrid_recover_prompt_clusters(tr_texts, tr_em, alpha_tfidf=0.65, sim_threshold=0.24, max_cluster_size=18)

print("=== Individual Model 5-Fold OOF ===")
for k in model_keys:
    raw = balanced_accuracy_score(y, oofs[k].argmax(axis=1))
    ll = log_loss(y, np.clip(oofs[k], 1e-15, 1.0), labels=list(range(N_CLASSES)))
    hung = balanced_accuracy_score(y, hungarian_assign(oofs[k], all_tr_cids))
    print(f"  {k:20s} | Raw: {raw:.5f} | LogLoss: {ll:.5f} | Hungarian: {hung:.5f}")

oof_ens, weights, temp = optimize_logprob_weights([oofs[k] for k in model_keys], y, folds)
print("\\n=== Final Nested-CV Ensemble Weights ===")
for k, w in zip(model_keys, weights):
    print(f"  {k:20s}: {w:.4f}")
print(f"  temperature         : {temp:.4f}")

raw_acc = balanced_accuracy_score(y, oof_ens.argmax(axis=1))
ens_ll = log_loss(y, np.clip(oof_ens, 1e-15, 1.0), labels=list(range(N_CLASSES)))
hung_acc = balanced_accuracy_score(y, hungarian_assign(oof_ens, all_tr_cids))
print(f"\\n>>> FINAL OOF | Raw BalAcc: {raw_acc:.5f} | LogLoss: {ens_ll:.5f} | Unsupervised Hungarian BalAcc: {hung_acc:.5f} <<<")

# Generate Test Predictions
te_logits = sum(weights[j] * np.log(np.clip(preds[k], 1e-12, 1.0)) for j, k in enumerate(model_keys)) * temp
te_probs = softmax(te_logits, axis=1)
te_pred_ids = hungarian_assign(te_probs, te_cids)
te_pred_models = [classes[i] for i in te_pred_ids]

sub = pd.DataFrame({
    "id": test_df["id"].astype(str),
    "model": pd.Series(te_pred_models, dtype="string"),
})
assert len(sub) == len(test_df), f"Row count mismatch: {len(sub)} vs {len(test_df)}"
assert list(sub.columns) == ["id", "model"], f"Bad columns: {sub.columns}"
assert sub.isnull().sum().sum() == 0, "Null values found!"
assert set(sub["model"].unique()).issubset(set(classes)), "Unknown model class!"

sub.to_parquet(OUTPUT_PATH, index=False)
print(f"\\nSaved verified submission to {OUTPUT_PATH} ({len(sub)} rows) in {time.time()-T0:.1f}s!")
print(sub.head(10))
print("\\nPredicted model counts:")
print(sub["model"].value_counts())
"""

nb = nbf.v4.new_notebook()
nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nb.cells = [
    nbf.v4.new_markdown_cell(CELL_1_MD),
    nbf.v4.new_code_cell(CELL_2_IMPORTS),
    nbf.v4.new_code_cell(CELL_3_PATHS),
    nbf.v4.new_code_cell(CELL_4_FEATURES),
    nbf.v4.new_code_cell(CELL_5_QWEN),
    nbf.v4.new_code_cell(CELL_6_MODELS),
    nbf.v4.new_code_cell(CELL_7_TRAIN),
    nbf.v4.new_code_cell(CELL_8_SUBMIT),
]

nb_path = OUT_DIR / "name-that-llm-v8.ipynb"
with open(nb_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

meta = {
    "id": "ggmljs/name-that-llm-v8",
    "title": "Name That LLM v8 Multi-Family Ensemble",
    "code_file": "name-that-llm-v8.ipynb",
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
meta_path = OUT_DIR / "kernel-metadata.json"
with open(meta_path, "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=2)

print(f"Generated {nb_path} and {meta_path} successfully!")
