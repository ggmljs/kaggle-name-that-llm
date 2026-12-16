"""Rich stylometric, typographic, lexical, and prompt-cluster-relative feature engineering."""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['’\-][A-Za-z0-9]+)*")
HYPHEN_WORD_RE = re.compile(r"\b[A-Za-z]+-[A-Za-z]+\b")
CONTRACTION_STRAIGHT_RE = re.compile(r"\b\w+'(?:s|t|re|ve|ll|m|d)\b", re.IGNORECASE)
CONTRACTION_CURLY_RE = re.compile(r"\b\w+’(?:s|t|re|ve|ll|m|d)\b", re.IGNORECASE)
OXFORD_COMMA_RE = re.compile(r",\s+and\s+", re.IGNORECASE)
NO_OXFORD_COMMA_RE = re.compile(r"[^,]\s+and\s+", re.IGNORECASE)
ANTITHESIS_RE = re.compile(
    r"\b(?:not\s+(?:just|merely|only|simply)|rather\s+than|instead\s+of|,\s*not\s+|—\s*not\s+)",
    re.IGNORECASE,
)

# High-signal LLM style/function words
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


def extract_stylometric_features(texts: pd.Series | np.ndarray) -> pd.DataFrame:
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

        # Typographic & punctuation counts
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

        # Lexical diversity
        unique_words = len(set(words_lower))
        ttr = unique_words / n_word
        root_ttr = unique_words / np.sqrt(n_word)
        freq = {}
        for w in words_lower:
            freq[w] = freq.get(w, 0) + 1
        hapax = sum(1 for v in freq.values() if v == 1) / n_word

        # Capitalized mid-sentence words
        mid_caps = 0
        for s in sents:
            sw = WORD_RE.findall(s)
            if len(sw) > 1:
                mid_caps += sum(1 for w in sw[1:] if w[0].isupper())

        # Punctuation ending of first & last sentence
        ends_with_q = int(text.rstrip().endswith("?"))
        ends_with_ex = int(text.rstrip().endswith("!"))
        starts_with_the = int(words_lower[0] == "the") if words_lower else 0
        starts_with_in = int(words_lower[0] == "in") if words_lower else 0
        starts_with_a = int(words_lower[0] in ("a", "an")) if words_lower else 0

        feat = {
            "char_len": n_char,
            "word_len": n_word,
            "sent_cnt": n_sent,
            "chars_per_word": n_char / n_word,
            "words_per_sent": n_word / n_sent,
            "word_len_mean": float(word_lens.mean()),
            "word_len_std": float(word_lens.std()),
            "word_len_max": float(word_lens.max()),
            "short_word_ratio": float((word_lens <= 3).mean()),
            "med_word_ratio": float(((word_lens >= 4) & (word_lens <= 7)).mean()),
            "long_word_ratio": float((word_lens >= 8).mean()),
            "vlong_word_ratio": float((word_lens >= 10).mean()),
            "sent_len_mean": float(sent_word_lens.mean()),
            "sent_len_std": float(sent_word_lens.std()),
            "sent_len_cv": float(sent_word_lens.std() / max(sent_word_lens.mean(), 1e-6)),
            "sent_len_min": float(sent_word_lens.min()),
            "sent_len_max": float(sent_word_lens.max()),
            "sent_len_median": float(np.median(sent_word_lens)),
            "first_sent_len": float(sent_word_lens[0]),
            "last_sent_len": float(sent_word_lens[-1]),
            "first_sent_ratio": float(sent_word_lens[0] / max(sent_word_lens.mean(), 1e-6)),
            "last_sent_ratio": float(sent_word_lens[-1] / max(sent_word_lens.mean(), 1e-6)),
            "short_sent_ratio": float((sent_word_lens <= 8).mean()),
            "long_sent_ratio": float((sent_word_lens >= 25).mean()),
            # Raw counts
            "em_dash": em_dash,
            "spaced_em": spaced_em,
            "unspaced_em": unspaced_em,
            "spaced_em_ratio": spaced_em / max(em_dash, 1),
            "en_dash": en_dash,
            "double_hyphen": double_hyphen,
            "semicolon": semicolon,
            "colon": colon,
            "comma": comma,
            "period": period,
            "qmark": qmark,
            "exclam": exclam,
            "ellipsis": ellipsis_char + ellipsis_dots,
            "parens": parens,
            "slash": slash,
            "hyphen_words": hyphen_words,
            # Rates per 1000 chars
            "em_dash_rate": em_dash * inv_char,
            "spaced_em_rate": spaced_em * inv_char,
            "unspaced_em_rate": unspaced_em * inv_char,
            "semicolon_rate": semicolon * inv_char,
            "colon_rate": colon * inv_char,
            "comma_rate": comma * inv_char,
            "hyphen_word_rate": hyphen_words * inv_word,
            "clauses_per_sent": (comma + semicolon + colon + em_dash) / n_sent,
            # Quotes & typography
            "curly_dbl": curly_dbl,
            "curly_sgl": curly_sgl,
            "straight_dbl": straight_dbl,
            "straight_sgl": straight_sgl,
            "curly_total": curly_total,
            "straight_total": straight_total,
            "curly_ratio": curly_total / max(total_quotes, 1),
            "has_curly": int(curly_total > 0),
            "has_straight": int(straight_total > 0),
            "has_em_dash": int(em_dash > 0),
            "has_spaced_em": int(spaced_em > 0),
            "contr_straight": contr_straight,
            "contr_curly": contr_curly,
            "non_ascii": non_ascii,
            "non_ascii_other": non_ascii - em_dash - en_dash - curly_total - ellipsis_char,
            "digits_rate": digits * inv_char,
            "upper_rate": upper_chars * inv_char,
            "mid_caps_rate": mid_caps * inv_word,
            # Lexical & rhetorical
            "ttr": ttr,
            "root_ttr": root_ttr,
            "hapax_ratio": hapax,
            "oxford_comma": oxford,
            "oxford_rate": oxford / n_sent,
            "antithesis": antithesis,
            "antithesis_rate": antithesis / n_sent,
            "ends_with_q": ends_with_q,
            "ends_with_ex": ends_with_ex,
            "starts_with_the": starts_with_the,
            "starts_with_in": starts_with_in,
            "starts_with_a": starts_with_a,
        }

        for sw in STYLE_WORDS:
            feat[f"sw_{sw}"] = freq.get(sw, 0) * inv_word

        rows.append(feat)

    return pd.DataFrame(rows)


def add_cluster_relative_features(
    feat_df: pd.DataFrame,
    texts: np.ndarray,
    cluster_ids: np.ndarray,
) -> pd.DataFrame:
    """Add prompt-cluster-relative features (z-scores, diffs, ratios, ranks, semantic centrality).
    Safe for test time using unsupervised recovered prompt clusters!
    """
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

    # Cluster size
    new_cols["cluster_size"] = grp["char_len"].transform("count")

    # Semantic centrality within cluster (mean TF-IDF cosine to peers in same cluster)
    vec = TfidfVectorizer(max_features=15000, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    X = vec.fit_transform(texts)
    sim = cosine_similarity(X)
    centrality_mean = np.zeros(len(texts), dtype=np.float32)
    centrality_max = np.zeros(len(texts), dtype=np.float32)
    for cid in np.unique(cluster_ids):
        idx = np.where(cluster_ids == cid)[0]
        if len(idx) <= 1:
            continue
        sub_sim = sim[np.ix_(idx, idx)].copy()
        np.fill_diagonal(sub_sim, np.nan)
        centrality_mean[idx] = np.nanmean(sub_sim, axis=1)
        centrality_max[idx] = np.nanmax(sub_sim, axis=1)

    new_cols["cl_sem_centrality_mean"] = centrality_mean
    new_cols["cl_sem_centrality_max"] = centrality_max

    out = out.drop(columns=["_cid"])
    return pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
