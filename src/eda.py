"""Deep EDA for Kaggle Name That LLM competition."""
from collections import Counter
import re
import numpy as np
import pandas as pd


def main():
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")

    print(f"Train: {train.shape}, Test: {test.shape}")
    print(f"Unique prompts: {train['prompt_id'].nunique()}, Unique models: {train['model'].nunique()}")

    train["char_len"] = train["text"].str.len()
    train["word_len"] = train["text"].str.split().str.len()
    train["para_cnt"] = train["text"].str.count(r"\n\n") + 1
    train["newline_cnt"] = train["text"].str.count("\n")
    train["em_dash"] = train["text"].str.count("—")
    train["en_dash"] = train["text"].str.count("–")
    train["spaced_em"] = train["text"].str.count(" — ")
    train["unspaced_em"] = train["em_dash"] - train["spaced_em"]
    train["semicolon"] = train["text"].str.count(";")
    train["colon"] = train["text"].str.count(":")
    train["curly_quote"] = train["text"].apply(lambda s: sum(s.count(c) for c in "“”‘’"))
    train["straight_quote"] = train["text"].apply(lambda s: s.count('"') + s.count("'"))
    train["md_bold"] = train["text"].str.count(r"\*\*")
    train["md_italic"] = train["text"].str.count(r"(?<!\*)\*(?!\*)")
    train["non_ascii"] = train["text"].apply(lambda s: sum(ord(c) > 127 for c in s))

    print("\n=== OVERALL STATS ===")
    print(train[["char_len", "word_len", "para_cnt", "newline_cnt"]].describe().round(1))

    print("\n=== PER-MODEL MEAN STATS (sorted by char_len) ===")
    cols = [
        "char_len", "word_len", "para_cnt", "em_dash", "spaced_em", "unspaced_em",
        "semicolon", "colon", "curly_quote", "straight_quote", "md_bold", "non_ascii"
    ]
    print(train.groupby("model")[cols].mean().round(2).sort_values("char_len").to_string())

    print("\n=== TOP 25 NON-ASCII CHARS ===")
    non_ascii_chars = Counter(c for t in train["text"] for c in t if ord(c) > 127)
    for ch, cnt in non_ascii_chars.most_common(25):
        print(f"  U+{ord(ch):04X} {ch!r}: {cnt}")

    print("\n=== CHECK PROMPT CLUSTERING SIGNAL (TF-IDF COSINE) ===")
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    vec = TfidfVectorizer(max_features=10000, stop_words="english", ngram_range=(1, 2))
    X = vec.fit_transform(train["text"])
    sim = cosine_similarity(X)
    np.fill_diagonal(sim, -1.0)
    nn_idx = sim.argmax(axis=1)
    same_prompt_nn = (train["prompt_id"].values[nn_idx] == train["prompt_id"].values).mean()
    print(f"1-NN same-prompt accuracy (raw word TF-IDF): {same_prompt_nn:.4f}")

    # Distribution of intra-prompt vs inter-prompt similarities (sample)
    pids = train["prompt_id"].values
    intra = []
    inter = []
    rng = np.random.default_rng(42)
    for i in range(0, len(train), 5):
        same = (pids == pids[i])
        same[i] = False
        intra.extend(sim[i, same])
        diff_idx = rng.choice(np.where(~same)[0], size=20, replace=False)
        inter.extend(sim[i, diff_idx])
    print(f"Intra-prompt cosine: mean={np.mean(intra):.3f}, p10={np.percentile(intra, 10):.3f}, median={np.median(intra):.3f}")
    print(f"Inter-prompt cosine: mean={np.mean(inter):.3f}, p90={np.percentile(inter, 90):.3f}, p99={np.percentile(inter, 99):.3f}")

    print("\n=== SAMPLE PROMPT (first prompt_id) ===")
    p0 = sorted(train["prompt_id"].unique())[0]
    for _, row in train[train["prompt_id"] == p0].head(3).iterrows():
        print(f"\n[{row['model']}] (chars={len(row['text'])}, words={len(row['text'].split())})")
        print(row["text"][:350])


if __name__ == "__main__":
    main()
