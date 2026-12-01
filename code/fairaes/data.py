"""Data loading, train/val/test splits, and spelling normalization for PERSUADE 2.0."""
import os
import re
import sys

import numpy as np
import pandas as pd

# persuade_corpus_2.0_train.csv on the authors' Google Drive
# (last modified 2024-11-14, 616,894,963 bytes)
DRIVE_ID = "13phHyDzIsb0MHyJr6q-B-qIa9P2tM135"
SEED = 42


def _find_col(df, *patterns, required=True):
    """Return the first column whose name matches one of the regex patterns."""
    for p in patterns:
        for c in df.columns:
            if re.fullmatch(p, c, flags=re.I):
                return c
    for p in patterns:
        for c in df.columns:
            if re.search(p, c, flags=re.I):
                return c
    if required:
        sys.exit(f"Could not find a column matching {patterns}. Columns: {list(df.columns)}")
    return None


def _ses_to_binary(v):
    """Map the raw economic-disadvantage label to 1 (disadvantaged), 0 (not) or NaN."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s.startswith("not") or s in {"no", "0", "false", "n"}:
        return 0.0
    if "disadv" in s or s in {"yes", "1", "true", "y"}:
        return 1.0
    return np.nan


def load_data(path):
    """Load the PERSUADE 2.0 training CSV (downloading it if missing), one row per essay.

    Returns columns: id, text, score (1-6), prompt, ses_dis (1/0/NaN), ell_bin, n_words, ...
    """
    if not os.path.exists(path):
        print(f"{path} not found; downloading PERSUADE 2.0 train CSV from Google Drive...")
        import gdown
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        gdown.download(id=DRIVE_ID, output=path, quiet=False)
    raw = pd.read_csv(path, low_memory=False)
    cols = dict(
        id=_find_col(raw, r"essay_id_comp", r"essay_id"),
        text=_find_col(raw, r"full_text"),
        score=_find_col(raw, r"holistic_essay_score", r"holistic.*score"),
        prompt=_find_col(raw, r"prompt_name", r"prompt"),
        ses=_find_col(raw, r"economically_disadvantaged", r"econ"),
        ell=_find_col(raw, r"ell_status", r"ell", required=False),
        task=_find_col(raw, r"task", required=False),
        grade=_find_col(raw, r"grade_level", r"grade", required=False),
    )
    keep = [v for v in cols.values() if v]
    # The raw file has one row per discourse element; keep one row per essay.
    df = raw[keep].drop_duplicates(subset=[cols["id"]]).rename(columns={v: k for k, v in cols.items() if v})
    df = df.dropna(subset=["text", "score"]).reset_index(drop=True)
    df["score"] = df["score"].astype(int)
    df["ses_dis"] = df["ses"].map(_ses_to_binary)
    if "ell" in df:
        df["ell_bin"] = df["ell"].map(
            lambda v: np.nan if pd.isna(v) else float(str(v).strip().lower() in {"yes", "ell", "1", "true"}))
    df["n_words"] = df["text"].str.split().str.len()
    print(f"Loaded {len(df):,} essays | SES flag present: {df.ses_dis.notna().mean():.1%} | "
          f"disadvantaged among flagged: {df.ses_dis.mean():.1%}")
    return df


def make_splits(df, out_csv):
    """80/10/10 train/val/test split stratified by prompt x score (seed 42), cached to out_csv."""
    if os.path.exists(out_csv):
        return df.merge(pd.read_csv(out_csv), on="id", how="left")
    rng = np.random.default_rng(SEED)
    split = np.empty(len(df), dtype=object)
    for _, idx in df.groupby(["prompt", "score"]).groups.items():
        idx = rng.permutation(np.asarray(idx))
        n_te = n_va = int(round(0.1 * len(idx)))
        split[idx[:n_te]] = "test"
        split[idx[n_te:n_te + n_va]] = "val"
        split[idx[n_te + n_va:]] = "train"
    df = df.assign(split=split)
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df[["id", "split"]].to_csv(out_csv, index=False)
    return df


_WORD = re.compile(r"[A-Za-z]+")


def spellfix(df, cache_csv):
    """Return a copy of df with spelling-normalized text, plus a per-essay misspelling rate.

    Uses pyspellchecker with edit distance 1. Only lowercase-insensitive alphabetic tokens
    of length >= 3 that are absent from the dictionary are replaced; capitalization of the
    first letter is preserved. Corrections are cached so the ablation is reproducible.
    """
    if os.path.exists(cache_csv):
        c = pd.read_csv(cache_csv)
        return df.drop(columns=["text"]).merge(c, on="id", how="left")
    from spellchecker import SpellChecker
    sp = SpellChecker(distance=1)
    vocab = set()
    for t in df.text:
        vocab.update(w.lower() for w in _WORD.findall(t) if len(w) >= 3)
    unknown = sp.unknown(vocab)
    fix = {}
    for w in unknown:
        c = sp.correction(w)
        if c and c != w:
            fix[w] = c
    print(f"spellfix: {len(unknown):,} unknown word types, {len(fix):,} corrected")

    def repl(m):
        w = m.group(0)
        c = fix.get(w.lower())
        if c is None:
            return w
        return c[0].upper() + c[1:] if w[0].isupper() else c

    texts, rates = [], []
    for t in df.text:
        n_fix = sum(1 for w in _WORD.findall(t) if w.lower() in unknown and len(w) >= 3)
        texts.append(_WORD.sub(repl, t))
        rates.append(100.0 * n_fix / max(len(t.split()), 1))
    out = pd.DataFrame({"id": df.id, "text": texts, "misspell_per100": rates})
    out.to_csv(cache_csv, index=False)
    return df.drop(columns=["text"]).merge(out, on="id", how="left")
