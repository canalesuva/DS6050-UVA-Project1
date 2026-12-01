"""Feature-based baselines (B1 handcrafted + ridge, B2 TF-IDF + ridge) and a TF-IDF SES probe."""
import json
import os
import re

import numpy as np

from .metrics import fairness_report


def handcrafted(texts):
    """Ten surface-form features: length, structure, lexical diversity, punctuation, capitalization."""
    rows = []
    for t in texts:
        words = re.findall(r"[A-Za-z']+", t)
        sents = [s for s in re.split(r"[.!?]+", t) if s.strip()]
        paras = [p for p in re.split(r"\n\s*\n|\n", t) if p.strip()]
        nw = max(len(words), 1)
        rows.append([
            np.log1p(len(words)), len(sents), len(paras),
            np.mean([len(w) for w in words]) if words else 0,
            len(set(w.lower() for w in words)) / nw,
            len(words) / max(len(sents), 1),
            t.count(",") / nw, t.count(";") / nw,
            sum(w[0].isupper() for w in words) / nw,
            sum(len(w) >= 7 for w in words) / nw,
        ])
    return np.array(rows)


def _save_run(run_dir, name, cfg, metrics, val, val_pred, te, te_pred):
    os.makedirs(run_dir, exist_ok=True)
    json.dump(dict(cfg, name=name), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)
    val[["id"]].assign(pred=val_pred).to_csv(os.path.join(run_dir, "val_pred.csv"), index=False)
    te[["id"]].assign(pred=te_pred).to_csv(os.path.join(run_dir, "test_pred.csv"), index=False)
    open(os.path.join(run_dir, "done"), "w").close()


def run_features(df, runs_dir):
    """Train B1 and B2 on the train split; write runs/hand and runs/tfidf."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    tr, va, te = (df[df.split == s] for s in ("train", "val", "test"))

    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(handcrafted(tr.text), tr.score)
    pv, pt = m.predict(handcrafted(va.text)), m.predict(handcrafted(te.text))
    _save_run(os.path.join(runs_dir, "hand"), "Handcrafted + Ridge", {"kind": "features"},
              fairness_report(te, pt), va, pv, te, pt)

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=50000, sublinear_tf=True)
    Xtr = vec.fit_transform(tr.text)
    r = Ridge(alpha=3.0).fit(Xtr, tr.score)
    pv, pt = r.predict(vec.transform(va.text)), r.predict(vec.transform(te.text))
    met = fairness_report(te, pt)
    # How predictable is SES from the words alone? (reference point for the encoder probes)
    f_tr, f_te = tr.ses_dis.notna().values, te.ses_dis.notna().values
    clf = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr[f_tr], tr.ses_dis[f_tr])
    met["probe_auc"] = float(roc_auc_score(te.ses_dis[f_te], clf.predict_proba(vec.transform(te.text[f_te]))[:, 1]))
    _save_run(os.path.join(runs_dir, "tfidf"), "TF-IDF (1--2 gram) + Ridge", {"kind": "features"},
              met, va, pv, te, pt)
    print("features: done")
