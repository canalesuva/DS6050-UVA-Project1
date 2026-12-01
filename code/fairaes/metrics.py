"""Accuracy and SES-fairness metrics.

Signed error e = prediction - human score; D = 1 for economically disadvantaged.

    raw gap        E[e | D=1] - E[e | D=0]
    gap | score    coefficient on D in  e ~ score fixed effects + D
    gap | score,len  same, adding log(essay length)

A negative gap means disadvantaged students are under-scored relative to peers. The raw gap
is confounded by regression to the mean (models compress toward the mean and the groups have
different human-score distributions); the conditional gaps remove that confound.
"""
import numpy as np
import pandas as pd

SCORE_MIN, SCORE_MAX = 1, 6
N_BOOT = 1000
SEED = 42


def qwk(y, p):
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(y, p, weights="quadratic"))


def to_int(p):
    return np.clip(np.rint(p), SCORE_MIN, SCORE_MAX).astype(int)


def _design(score, ses, logw=None):
    X = pd.get_dummies(pd.Series(score).astype(int)).astype(float).values
    cols = [X, np.asarray(ses, float)[:, None]]
    if logw is not None:
        cols.append(np.asarray(logw, float)[:, None])
    return np.hstack(cols), X.shape[1]  # index of the SES coefficient


def _cond_gap(err, score, ses, logw=None):
    X, j = _design(score, ses, logw)
    return float(np.linalg.lstsq(X, err, rcond=None)[0][j])


def fairness_report(frame, pred):
    """Accuracy and fairness metrics for predictions on `frame` (needs score, ses_dis, n_words)."""
    t = frame.assign(pred=np.clip(np.asarray(pred, float), SCORE_MIN, SCORE_MAX)).reset_index(drop=True)
    t["err"] = t.pred - t.score
    out = {"n": len(t), "qwk": qwk(t.score, to_int(t.pred)), "mae": float(t.err.abs().mean())}
    g = t[t.ses_dis.notna()].reset_index(drop=True)
    for name, sub in [("dis", g[g.ses_dis == 1]), ("not", g[g.ses_dis == 0])]:
        out[f"n_{name}"] = len(sub)
        out[f"qwk_{name}"] = qwk(sub.score, to_int(sub.pred))
        out[f"mae_{name}"] = float(sub.err.abs().mean())
        out[f"err_{name}"] = float(sub.err.mean())
        out[f"human_{name}"] = float(sub.score.mean())
    out.update(gap_metrics(g.err.values, g.score.values, g.ses_dis.values, np.log(g.n_words.values)))
    return out


def gap_metrics(err, score, ses, logw):
    """Raw and conditional gaps with percentile-bootstrap 95% CIs (resampling essays)."""
    err, score, ses, logw = map(np.asarray, (err, score, ses, logw))
    fns = {
        "gap_raw": lambda i: err[i][ses[i] == 1].mean() - err[i][ses[i] == 0].mean(),
        "gap_score": lambda i: _cond_gap(err[i], score[i], ses[i]),
        "gap_score_len": lambda i: _cond_gap(err[i], score[i], ses[i], logw[i]),
    }
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(err), len(err)) for _ in range(N_BOOT)]
    out = {}
    for k, f in fns.items():
        out[k] = float(f(np.arange(len(err))))
        b = np.array([f(i) for i in boots])
        out[f"{k}_lo"], out[f"{k}_hi"] = (float(x) for x in np.percentile(b, [2.5, 97.5]))
    return out
