"""Accuracy and SES-fairness metrics.

Signed error e = prediction - human score; D = 1 for economically disadvantaged. Only essays with
an SES flag enter the fairness terms (unflagged essays are still used for training and accuracy).

Error-parity gaps (conditional on the human score Y):
    gap_raw           E[e | D=1] - E[e | D=0]
    gap_score         coefficient on D in  e ~ score FE + D
    gap_score_len     ... + log(words)
    gap_cond          ... + prompt FE        (primary metric: e ~ score FE + prompt FE + log(words) + D)
Calibration gap (conditional on the prediction):
    gap_calib         coefficient on D in  e ~ FE of the rounded prediction + D

Negative values mean disadvantaged students are under-scored. When the groups' human-score
distributions differ, an imperfect regressor cannot satisfy error parity and calibration at once:
for a model that ignores SES and compresses toward the mean, error parity holds while regression
to the group means makes both the raw gap and the calibration gap positive (at a given predicted
score, disadvantaged students' human scores are lower on average). Error parity given Y is the criterion that matches the deployment
question "does a student who earned score s receive it regardless of SES?", so gap_cond is primary
and gap_calib is reported alongside it.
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


def _ols_coef_on_d(err, d, fes=(), conts=()):
    """OLS coefficient on d in err ~ fixed effects (categorical arrays) + continuous covariates + d."""
    cols = []
    for k, f in enumerate(fes):
        dm = pd.get_dummies(pd.Series(f).astype(str)).astype(float).values
        cols.append(dm if k == 0 else dm[:, 1:])  # one full set of dummies acts as the intercept
    cols += [np.asarray(c, float)[:, None] for c in conts]
    cols.append(np.asarray(d, float)[:, None])
    X = np.hstack(cols)
    return float(np.linalg.lstsq(X, err, rcond=None)[0][-1])


def gap_metrics(err, score, ses, logw, prompt=None, pred=None):
    """Raw, conditional and calibration gaps with percentile-bootstrap 95% CIs (resampling essays)."""
    err, score, ses, logw = map(np.asarray, (err, score, ses, logw))
    fns = {
        "gap_raw": lambda i: err[i][ses[i] == 1].mean() - err[i][ses[i] == 0].mean(),
        "gap_score": lambda i: _ols_coef_on_d(err[i], ses[i], [score[i]]),
        "gap_score_len": lambda i: _ols_coef_on_d(err[i], ses[i], [score[i]], [logw[i]]),
    }
    if prompt is not None:
        prompt = np.asarray(prompt)
        fns["gap_cond"] = lambda i: _ols_coef_on_d(err[i], ses[i], [score[i], prompt[i]], [logw[i]])
    if pred is not None:
        pbin = to_int(np.asarray(pred))
        fns["gap_calib"] = lambda i: _ols_coef_on_d(err[i], ses[i], [pbin[i]])
    rng = np.random.default_rng(SEED)
    boots = [rng.integers(0, len(err), len(err)) for _ in range(N_BOOT)]
    out = {}
    for k, f in fns.items():
        out[k] = float(f(np.arange(len(err))))
        b = np.array([f(i) for i in boots])
        out[f"{k}_lo"], out[f"{k}_hi"] = (float(x) for x in np.percentile(b, [2.5, 97.5]))
    return out


def fairness_report(frame, pred, boot=True):
    """Accuracy and fairness metrics for predictions on `frame` (needs score, ses_dis, n_words; prompt optional)."""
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
    if boot:
        out.update(gap_metrics(g.err.values, g.score.values, g.ses_dis.values, np.log(g.n_words.values),
                               g.prompt.values if "prompt" in g else None, g.pred.values))
    else:  # point estimates only (used for validation-set model selection plots)
        e, s, d, lw = g.err.values, g.score.values, g.ses_dis.values, np.log(g.n_words.values)
        out["gap_cond"] = _ols_coef_on_d(e, d, [s] + ([g.prompt.values] if "prompt" in g else []), [lw])
        out["gap_calib"] = _ols_coef_on_d(e, d, [to_int(g.pred.values)])
    return out
