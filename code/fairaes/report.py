"""Build the paper's LaTeX tables, PDF figures and a JSON summary from saved runs.

Reads only results/ (runs/*, test_meta.csv, val_meta.csv, data_summary.json), so it can be re-run
anywhere without the raw corpus. All metrics are recomputed from the saved predictions, so metric
definitions can change without retraining.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from .metrics import fairness_report, gap_metrics

MAIN = "deberta_s512_seed"          # tag prefix of the main configuration (one run per seed)
REF = MAIN + "42"
PRETTY = {
    "hand": "Handcrafted + ridge (B1)",
    "tfidf": "TF-IDF + ridge (B2)",
    "headtail_seed42": "Head+tail truncation (256+256)",
    "spellfix_seed42": "Spelling-normalized input",
    "reweight_seed42": "M2 reweighing",
    "calib": "M3 group calibration$^\\dagger$",
    "adv0.5_seed42": "M1 adversarial ($\\lambda=0.5$)",
}
RQ2 = ["headtail_seed42", "spellfix_seed42"]
RQ3 = ["reweight_seed42", "calib", "adv0.5_seed42"]
GAPS = [("gap_raw", "Raw"), ("gap_cond", "$\\mid Y$, length, prompt"), ("gap_calib", "$\\mid \\hat{Y}$ (calibration)")]


def _ci(m, k):
    return f"${m[k]:+.3f}$\\,{{\\scriptsize$[{m[k + '_lo']:+.2f}, {m[k + '_hi']:+.2f}]$}}"


def _wrap(body):
    """Scale a wide tabular to the text width."""
    return "\\resizebox{\\linewidth}{!}{%\n" + body + "}\n"


def _load_runs(runs_dir, test_meta, val_meta):
    runs = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        if not os.path.exists(os.path.join(d, "done")) or not os.path.exists(os.path.join(d, "test_pred.csv")):
            continue
        tag = os.path.basename(d)
        r = {"stored": json.load(open(os.path.join(d, "metrics.json"))),
             "test": test_meta.merge(pd.read_csv(os.path.join(d, "test_pred.csv")), on="id")}
        if os.path.exists(os.path.join(d, "val_pred.csv")):
            r["val"] = val_meta.merge(pd.read_csv(os.path.join(d, "val_pred.csv")), on="id")
        if os.path.exists(os.path.join(d, "train_log.csv")):
            r["log"] = pd.read_csv(os.path.join(d, "train_log.csv"))
        runs[tag] = r
    return runs


def _calibrate(fit, apply):
    """M3: per-SES-group linear map pred -> score fitted on `fit`, applied to `apply` (needs SES at test time)."""
    out = apply.pred.values.astype(float).copy()
    for g in (0.0, 1.0, None):
        fm = fit.ses_dis.isna() if g is None else fit.ses_dis == g
        am = (apply.ses_dis.isna() if g is None else apply.ses_dis == g).values
        if fm.sum() >= 10 and am.any():
            b, a = np.polyfit(fit.pred[fm], fit.score[fm], 1)
            out[am] = a + b * apply.pred.values[am]
    return apply.assign(pred=out)


def build(res_dir, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    os.makedirs(fig_dir, exist_ok=True)

    test_meta = pd.read_csv(os.path.join(res_dir, "test_meta.csv"))
    val_meta = pd.read_csv(os.path.join(res_dir, "val_meta.csv"))
    data_sum = json.load(open(os.path.join(res_dir, "data_summary.json")))
    runs = _load_runs(os.path.join(res_dir, "runs"), test_meta, val_meta)
    summary = {"runs": sorted(runs)}

    # Recompute every metric from predictions; keep stored extras (probe AUC, train time).
    M, V = {}, {}
    for t, r in runs.items():
        M[t] = {**{k: v for k, v in r["stored"].items() if k in ("probe_auc", "train_minutes", "amp")},
                **fairness_report(r["test"], r["test"].pred.values)}
        if "val" in r:
            V[t] = fairness_report(r["val"], r["val"].pred.values, boot=False)
    if REF in runs and "val" in runs[REF]:
        cal_test = _calibrate(runs[REF]["val"], runs[REF]["test"])
        M["calib"] = fairness_report(cal_test, cal_test.pred.values)
        # validation point by 2-fold cross-fitting, so it is not fitted on the data it is scored on
        v = runs[REF]["val"].sample(frac=1.0, random_state=0).reset_index(drop=True)
        h = len(v) // 2
        cv = pd.concat([_calibrate(v.iloc[h:], v.iloc[:h]), _calibrate(v.iloc[:h], v.iloc[h:])])
        V["calib"] = fairness_report(cv, cv.pred.values, boot=False)

    # ------------------------------------------------------------------ data table
    has_ms = "misspell_per100" in data_sum["all"]
    rows = []
    for key, lab in [("dis", "Economically disadvantaged"), ("not", "Not disadvantaged"),
                     ("unk", "SES not reported"), ("all", "All essays")]:
        s = data_sum[key]
        rows.append(f"{lab} & {s['n']:,} & {s['score_mean']:.2f} & {s['score_sd']:.2f} & {s['words_median']:.0f}"
                    + (f" & {s['misspell_per100']:.1f}" if has_ms else "") + " \\\\")
    with open(os.path.join(res_dir, "data_table.tex"), "w") as f:
        f.write("\\begin{tabular}{lrrrr" + ("r" if has_ms else "") + "}\n\\toprule\n"
                "Group & Essays & Mean score & SD & Median words" + (" & Misspellings/100 w." if has_ms else "")
                + " \\\\\n\\midrule\n" + "\n".join(rows[:3]) + "\n\\midrule\n" + rows[3] + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------------------- Table 1: main comparison
    seeds = sorted(t for t in runs if t.startswith(MAIN))
    main_rows = [(PRETTY[t], f"{M[t]['qwk']:.3f}", f"{M[t]['mae']:.3f}", M[t]) for t in ("hand", "tfidf") if t in M]
    if seeds:
        errs = [np.clip(runs[t]["test"].pred.values, 1, 6) - runs[t]["test"].score.values for t in seeds]
        t0 = runs[seeds[0]]["test"]
        g = t0.ses_dis.notna().values
        pred_mean = t0.score.values + np.mean(errs, axis=0)
        # OLS is linear in the outcome, so gaps of the seed-averaged error equal the mean of per-seed gaps
        gm = gap_metrics(np.mean(errs, axis=0)[g], t0.score.values[g], t0.ses_dis.values[g],
                         np.log(t0.n_words.values[g]), t0.prompt.values[g], pred_mean[g])
        q, a = [M[t]["qwk"] for t in seeds], [M[t]["mae"] for t in seeds]
        sd = (lambda xs: f"\\,{{\\scriptsize$\\pm${np.std(xs, ddof=1):.3f}}}") if len(seeds) > 1 else (lambda xs: "")
        main_rows.append((f"DeBERTa-v3-small ({len(seeds)} seed{'s' if len(seeds) > 1 else ''})",
                          f"{np.mean(q):.3f}{sd(q)}", f"{np.mean(a):.3f}{sd(a)}", gm))
        summary["main"] = {"seeds": seeds, "qwk_mean": float(np.mean(q)),
                           "qwk_sd": float(np.std(q, ddof=1)) if len(q) > 1 else None,
                           "mae_mean": float(np.mean(a)), **gm,
                           "per_seed": {t: {k: M[t][k] for k in ("qwk", "mae", "gap_cond", "gap_score", "gap_calib")} for t in seeds},
                           "val_qwk_by_seed": {t: V[t]["qwk"] for t in seeds if t in V},
                           "qwk_dis": float(np.mean([M[t]["qwk_dis"] for t in seeds])),
                           "qwk_not": float(np.mean([M[t]["qwk_not"] for t in seeds])),
                           "mae_dis": float(np.mean([M[t]["mae_dis"] for t in seeds])),
                           "mae_not": float(np.mean([M[t]["mae_not"] for t in seeds]))}
    if main_rows:
        lines = [f"{n} & {q} & {a} & " + " & ".join(_ci(m, k) for k, _ in GAPS) + " \\\\" for n, q, a, m in main_rows]
        with open(os.path.join(res_dir, "main_table.tex"), "w") as f:
            f.write(_wrap("\\begin{tabular}{lccccc}\n\\toprule\n & & & \\multicolumn{3}{c}{SES gap in $\\hat{Y}-Y$ (disadv.\\ $-$ not)} \\\\\n"
                          "\\cmidrule(lr){4-6}\nModel & QWK $\\uparrow$ & MAE $\\downarrow$ & "
                          + " & ".join(lab for _, lab in GAPS) + " \\\\\n\\midrule\n" + "\n".join(lines)
                          + "\n\\bottomrule\n\\end{tabular}\n"))
    summary["baselines"] = {t: M[t] for t in ("hand", "tfidf") if t in M}

    # --------------------------------------------- Table 2: RQ2 probes and RQ3 mitigation
    if REF in M:
        def row(t, label=None):
            m = M[t]
            vq = f"{V[t]['qwk']:.3f}" if t in V else "--"
            return (f"{label or PRETTY.get(t, t)} & {vq} & {m['qwk']:.3f} & {m['mae']:.3f} & "
                    f"{_ci(m, 'gap_cond')} & {_ci(m, 'gap_calib')} \\\\")
        body = [row(REF, "DeBERTa-v3-small, first 512 tokens (reference)")]
        r2, r3 = [t for t in RQ2 if t in M], [t for t in RQ3 if t in M]
        if r2:
            body += ["\\midrule", "\\multicolumn{6}{l}{\\textit{RQ2: where does the gap come from?}} \\\\"] + [row(t) for t in r2]
        if r3:
            body += ["\\midrule", "\\multicolumn{6}{l}{\\textit{RQ3: mitigation}} \\\\"] + [row(t) for t in r3]
        with open(os.path.join(res_dir, "ablation_table.tex"), "w") as f:
            f.write(_wrap("\\begin{tabular}{lccccc}\n\\toprule\nSetting (seed 42) & Val QWK & Test QWK $\\uparrow$ & MAE $\\downarrow$ & "
                          "Gap $\\mid Y$, len., prompt & Calibration gap \\\\\n\\midrule\n" + "\n".join(body)
                          + "\n\\bottomrule\n\\end{tabular}\n"))
        summary["table2"] = {t: {**{k: v for k, v in M[t].items() if not k.startswith(("n_", "human"))},
                                 "val_qwk": V.get(t, {}).get("qwk"), "val_gap_cond": V.get(t, {}).get("gap_cond")}
                             for t in [REF] + RQ2 + RQ3 if t in M}

    # ----------------------------------------------------- Table 3: SES x ELL slice
    slice_models = [t for t in ("tfidf", REF) if t in runs]
    if slice_models and "ell_bin" in test_meta:
        cells = [(1, 1, "Disadv., ELL"), (1, 0, "Disadv., not ELL"), (0, 1, "Not disadv., ELL"), (0, 0, "Not disadv., not ELL")]
        lines, sl = [], {}
        for s_, e_, lab in cells:
            parts = []
            for t in slice_models:
                p = runs[t]["test"]
                c = p[(p.ses_dis == s_) & (p.ell_bin == e_)]
                err = np.clip(c.pred, 1, 6) - c.score
                parts.append(f"{err.abs().mean():.3f} & ${err.mean():+.3f}$")
                sl[f"{t}|{lab}"] = {"n": int(len(c)), "mae": float(err.abs().mean()), "mean_err": float(err.mean()),
                                    "human_mean": float(c.score.mean())}
            lines.append(f"{lab} & {len(c)} & {runs[slice_models[-1]]['test'][(runs[slice_models[-1]]['test'].ses_dis == s_) & (runs[slice_models[-1]]['test'].ell_bin == e_)].score.mean():.2f} & " + " & ".join(parts) + " \\\\")
        hdr = " & ".join(f"\\multicolumn{{2}}{{c}}{{{'TF-IDF (B2)' if t == 'tfidf' else 'DeBERTa-v3-small'}}}" for t in slice_models)
        sub = " & ".join("MAE & Mean err." for _ in slice_models)
        with open(os.path.join(res_dir, "ell_table.tex"), "w") as f:
            f.write("\\begin{tabular}{lrr" + "rr" * len(slice_models) + "}\n\\toprule\n & & & " + hdr + " \\\\\n"
                    + "".join(f"\\cmidrule(lr){{{4 + 2 * i}-{5 + 2 * i}}}" for i in range(len(slice_models)))
                    + "\nGroup & $n$ & Human mean & " + sub + " \\\\\n\\midrule\n" + "\n".join(lines)
                    + "\n\\bottomrule\n\\end{tabular}\n")
        summary["ses_ell_slice"] = sl

    # ------------------------------------------------------------------ figures
    show = [t for t in ("hand", "tfidf", REF) if t in runs]
    names = {"hand": "Handcrafted (B1)", "tfidf": "TF-IDF (B2)", REF: "DeBERTa-v3-small"}
    if not show:
        json.dump(summary, open(os.path.join(res_dir, "summary.json"), "w"), indent=2, default=float)
        print("report: no baseline or main runs yet -- figures skipped")
        return

    fig, axes = plt.subplots(1, len(show), figsize=(2.2 * len(show), 2.0), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], show):
        p = runs[t]["test"].dropna(subset=["ses_dis"]).copy()
        p["err"] = np.clip(p.pred, 1, 6) - p.score
        for v, lab, mk in [(1, "Disadv.", "o"), (0, "Not disadv.", "s")]:
            s = p[p.ses_dis == v].groupby("score").err.agg(["mean", "sem", "count"])
            s = s[s["count"] >= 20]
            ax.errorbar(s.index + (0.08 if v else -0.08), s["mean"], yerr=1.96 * s["sem"], marker=mk, ms=3, lw=1, capsize=2, label=lab)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(names[t]); ax.set_xlabel("Human score $Y$")
    axes[0][0].set_ylabel("Mean signed error $\\hat{Y}-Y$")
    axes[0][-1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "signed_error_by_score.pdf")); plt.close(fig)

    # error by length quintile: reference vs head+tail truncation
    p = runs[show[-1]]["test"].copy()
    p["len_q"] = pd.qcut(p.n_words, 5, labels=False)
    fig, ax = plt.subplots(figsize=(3.2, 2.1))
    series = [(show[-1], "First 512", "-")] + ([("headtail_seed42", "Head+tail", "--")] if "headtail_seed42" in runs else [])
    for t, lab, ls in series:
        q = runs[t]["test"].copy()
        q["len_q"] = pd.qcut(q.n_words, 5, labels=False)
        q["err"] = np.clip(q.pred, 1, 6) - q.score
        for v, gl, c in [(1, "disadv.", "C0"), (0, "not", "C1")]:
            s = q[q.ses_dis == v].groupby("len_q").err.apply(lambda x: x.abs().mean())
            ax.plot(s.index, s.values, ls=ls, marker="o", ms=2.5, color=c, label=f"{lab}, {gl}")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"Q{i + 1}" for i in range(5)])
    ax.set_xlabel("Essay length quintile"); ax.set_ylabel("MAE"); ax.legend(frameon=False, fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "error_by_length.pdf")); plt.close(fig)

    if "n_tok" in p:
        summary["share_over_512_tokens"] = {k: float((p[p.ses_dis == v].n_tok > 512).mean()) for k, v in (("dis", 1), ("not", 0))}
        summary["share_over_512_tokens"]["all"] = float((p.n_tok > 512).mean())
    q = p.dropna(subset=["ses_dis"]).copy()
    q["err"] = np.clip(q.pred, 1, 6) - q.score
    summary["within_length_quintile_gap"] = {int(k): float(g[g.ses_dis == 1].err.mean() - g[g.ses_dis == 0].err.mean())
                                             for k, g in q.groupby("len_q")}
    if os.path.exists(os.path.join(res_dir, "test_text.csv")):
        big = p.assign(abs_err=(np.clip(p.pred, 1, 6) - p.score).abs()).sort_values("abs_err", ascending=False).head(50)
        big.merge(pd.read_csv(os.path.join(res_dir, "test_text.csv")), on="id").to_csv(os.path.join(res_dir, "largest_errors.csv"), index=False)
        summary["largest50_score_counts"] = {int(k): int(v) for k, v in big.score.value_counts().items()}
        summary["largest50_over"] = int((np.clip(big.pred, 1, 6) > big.score).sum())
        summary["largest50_low"] = int((big.score <= 3).sum())
    # shrinkage bound: if predictions shrank to group means with within-group reliability k,
    # the score-conditional gap would be (1 - k) * (mu_dis - mu_not)
    f = p.dropna(subset=["ses_dis"])
    k = 1 - float(((np.clip(f.pred, 1, 6) - f.score) ** 2).mean()) / float(f.groupby("ses_dis").score.var().mean())
    summary["shrinkage"] = {"k": k, "bound": (1 - k) * (data_sum["dis"]["score_mean"] - data_sum["not"]["score_mean"])}

    if REF in runs and "log" in runs[REF]:
        lg = runs[REF]["log"]
        fig, a1 = plt.subplots(figsize=(3.2, 2.1))
        a1.plot(lg.epoch, lg.train_mse, marker="o", ms=3, label="Train MSE")
        a1.plot(lg.epoch, lg.val_mse, marker="s", ms=3, label="Val MSE")
        a1.set_xlabel("Epoch"); a1.set_ylabel("MSE")
        a2 = a1.twinx(); a2.plot(lg.epoch, lg.val_qwk, color="C2", marker="^", ms=3, label="Val QWK"); a2.set_ylabel("Val QWK")
        a2.spines["right"].set_visible(True)
        h, h2 = a1.get_legend_handles_labels(), a2.get_legend_handles_labels()
        a1.legend(h[0] + h2[0], h[1] + h2[1], frameon=False, fontsize=7, loc="center right")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "training_curves.pdf")); plt.close(fig)

    # accuracy-fairness frontier on the validation split (model selection never touches test)
    pts = [t for t in ["hand", "tfidf"] + seeds + RQ3 + RQ2 if t in V]
    if len(pts) > 1:
        fig, ax = plt.subplots(figsize=(3.3, 2.4))
        for t in pts:
            x, y = abs(V[t]["gap_cond"]), V[t]["qwk"]
            kind = "base" if t in ("hand", "tfidf") else ("main" if t.startswith(MAIN) else ("mit" if t in RQ3 else "rq2"))
            ax.scatter(x, y, s=18, marker={"base": "s", "main": "o", "mit": "D", "rq2": "^"}[kind],
                       color={"base": "grey", "main": "C3", "mit": "C0", "rq2": "C2"}[kind], zorder=3)
            lab = {"hand": "B1", "tfidf": "B2", "calib": "M3", "reweight_seed42": "M2", "adv0.5_seed42": "M1",
                   "headtail_seed42": "head+tail", "spellfix_seed42": "spellfix"}.get(t, "seed " + t.replace(MAIN, ""))
            ax.annotate(lab, (x, y), textcoords="offset points", xytext=(4, 2), fontsize=6.5)
        ax.set_xlabel("$|$SES gap$|$ given $Y$, length, prompt (validation)"); ax.set_ylabel("Validation QWK")
        ax.set_xlim(left=0)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fairness_frontier.pdf")); plt.close(fig)
        summary["frontier_val"] = {t: {"qwk": V[t]["qwk"], "gap_cond": V[t]["gap_cond"]} for t in pts}

    _write_numbers(res_dir, data_sum, test_meta, M, V, summary)
    json.dump(summary, open(os.path.join(res_dir, "summary.json"), "w"), indent=2, default=float)
    print(f"report: {len(runs)} runs -> tables in {res_dir}, figures in {fig_dir}")


def _write_numbers(res_dir, data_sum, test_meta, M, V, summary):
    """LaTeX macros for every number quoted in the text; runs not yet finished render as \\pend."""
    mac = {}
    f3 = lambda x: f"{x:.3f}"
    sg = lambda x: f"${x:+.3f}$"
    ci = lambda m, k: f"$[{m[k + '_lo']:+.3f}, {m[k + '_hi']:+.3f}]$"
    n_flag = data_sum["dis"]["n"] + data_sum["not"]["n"]
    mac.update(NEssays=f"{data_sum['all']['n']:,}", NTest=f"{len(test_meta):,}",
               NTestDis=f"{int((test_meta.ses_dis == 1).sum()):,}", NTestNot=f"{int((test_meta.ses_dis == 0).sum()):,}",
               FlagPct=f"{100 * n_flag / data_sum['all']['n']:.1f}", DisPct=f"{100 * data_sum['dis']['n'] / n_flag:.1f}",
               HumanGap=f"{abs(data_sum['dis']['score_mean'] - data_sum['not']['score_mean']):.2f}",
               HumanDis=f"{data_sum['dis']['score_mean']:.2f}", HumanNot=f"{data_sum['not']['score_mean']:.2f}",
               WordsDis=f"{data_sum['dis']['words_median']:.0f}", WordsNot=f"{data_sum['not']['words_median']:.0f}")
    if "misspell_per100" in data_sum["dis"]:
        mac.update(MisspellDis=f"{data_sum['dis']['misspell_per100']:.1f}", MisspellNot=f"{data_sum['not']['misspell_per100']:.1f}")

    def run_macros(prefix, m, v=None):
        out = {f"{prefix}QWK": f3(m["qwk"]), f"{prefix}MAE": f3(m["mae"]),
               f"{prefix}QWKDis": f3(m["qwk_dis"]), f"{prefix}QWKNot": f3(m["qwk_not"])}
        for k, name in [("gap_raw", "Raw"), ("gap_score", "Score"), ("gap_cond", "Cond"), ("gap_calib", "Calib")]:
            if k in m:
                out[f"{prefix}Gap{name}"] = sg(m[k]); out[f"{prefix}Gap{name}CI"] = ci(m, k)
        if v is not None:
            out[f"{prefix}ValQWK"] = f3(v["qwk"])
            out[f"{prefix}ValGapCalib"] = sg(v["gap_calib"])
        return out
    for t, pre in [("hand", "Bone"), ("tfidf", "Btwo"), ("headtail_seed42", "HT"), ("spellfix_seed42", "SF"),
                   ("reweight_seed42", "RW"), ("calib", "Cal"), ("adv0.5_seed42", "Adv"), (REF, "Ref")]:
        if t in M:
            mac.update(run_macros(pre, M[t], V.get(t)))
    # SES linear-probe AUCs, read from stored metrics (includes the forward-only pretrained probe run)
    for tag, key, name in [("hand", "probe_auc", "ProbeHand"), ("hand", "probe_auc_length", "ProbeLen"),
                           ("tfidf", "probe_auc", "ProbeTfidf"), ("pretrained_probe", "probe_auc", "ProbePre"),
                           (REF, "probe_auc", "ProbeFT")]:
        mp = os.path.join(res_dir, "runs", tag, "metrics.json")
        if os.path.exists(mp) and key in json.load(open(mp)):
            mac[name] = f3(json.load(open(mp))[key])
    if "main" in summary:  # shrinkage bound: gap if predictions shrank fully to the group means
        mac["HumanGapNum"] = f"{abs(data_sum['dis']['score_mean'] - data_sum['not']['score_mean']):.2f}"
    if "main" in summary:
        s = summary["main"]
        mac.update(NSeeds=str(len(s["seeds"])), MainQWK=f3(s["qwk_mean"]), MainMAE=f3(s["mae_mean"]),
                   MainQWKsd=f3(s["qwk_sd"]) if s["qwk_sd"] is not None else "--",
                   MainQWKDis=f3(s["qwk_dis"]), MainQWKNot=f3(s["qwk_not"]))
        for k, name in [("gap_raw", "Raw"), ("gap_score", "Score"), ("gap_cond", "Cond"), ("gap_calib", "Calib")]:
            mac[f"MainGap{name}"] = sg(s[k]); mac[f"MainGap{name}CI"] = ci(s, k)
        gc = [v["gap_cond"] for v in s["per_seed"].values()]
        mac["MainGapCondMin"], mac["MainGapCondMax"] = sg(min(gc)), sg(max(gc))
    if REF in M and "reweight_seed42" in M:
        dq = M["reweight_seed42"]["qwk"] - M[REF]["qwk"]
        dg = abs(M[REF]["gap_cond"]) - abs(M["reweight_seed42"]["gap_cond"])
        mac["RWDeltaQWK"] = f"{dq:+.3f}"
        mac["RWGapClosed"] = f"{dg:.3f}"
        mac["RWGapClosedPct"] = f"{100 * dg / abs(M[REF]['gap_cond']):.0f}" if M[REF]["gap_cond"] else "--"
    if "share_over_512_tokens" in summary:
        o = summary["share_over_512_tokens"]
        mac.update(OverDis=f"{100 * o['dis']:.0f}", OverNot=f"{100 * o['not']:.0f}", OverAll=f"{100 * o['all']:.0f}")
    if "largest50_score_counts" in summary:
        c = summary["largest50_score_counts"]
        mac.update(BigOne=str(c.get(1, 0)), BigHigh=str(c.get(5, 0) + c.get(6, 0)),
                   BigOver=str(summary.get("largest50_over", "--")), BigLow=str(summary.get("largest50_low", "--")))
    if "shrinkage" in summary:
        mac.update(ShrinkK=f"{summary['shrinkage']['k']:.2f}", ShrinkBound=sg(summary["shrinkage"]["bound"]))
    sl = summary.get("ses_ell_slice", {})
    for key, pre in [(f"{REF}|Disadv., ELL", "SliceDisEll"), (f"{REF}|Disadv., not ELL", "SliceDisNoEll"),
                     (f"{REF}|Not disadv., ELL", "SliceNotEll"), (f"{REF}|Not disadv., not ELL", "SliceNotNoEll")]:
        if key in sl:
            mac[f"{pre}MAE"] = f3(sl[key]["mae"]); mac[f"{pre}Err"] = sg(sl[key]["mean_err"]); mac[f"{pre}N"] = str(sl[key]["n"])
    with open(os.path.join(res_dir, "numbers.tex"), "w") as f:
        f.write("% generated by code/fairaes/report.py -- do not edit\n")
        for k, v in mac.items():
            f.write(f"\\renewcommand{{\\{k}}}{{{v}}}\n")
