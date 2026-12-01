"""Build the paper's LaTeX tables, PDF figures and a JSON summary from saved runs.

Reads only results/ (runs/*, test_meta.csv, val_meta.csv, data_summary.json), so it can be
re-run anywhere without the raw corpus.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

from .metrics import fairness_report, gap_metrics, qwk, to_int

MAIN = "deberta_s512_seed"           # tag prefix of the main configuration (one run per seed)
PRETTY = {
    "hand": "Handcrafted + Ridge (B1)",
    "tfidf": "TF-IDF + Ridge (B2)",
    "deberta_s256_seed42": "Context 256 tokens",
    "spellfix_seed42": "Spelling-normalized input",
    "deberta_base_s512_seed42": "DeBERTa-v3-base",
    "reweight_seed42": "M2 reweighing",
    "adv0.1_seed42": r"M1 adversarial, $\lambda=0.1$",
    "adv0.5_seed42": r"M1 adversarial, $\lambda=0.5$",
    "adv1.0_seed42": r"M1 adversarial, $\lambda=1.0$",
    "calib": "M3 group calibration",
    "pretrained_probe": "Pretrained encoder, not fine-tuned",
}
ABLATIONS = ["deberta_s256_seed42", "spellfix_seed42", "deberta_base_s512_seed42"]
MITIGATIONS = ["reweight_seed42", "adv0.1_seed42", "adv0.5_seed42", "adv1.0_seed42", "calib"]


def _load_runs(runs_dir):
    runs = {}
    for d in sorted(glob.glob(os.path.join(runs_dir, "*"))):
        if not os.path.exists(os.path.join(d, "done")):
            continue
        tag = os.path.basename(d)
        r = {"metrics": json.load(open(os.path.join(d, "metrics.json")))}
        for name in ("test_pred", "val_pred", "train_log"):
            p = os.path.join(d, f"{name}.csv")
            if os.path.exists(p):
                r[name] = pd.read_csv(p)
        runs[tag] = r
    return runs


def _ci(v, lo, hi):
    return f"${v:+.3f}$\\,{{\\scriptsize$[{lo:+.2f}, {hi:+.2f}]$}}"


def _calibrate(run, val_meta, test_meta):
    """M3: per-SES-group linear recalibration fitted on validation predictions."""
    v = val_meta.merge(run["val_pred"], on="id")
    t = test_meta.merge(run["test_pred"][["id", "pred"]], on="id")
    out = t.pred.values.copy()
    for g in (0.0, 1.0, None):
        vm = v.ses_dis.isna() if g is None else v.ses_dis == g
        tm = (t.ses_dis.isna() if g is None else t.ses_dis == g).values
        if vm.sum() < 10 or tm.sum() == 0:
            continue
        b, a = np.polyfit(v.pred[vm], v.score[vm], 1)
        out[tm] = a + b * t.pred.values[tm]
    return t.assign(pred=out)


def build(res_dir, fig_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    os.makedirs(fig_dir, exist_ok=True)

    test_meta = pd.read_csv(os.path.join(res_dir, "test_meta.csv"))
    val_meta = pd.read_csv(os.path.join(res_dir, "val_meta.csv"))
    data_sum = json.load(open(os.path.join(res_dir, "data_summary.json")))
    runs = _load_runs(os.path.join(res_dir, "runs"))
    summary = {"runs": sorted(runs)}

    # ------------------------------------------------------------------ data table
    rows = []
    for key, lab in [("dis", "Economically disadvantaged"), ("not", "Not disadvantaged"),
                     ("unk", "SES not reported"), ("all", "All essays")]:
        s = data_sum[key]
        extra = f" & {s['misspell_per100']:.1f}" if "misspell_per100" in s else ""
        rows.append(f"{lab} & {s['n']:,} & {s['score_mean']:.2f} & {s['score_sd']:.2f} & {s['words_median']:.0f}{extra} \\\\")
    has_ms = "misspell_per100" in data_sum["all"]
    with open(os.path.join(res_dir, "data_table.tex"), "w") as f:
        f.write("\\begin{tabular}{lrrrr" + ("r" if has_ms else "") + "}\n\\toprule\n"
                "Group & Essays & Mean score & SD & Median words" + (" & Misspell./100 w." if has_ms else "")
                + " \\\\\n\\midrule\n" + "\n".join(rows[:3]) + "\n\\midrule\n" + rows[3] + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------------------- main model (seed group)
    seeds = sorted(t for t in runs if t.startswith(MAIN))
    main_rows = []
    for tag in ("hand", "tfidf"):
        if tag in runs:
            m = runs[tag]["metrics"]
            main_rows.append((PRETTY[tag], f"{m['qwk']:.3f}", f"{m['mae']:.3f}", m))
    if seeds:
        ms = [runs[t]["metrics"] for t in seeds]
        errs = []
        for t in seeds:
            p = test_meta.merge(runs[t]["test_pred"][["id", "pred"]], on="id")
            errs.append(np.clip(p.pred.values, 1, 6) - p.score.values)
        p0 = test_meta.merge(runs[seeds[0]]["test_pred"][["id", "pred"]], on="id")
        e = np.mean(errs, axis=0)
        g = p0.ses_dis.notna().values
        gm = gap_metrics(e[g], p0.score.values[g], p0.ses_dis.values[g], np.log(p0.n_words.values[g]))
        q = [m["qwk"] for m in ms]
        a = [m["mae"] for m in ms]
        sd = lambda xs: f"\\,{{\\scriptsize$\\pm${np.std(xs, ddof=1):.3f}}}" if len(xs) > 1 else ""
        main_rows.append((f"DeBERTa-v3-small ({len(seeds)} seed{'s' if len(seeds) > 1 else ''})",
                          f"{np.mean(q):.3f}{sd(q)}", f"{np.mean(a):.3f}{sd(a)}", gm))
        summary["main"] = {"seeds": seeds, "qwk_mean": float(np.mean(q)), "qwk_sd": float(np.std(q, ddof=1)) if len(q) > 1 else None,
                           "mae_mean": float(np.mean(a)), **gm,
                           "gap_score_by_seed": [m["gap_score"] for m in ms],
                           "gap_score_len_by_seed": [m["gap_score_len"] for m in ms],
                           "qwk_dis": float(np.mean([m["qwk_dis"] for m in ms])),
                           "qwk_not": float(np.mean([m["qwk_not"] for m in ms])),
                           "probe_auc": float(np.mean([m.get("probe_auc", np.nan) for m in ms]))}
    if main_rows:
        lines = [f"{n} & {q} & {a} & {_ci(m['gap_raw'], m['gap_raw_lo'], m['gap_raw_hi'])} & "
                 f"{_ci(m['gap_score'], m['gap_score_lo'], m['gap_score_hi'])} & "
                 f"{_ci(m['gap_score_len'], m['gap_score_len_lo'], m['gap_score_len_hi'])} \\\\" for n, q, a, m in main_rows]
        with open(os.path.join(res_dir, "main_table.tex"), "w") as f:
            f.write("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lccccc}\n\\toprule\n & & & \\multicolumn{3}{c}{SES gap in signed error (disadv.\\ $-$ not), 95\\% CI} \\\\\n"
                    "\\cmidrule(lr){4-6}\nModel & QWK $\\uparrow$ & MAE $\\downarrow$ & Raw & $\\mid$ score & $\\mid$ score, length \\\\\n"
                    "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")

    # ------------------------------------------- ablation / mitigation table (seed 42)
    ref = f"{MAIN}42"
    derived = {}
    if ref in runs and "val_pred" in runs[ref]:
        cal = _calibrate(runs[ref], val_meta, test_meta)
        derived["calib"] = {"metrics": fairness_report(cal, cal.pred.values), "test_pred": cal[["id", "pred"]]}
    allr = {**runs, **derived}

    def row(tag, label=None):
        m = allr[tag]["metrics"]
        probe = f"{m['probe_auc']:.3f}" if "probe_auc" in m else "--"
        if "qwk" not in m:
            return f"{label or PRETTY.get(tag, tag)} & -- & -- & -- & -- & {probe} \\\\"
        return (f"{label or PRETTY.get(tag, tag)} & {m['qwk']:.3f} & {m['mae']:.3f} & "
                f"{_ci(m['gap_score'], m['gap_score_lo'], m['gap_score_hi'])} & "
                f"{_ci(m['gap_score_len'], m['gap_score_len_lo'], m['gap_score_len_hi'])} & {probe} \\\\")

    if ref in allr:
        body = [row(ref, "Reference: DeBERTa-v3-small, 512 tok.")]
        abl = [t for t in ABLATIONS if t in allr]
        mit = [t for t in MITIGATIONS if t in allr]
        if abl:
            body += ["\\midrule", "\\multicolumn{6}{l}{\\textit{Ablations (RQ2)}} \\\\"] + [row(t) for t in abl]
        if mit:
            body += ["\\midrule", "\\multicolumn{6}{l}{\\textit{Mitigation (RQ3)}} \\\\"] + [row(t) for t in mit]
        probes = [t for t in ("pretrained_probe", "tfidf") if t in allr and "probe_auc" in allr[t]["metrics"]]
        if probes:
            body += ["\\midrule", "\\multicolumn{6}{l}{\\textit{SES probe references}} \\\\"]
            body += [f"{PRETTY[t] if t != 'tfidf' else 'TF-IDF features'} & -- & -- & -- & -- & {allr[t]['metrics']['probe_auc']:.3f} \\\\" for t in probes]
        with open(os.path.join(res_dir, "ablation_table.tex"), "w") as f:
            f.write("\\setlength{\\tabcolsep}{3pt}\n\\begin{tabular}{lccccc}\n\\toprule\nSetting & QWK $\\uparrow$ & MAE $\\downarrow$ & "
                    "Gap $\\mid$ score & Gap $\\mid$ score, length & SES probe AUC \\\\\n\\midrule\n"
                    + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n")
        summary["table2"] = {t: {k: v for k, v in allr[t]["metrics"].items() if not k.startswith(("n_", "human"))}
                             for t in [ref] + ABLATIONS + MITIGATIONS + ["pretrained_probe"] if t in allr}

    # ------------------------------------------------------------- figures
    show = [t for t in ("hand", "tfidf", ref) if t in runs and "test_pred" in runs[t]]
    names = {"hand": "Handcrafted (B1)", "tfidf": "TF-IDF (B2)", ref: "DeBERTa-v3-small"}
    if not show:
        json.dump(summary, open(os.path.join(res_dir, "summary.json"), "w"), indent=2, default=float)
        print("report: no baseline or main runs yet -- figures skipped")
        return
    fig, axes = plt.subplots(1, len(show), figsize=(2.2 * len(show), 2.0), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], show):
        p = test_meta.merge(runs[t]["test_pred"][["id", "pred"]], on="id")
        p["err"] = np.clip(p.pred, 1, 6) - p.score
        p = p.dropna(subset=["ses_dis"])
        for v, lab, mk in [(1, "Disadv.", "o"), (0, "Not disadv.", "s")]:
            s = p[p.ses_dis == v].groupby("score").err.agg(["mean", "sem", "count"])
            s = s[s["count"] >= 20]
            ax.errorbar(s.index + (0.08 if v else -0.08), s["mean"], yerr=1.96 * s["sem"], marker=mk, ms=3, lw=1, capsize=2, label=lab)
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_title(names[t]); ax.set_xlabel("Human score")
    axes[0][0].set_ylabel("Mean signed error")
    axes[0][-1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "signed_error_by_score.pdf")); plt.close(fig)

    best = ref if ref in runs else show[-1]
    p = test_meta.merge(runs[best]["test_pred"], on="id")
    p["abs_err"] = (np.clip(p.pred, 1, 6) - p.score).abs()
    p["len_q"] = pd.qcut(p.n_words, 5, labels=False)
    fig, ax = plt.subplots(figsize=(3.2, 2.0))
    for v, lab in [(1, "Disadv."), (0, "Not disadv.")]:
        s = p[p.ses_dis == v].groupby("len_q").abs_err.mean()
        ax.plot(s.index, s.values, marker="o", ms=3, label=lab)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"Q{i + 1}" for i in range(5)])
    ax.set_xlabel("Essay length quintile"); ax.set_ylabel(f"MAE ({names.get(best, best)})"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "error_by_length.pdf")); plt.close(fig)

    if "n_tok" in p:
        trunc = {}
        for L in (256, 512):
            trunc[L] = {k: float((p[p.ses_dis == v].n_tok > L).mean()) for k, v in (("dis", 1), ("not", 0))}
        summary["truncated_share"] = trunc
    if "ell_bin" in p:
        summary["mae_by_ses_ell"] = {f"ses{int(s)}_ell{int(e)}": {"mae": float(g.abs_err.mean()), "n": int(len(g))}
                                     for (s, e), g in p.dropna(subset=["ses_dis", "ell_bin"]).groupby(["ses_dis", "ell_bin"])}
    if os.path.exists(os.path.join(res_dir, "test_text.csv")):
        big = p.sort_values("abs_err", ascending=False).head(50)
        big.merge(pd.read_csv(os.path.join(res_dir, "test_text.csv")), on="id").to_csv(
            os.path.join(res_dir, "largest_errors.csv"), index=False)
    summary["largest50_score_counts"] = p.sort_values("abs_err", ascending=False).head(50).score.value_counts().to_dict()

    if ref in runs and "train_log" in runs[ref]:
        lg = runs[ref]["train_log"]
        fig, a1 = plt.subplots(figsize=(3.2, 2.0))
        a1.plot(lg.epoch, lg.train_mse, marker="o", ms=3, label="Train MSE")
        a1.plot(lg.epoch, lg.val_mse, marker="s", ms=3, label="Val MSE")
        a1.set_xlabel("Epoch"); a1.set_ylabel("MSE")
        a2 = a1.twinx(); a2.plot(lg.epoch, lg.val_qwk, color="C2", marker="^", ms=3, label="Val QWK"); a2.set_ylabel("QWK")
        a2.spines["right"].set_visible(True)
        h, h2 = a1.get_legend_handles_labels(), a2.get_legend_handles_labels()
        a1.legend(h[0] + h2[0], h[1] + h2[1], frameon=False, fontsize=7, loc="center right")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "training_curves.pdf")); plt.close(fig)

    pts = [t for t in [ref] + MITIGATIONS + ["hand", "tfidf"] if t in allr and "qwk" in allr[t]["metrics"]]
    if len(pts) > 1:
        fig, ax = plt.subplots(figsize=(3.3, 2.3))
        for t in pts:
            m = allr[t]["metrics"]
            base = t in ("hand", "tfidf")
            ax.errorbar(m["gap_score"], m["qwk"], xerr=[[m["gap_score"] - m["gap_score_lo"]], [m["gap_score_hi"] - m["gap_score"]]],
                        fmt="s" if base else "o", ms=4, lw=0.8, capsize=2, color="grey" if base else ("C3" if t == ref else "C0"))
            lab = {ref: "DeBERTa", "hand": "B1", "tfidf": "B2", "calib": "M3", "reweight_seed42": "M2"}.get(t, t.split("_")[0].replace("adv", "M1 λ="))
            ax.annotate(lab, (m["gap_score"], m["qwk"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5)
        ax.axvline(0, color="grey", lw=0.6, ls="--")
        ax.set_xlabel("SES gap | score (negative = under-scored)"); ax.set_ylabel("Test QWK")
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "fairness_frontier.pdf")); plt.close(fig)

    with open(os.path.join(res_dir, "numbers.tex"), "w") as f:
        f.write(f"\\newcommand{{\\NTest}}{{{len(test_meta):,}}}\n"
                f"\\newcommand{{\\HumanGap}}{{{data_sum['dis']['score_mean'] - data_sum['not']['score_mean']:+.2f}}}\n")
    json.dump(summary, open(os.path.join(res_dir, "summary.json"), "w"), indent=2, default=float)
    print(f"report: {len(runs)} runs -> tables in {res_dir}, figures in {fig_dir}")
