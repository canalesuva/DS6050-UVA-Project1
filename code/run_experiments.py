#!/usr/bin/env python3
"""Run the experiments for "Does the Scorer Widen the Gap?" (DS 6050, UVA).

Stages
  features     B1 handcrafted + ridge, B2 TF-IDF + ridge (CPU, ~5 min)
  transformer  one transformer run configured from the command line
  plan         every run in PLAN, in order, skipping runs that already finished (resumable)
  report       rebuild tables and figures from saved runs only

All outputs go under --paper_dir (the Overleaf project root):
  results/runs/<tag>/   config.json, metrics.json, val_pred.csv, test_pred.csv, train_log.csv
  results/*.tex         tables that main.tex \\input's;  results/summary.json  key numbers
  figs/*.pdf            figures that main.tex includes

Examples
  python run_experiments.py --stage features
  python run_experiments.py --stage plan --paper_dir /content/drive/MyDrive/ds6050
  python run_experiments.py --stage transformer --tag try --max_len 256 --epochs 1
"""
import argparse
import json
import os
import platform
import shutil

import numpy as np
import pandas as pd

from fairaes.data import load_data, make_splits, spellfix

# Ordered by priority (Milestone II feedback): main model x 3 seeds, M2, two RQ2 probes, then M1 if time.
PLAN = [
    dict(tag="deberta_s512_seed42"),                              # main model
    dict(tag="reweight_seed42", reweight=True),                   # M2 reweighing (RQ3)
    dict(tag="deberta_s512_seed13", seed=13),                     # seed variance
    dict(tag="deberta_s512_seed7", seed=7),
    dict(tag="headtail_seed42", trunc="headtail"),                # RQ2 (i): first 512 vs head+tail 256+256
    dict(tag="spellfix_seed42", spellfix=True),                   # RQ2 (ii): mechanics control
    dict(tag="adv0.5_seed42", adv_lambda=0.5, probe=True),        # M1, only if time allows
]


def write_meta(df, res_dir):
    """Per-essay metadata for val/test and corpus statistics, so the report never needs the raw CSV."""
    cols = [c for c in ["id", "score", "prompt", "ses_dis", "ell_bin", "n_words", "misspell_per100"] if c in df]
    for s in ("val", "test"):
        df[df.split == s][cols].to_csv(os.path.join(res_dir, f"{s}_meta.csv"), index=False)
    df[df.split == "test"][["id", "text"]].to_csv(os.path.join(res_dir, "test_text.csv"), index=False)

    def stats(g):
        d = {"n": int(len(g)), "score_mean": float(g.score.mean()), "score_sd": float(g.score.std()),
             "words_median": float(g.n_words.median())}
        if "misspell_per100" in g:
            d["misspell_per100"] = float(g.misspell_per100.mean())
        return d
    summ = {"dis": stats(df[df.ses_dis == 1]), "not": stats(df[df.ses_dis == 0]),
            "unk": stats(df[df.ses_dis.isna()]), "all": stats(df),
            "test_flagged": {"dis": int(((df.split == "test") & (df.ses_dis == 1)).sum()),
                             "not": int(((df.split == "test") & (df.ses_dis == 0)).sum())}}
    json.dump(summ, open(os.path.join(res_dir, "data_summary.json"), "w"), indent=2)


def write_environment(res_dir):
    """Record exact library versions (used to pin requirements.txt)."""
    import importlib.metadata as md
    lines = [f"python=={platform.python_version()}"]
    for pkg in ["numpy", "pandas", "scikit-learn", "matplotlib", "torch", "transformers", "tokenizers",
                "sentencepiece", "protobuf", "gdown", "pyspellchecker"]:
        try:
            lines.append(f"{pkg}=={md.version(pkg)}")
        except md.PackageNotFoundError:
            pass
    try:
        import torch
        if torch.cuda.is_available():
            lines.append(f"# GPU: {torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}")
    except ImportError:
        pass
    open(os.path.join(res_dir, "environment.txt"), "w").write("\n".join(lines) + "\n")


def run_one(df, spec, runs_dir, data_dir, force=False):
    from fairaes.neural import RunConfig, train_and_eval
    cfg = RunConfig(**spec)
    run_dir = os.path.join(runs_dir, cfg.tag)
    if os.path.exists(os.path.join(run_dir, "done")) and not force:
        print(f"[{cfg.tag}] already done -- skipping")
        return
    shutil.rmtree(run_dir, ignore_errors=True)  # discard partial output from an interrupted run
    d = spellfix(df, os.path.join(data_dir, "spellfix_cache.csv")) if cfg.spellfix else df
    train_and_eval(d, cfg, run_dir)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["features", "transformer", "plan", "report"], default="features")
    ap.add_argument("--data", default="data/persuade_corpus_2.0_train.csv")
    ap.add_argument("--paper_dir", default="..", help="Overleaf project root (results/ and figs/ go here)")
    ap.add_argument("--max_runs", type=int, default=len(PLAN), help="plan: run only the first N entries")
    ap.add_argument("--force", action="store_true", help="re-run even if a run is marked done")
    # single transformer run
    ap.add_argument("--tag", default="custom")
    ap.add_argument("--model", default="microsoft/deberta-v3-small")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--trunc", choices=["head", "headtail"], default="head")
    ap.add_argument("--probe", action="store_true", help="also fit the SES linear probe")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--adv_lambda", type=float, default=0.0)
    ap.add_argument("--reweight", action="store_true")
    ap.add_argument("--spellfix", action="store_true")
    ap.add_argument("--no_amp", action="store_true", help="train in fp32 (slower)")
    a = ap.parse_args()

    res_dir, fig_dir = os.path.join(a.paper_dir, "results"), os.path.join(a.paper_dir, "figs")
    runs_dir = os.path.join(res_dir, "runs")
    data_dir = os.path.dirname(a.data) or "."
    for d in (res_dir, fig_dir, runs_dir, data_dir):
        os.makedirs(d, exist_ok=True)

    from fairaes.report import build
    if a.stage == "report":
        build(res_dir, fig_dir)
        return

    df = make_splits(load_data(a.data), os.path.join(res_dir, "splits.csv"))
    cache = os.path.join(data_dir, "spellfix_cache.csv")
    if os.path.exists(cache):  # attach misspelling rates for the data table once they exist
        df = df.merge(pd.read_csv(cache)[["id", "misspell_per100"]], on="id", how="left")
    write_meta(df, res_dir)
    write_environment(res_dir)

    def features_current():
        c = os.path.join(runs_dir, "tfidf", "config.json")
        return os.path.exists(os.path.join(runs_dir, "tfidf", "done")) and json.load(open(c)).get("kind") == "features_v2"
    if a.stage == "features" or (a.stage == "plan" and not features_current()):
        from fairaes.baselines import run_features
        run_features(df, runs_dir)
        build(res_dir, fig_dir)
    if a.stage == "transformer":
        spec = dict(tag=a.tag, model=a.model, max_len=a.max_len, trunc=a.trunc, probe=a.probe, epochs=a.epochs, bs=a.bs, lr=a.lr,
                    seed=a.seed, adv_lambda=a.adv_lambda, reweight=a.reweight, spellfix=a.spellfix, amp=not a.no_amp)
        run_one(df, spec, runs_dir, data_dir, force=a.force)
        build(res_dir, fig_dir)
    if a.stage == "plan":
        for spec in PLAN[:a.max_runs]:
            run_one(df, dict(spec), runs_dir, data_dir, force=a.force)
            if spec.get("spellfix"):
                df = df.drop(columns=["misspell_per100"], errors="ignore").merge(
                    pd.read_csv(cache)[["id", "misspell_per100"]], on="id", how="left")
                write_meta(df, res_dir)
            build(res_dir, fig_dir)  # refresh tables after every run, so partial progress is usable


if __name__ == "__main__":
    main()
