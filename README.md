# Does the Scorer Widen the Gap? SES Fairness in Automated Essay Scoring

DS 6050 Deep Learning (UVA, Fall 2026) course project.

We test whether neural automated essay scoring (AES) models under-score economically disadvantaged
students (the population served by Title I) *beyond* the gap already present in human scores, find
where any bias comes from (surface form vs. content), and evaluate mitigation, using the public
PERSUADE 2.0 corpus.

## Repository layout

```
main.tex, references.bib, arxiv.sty   paper (Overleaf project root)
results/                              generated tables (*.tex), summary.json, per-run outputs
figs/                                 generated figures (*.pdf)
code/
  run_experiments.py                  command-line entry point (stages: features, transformer, plan, report)
  colab_run_all.ipynb                 one-click Colab notebook for the full experiment plan
  fairaes/
    data.py                           loading, de-duplication, splits, spelling normalization
    metrics.py                        QWK; raw and score-conditional SES gaps with bootstrap CIs
    baselines.py                      handcrafted + ridge, TF-IDF + ridge, TF-IDF SES probe
    neural.py                         DeBERTa-v3 regressor, adversarial debiasing, reweighing, SES probe
    report.py                         LaTeX tables and PDF figures from saved runs
  requirements.txt                    pinned versions
```

## Data

PERSUADE 2.0 (Crossley et al., 2024), CC BY 4.0.
- Source: https://github.com/scrosseye/persuade_corpus_2.0
- File used: `persuade_corpus_2.0_train.csv` (Google Drive id `13phHyDzIsb0MHyJr6q-B-qIa9P2tM135`,
  last modified 2024-11-14, 616,894,963 bytes). Downloaded automatically with `gdown`.

## Reproduce

**Colab (recommended):** open `code/colab_run_all.ipynb` in Google Colab, choose a T4 GPU runtime,
and run all cells. Results are saved to Google Drive; re-running skips finished runs.

**Locally:**
```bash
cd code
pip install -r requirements.txt
python run_experiments.py --stage plan --paper_dir ..      # baselines + all transformer runs
python run_experiments.py --stage report --paper_dir ..    # rebuild tables/figures only
```

Single runs, e.g. one adversarial model:
```bash
python run_experiments.py --stage transformer --tag adv0.5_seed42 --adv_lambda 0.5
```

## Experiment plan (`PLAN` in `run_experiments.py`)

| Tag | Purpose |
|---|---|
| `hand`, `tfidf` | Feature baselines B1, B2 |
| `deberta_s512_seed{42,13,7}` | Main model, DeBERTa-v3-small, 512 tokens, three seeds |
| `pretrained_probe` | SES probe on the frozen pretrained encoder |
| `adv{0.1,0.5,1.0}_seed42` | M1 adversarial debiasing (gradient reversal) |
| `reweight_seed42` | M2 reweighing (Kamiran & Calders) |
| (derived) | M3 per-group linear calibration fitted on validation predictions |
| `deberta_s256_seed42` | Ablation: 256-token context |
| `spellfix_seed42` | Ablation: spelling-normalized input |
| `deberta_base_s512_seed42` | Ablation: model capacity |

## Method notes

- Split: 80/10/10 train/val/test, stratified by prompt x score, seed 42 (`results/splits.csv`).
- Training: AdamW, lr 3e-5, linear warm-up 10%, batch 8, 2 epochs, fp16 autocast (automatic fp32
  retry on divergence); checkpoint with the best validation QWK is kept.
- Fairness: signed error e = prediction - human score. We report the raw SES gap and the gap
  conditional on the human score (and on log essay length), estimated by OLS with score fixed
  effects, with 1,000-sample bootstrap 95% CIs. Negative = disadvantaged students under-scored.
