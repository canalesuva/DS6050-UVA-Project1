"""fairaes: socioeconomic fairness of automated essay scoring on PERSUADE 2.0.

Modules
    data       loading, de-duplication, splits, spelling normalization
    metrics    QWK, raw and score-conditional fairness gaps with bootstrap CIs
    baselines  handcrafted-feature and TF-IDF ridge regressors, TF-IDF SES probe
    neural     transformer regressor with optional adversarial debiasing / reweighting
    report     LaTeX tables and PDF figures for the paper
"""
