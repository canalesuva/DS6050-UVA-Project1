"""Transformer essay-score regressor with optional SES mitigation.

Model: pretrained encoder (DeBERTa-v3 by default) -> masked mean pooling -> linear head,
trained with MSE on the 1-6 holistic score; the checkpoint with the best validation QWK is kept.

Mitigation options (RQ3):
    adv_lambda > 0   M1 adversarial debiasing: an MLP adversary predicts the SES flag from the
                     pooled representation through a gradient-reversal layer (Ganin et al., 2016),
                     with the usual 2/(1+exp(-10p))-1 warm-up of the reversal strength.
    reweight         M2 reweighing (Kamiran & Calders, 2012): inverse-frequency weights over
                     (SES x score) cells, w = P(D)P(y)/P(D,y), on flagged training essays; unflagged
                     essays keep weight 1. SES status becomes independent of the score in the
                     weighted training set.

After training, an SES linear probe (logistic regression on frozen pooled embeddings, AUC on the
test split) measures how much SES information the representation still encodes. epochs=0 runs
only the probe on the pretrained encoder.
"""
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .metrics import fairness_report, qwk, to_int


@dataclass
class RunConfig:
    tag: str
    model: str = "microsoft/deberta-v3-small"
    max_len: int = 512
    trunc: str = "head"      # 'head' = first max_len tokens; 'headtail' = first and last (max_len-2)/2
    epochs: int = 2
    bs: int = 8
    lr: float = 3e-5
    seed: int = 42
    adv_lambda: float = 0.0
    reweight: bool = False
    spellfix: bool = False
    amp: bool = True          # fp16 autocast on CUDA; falls back to fp32 if training diverges
    probe: bool = False       # SES linear probe on pooled embeddings (adds a pass over the train set)
    evals_per_epoch: int = 4


class Diverged(RuntimeError):
    pass


def _seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_model(name, adversary):
    import torch
    from torch import nn
    from transformers import AutoModel

    class GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, lam):
            ctx.lam = lam
            return x.view_as(x)

        @staticmethod
        def backward(ctx, g):
            return -ctx.lam * g, None

    class Regressor(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(name)
            h = self.enc.config.hidden_size
            self.head = nn.Linear(h, 1)
            self.adv = nn.Sequential(nn.Linear(h, h // 2), nn.ReLU(), nn.Linear(h // 2, 1)) if adversary else None

        def embed(self, input_ids, attention_mask):
            hs = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(hs.dtype)
            return (hs * m).sum(1) / m.sum(1).clamp(min=1.0)

        def forward(self, input_ids, attention_mask, lam=0.0):
            z = self.embed(input_ids, attention_mask)
            y = self.head(z).squeeze(-1)
            a = self.adv(GradReverse.apply(z, lam)).squeeze(-1) if self.adv is not None else None
            return y, a

    return Regressor()


def reweigh(frame):
    """Kamiran-Calders weights over (SES status, score); essays without an SES flag get weight 1."""
    w = np.ones(len(frame))
    f = frame.ses_dis.notna().values
    g = frame[f]
    p_s = g.ses_dis.value_counts(normalize=True)
    p_y = g.score.value_counts(normalize=True)
    p_sy = g.groupby(["ses_dis", "score"]).size() / len(g)
    w[f] = [p_s[s] * p_y[y] / p_sy[(s, y)] for s, y in zip(g.ses_dis, g.score)]
    return w / w.mean()


def train_and_eval(df, cfg: RunConfig, run_dir):
    """Train (unless epochs == 0), evaluate, probe, and write everything to run_dir."""
    try:
        return _train_and_eval(df, cfg, run_dir)
    except Diverged as e:
        if not cfg.amp:
            raise
        print(f"[{cfg.tag}] {e} -- retrying in full fp32 precision")
        cfg.amp = False
        return _train_and_eval(df, cfg, run_dir)


def _train_and_eval(df, cfg, run_dir):
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    os.makedirs(run_dir, exist_ok=True)
    _seed_all(cfg.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = cfg.amp and dev == "cuda"
    print(f"[{cfg.tag}] device={dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else "")
          + f" amp={amp} model={cfg.model} max_len={cfg.max_len} trunc={cfg.trunc} epochs={cfg.epochs}")

    try:
        tok = AutoTokenizer.from_pretrained(cfg.model)
    except Exception as e:  # usually a protobuf / sentencepiece version mismatch
        raise SystemExit(f"Could not load the tokenizer for {cfg.model}: {e}\n"
                         "Fix: pip install -U protobuf sentencepiece   (then re-run)")
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
    model = _build_model(cfg.model, cfg.adv_lambda > 0).float().to(dev)
    with torch.no_grad():
        model.head.bias.fill_(float(tr.score.mean()))

    def encode(texts):
        if cfg.trunc == "head":
            return tok(list(texts), truncation=True, max_length=cfg.max_len, padding=True, return_tensors="pt")
        # head+tail: keep the opening and the conclusion of long essays (Sun et al., 2019)
        half = (cfg.max_len - 2) // 2
        seqs = []
        for ids in tok(list(texts), add_special_tokens=False, truncation=False)["input_ids"]:
            if len(ids) > 2 * half:
                ids = ids[:half] + ids[-half:]
            seqs.append([tok.cls_token_id] + ids + [tok.sep_token_id])
        L = max(len(x) for x in seqs)
        input_ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, x in enumerate(seqs):
            input_ids[i, :len(x)] = torch.tensor(x)
            mask[i, :len(x)] = 1
        return {"input_ids": input_ids, "attention_mask": mask}

    @torch.no_grad()
    def forward_all(texts, want_emb=False):
        """Predictions (and pooled embeddings) for texts, batched in length order for speed."""
        model.eval()
        texts = list(texts)
        order = np.argsort([len(t) for t in texts])
        preds, embs = np.zeros(len(texts)), [None] * len(texts)
        for i in range(0, len(order), cfg.bs * 4):
            idx = order[i:i + cfg.bs * 4]
            enc = {k: v.to(dev) for k, v in encode([texts[j] for j in idx]).items()}
            with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                z = model.embed(enc["input_ids"], enc["attention_mask"])
                y = model.head(z).squeeze(-1)
            preds[idx] = y.float().cpu().numpy()
            if want_emb:
                for j, e in zip(idx, z.float().cpu().numpy()):
                    embs[j] = e
        model.train()
        return (preds, np.stack(embs)) if want_emb else preds

    t0, log = time.time(), []
    if cfg.epochs > 0:
        w = reweigh(tr) if cfg.reweight else np.ones(len(tr))
        ses = tr.ses_dis.fillna(-1).values
        y_all = tr.score.values.astype(np.float32)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.01)
        n_batches = math.ceil(len(tr) / cfg.bs)
        steps = cfg.epochs * n_batches
        sch = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        eval_every = max(n_batches // cfg.evals_per_epoch, 1)
        rng = np.random.default_rng(cfg.seed)
        best, best_state, step, run = -1.0, None, 0, []
        for _ in range(cfg.epochs):
            for b in np.array_split(rng.permutation(len(tr)), n_batches):
                enc = {k: v.to(dev) for k, v in encode(tr.text.values[b]).items()}
                y = torch.tensor(y_all[b], device=dev)
                wt = torch.tensor(w[b], dtype=torch.float32, device=dev)
                s = torch.tensor(ses[b], dtype=torch.float32, device=dev)
                p = step / steps
                lam = cfg.adv_lambda * (2.0 / (1.0 + math.exp(-10 * p)) - 1.0)
                with torch.autocast(dev, dtype=torch.float16, enabled=amp):
                    yhat, a = model(enc["input_ids"], enc["attention_mask"], lam)
                loss = (wt * (yhat.float() - y) ** 2).mean()
                adv_loss = torch.zeros((), device=dev)
                if a is not None and (s >= 0).any():
                    k = s >= 0
                    adv_loss = torch.nn.functional.binary_cross_entropy_with_logits(a.float()[k], s[k])
                total = loss + adv_loss
                if not torch.isfinite(total):
                    raise Diverged(f"non-finite loss at step {step}")
                opt.zero_grad(set_to_none=True)
                scaler.scale(total).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt); scaler.update(); sch.step()
                run.append((loss.item(), adv_loss.item())); step += 1
                if step % eval_every == 0 or step == steps:
                    pv = forward_all(va.text)
                    if not np.isfinite(pv).all():
                        raise Diverged(f"non-finite validation predictions at step {step}")
                    vq = qwk(va.score, to_int(pv))
                    r = np.array(run)
                    log.append(dict(step=step, epoch=step / n_batches, train_mse=float(r[:, 0].mean()),
                                    adv_bce=float(r[:, 1].mean()), lam=lam,
                                    val_mse=float(np.mean((np.clip(pv, 1, 6) - va.score.values) ** 2)),
                                    val_qwk=vq, minutes=(time.time() - t0) / 60))
                    run = []
                    print(f"[{cfg.tag}] " + ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                                                     for k, v in log[-1].items()), flush=True)
                    if vq > best:
                        best = vq
                        best_state = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        pd.DataFrame(log).to_csv(os.path.join(run_dir, "train_log.csv"), index=False)

    metrics = {"train_minutes": (time.time() - t0) / 60, "amp": amp}
    if cfg.epochs > 0:
        pv = forward_all(va.text)
        if cfg.probe:
            pt, et = forward_all(te.text, want_emb=True)
        else:
            pt = forward_all(te.text)
        metrics.update(fairness_report(te, pt))
        n_tok = [len(x) for x in tok(list(te.text), truncation=False)["input_ids"]]
        va[["id"]].assign(pred=pv).to_csv(os.path.join(run_dir, "val_pred.csv"), index=False)
        te[["id"]].assign(pred=pt, n_tok=n_tok).to_csv(os.path.join(run_dir, "test_pred.csv"), index=False)
    elif cfg.probe:
        _, et = forward_all(te.text, want_emb=True)

    if cfg.probe:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import roc_auc_score
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        ftr = tr.ses_dis.notna().values
        _, etr = forward_all(tr.text[ftr], want_emb=True)
        fte = te.ses_dis.notna().values
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        clf.fit(etr, tr.ses_dis[ftr])
        metrics["probe_auc"] = float(roc_auc_score(te.ses_dis[fte], clf.predict_proba(et[fte])[:, 1]))
        print(f"[{cfg.tag}] SES probe AUC = {metrics['probe_auc']:.3f}")

    json.dump(asdict(cfg), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    json.dump(metrics, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)
    open(os.path.join(run_dir, "done"), "w").close()
    if "qwk" in metrics:
        print(f"[{cfg.tag}] test QWK={metrics['qwk']:.3f} MAE={metrics['mae']:.3f} "
              f"gap|score={metrics['gap_score']:+.3f} [{metrics['gap_score_lo']:+.3f}, {metrics['gap_score_hi']:+.3f}]")
    return metrics
