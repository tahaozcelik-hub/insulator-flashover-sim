"""Flashover-risk early warning from leakage-current monitoring time series.

Task: from the last W steps of measurements up to time t (default 24 hours),
predict
  y6  = 1 if the safety margin will drop below 1 within the next 6 hours
  y24 = 1 if the safety margin will drop below 1 within the next 24 hours
(multi-task, two outputs).

Inputs (measurable in the field): log I_pk, log I_rms, h3, h5, pulse rate,
temperature, relative humidity, rain, wind, hour of day (sin/cos)
+ static insulator / site information (design, voltage, class, ring, age,
creepage length, site type, altitude).
Hidden quantities such as ESDD, HC, and U50 are NOT used as inputs.

Models: threshold alarm (max I_pk over the last 24 hours), XGBoost (window
statistics), LSTM, 1D-CNN (dilated TCN), Transformer.
The split is episode-based (windows from the same episode cannot appear in
both training and test).

Usage:  python train_timeseries.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------- data
def load_data(path: Path):
    f = h5py.File(path, "r")
    meas = np.array(f["meas"]).transpose(2, 1, 0)      # [nEp, nT, 10]
    hidden = np.array(f["hidden"]).transpose(2, 1, 0)  # [nEp, nT, 10]
    dt_h = float(np.array(f["dt_h"]).ravel()[0])
    meta = pd.read_csv(path.with_name("timeseries_meta.csv"))
    return meas, hidden, meta, dt_h


def channels(meas):
    Ipk, Irms, h3, h5, pr, T, RH, rain, wind, hour = [meas[..., i] for i in range(10)]
    X = np.stack([np.log10(Ipk + 0.01), np.log10(Irms + 0.01), h3, h5, np.log1p(pr),
                  T / 20, RH / 100, np.log1p(rain), np.log1p(wind),
                  np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)], -1)
    return X.astype(np.float32)


CH_NAMES = ["logIpk", "logIrms", "h3", "h5", "pulse", "T", "RH", "rain", "wind", "sin_h", "cos_h"]


def static_features(meta: pd.DataFrame):
    S = pd.get_dummies(meta[["design", "site"]].astype(str), dtype=float)
    S["V154"] = (meta["V"] == 154).astype(float)
    S["V380"] = (meta["V"] == 380).astype(float)
    S["sps"] = meta["sps"].map({"a": 0, "b": 1, "c": 2, "d": 3, "e": 4}).astype(float) / 4
    S["ring"] = meta["ring"].astype(float)
    S["years"] = meta["years"] / 30
    S["logL"] = np.log10(meta["L_creep_cm"])
    S["F_per_m"] = meta["form_factor"] / (meta["L_creep_cm"] / 100) / 10
    S["Vs_per_creep"] = meta["V_service_kV"] / (meta["L_creep_cm"] / 100) / 50
    S["alt"] = meta["altitude"] / 2000
    return S.to_numpy(np.float32), list(S.columns)


def future_labels(margin, H):
    """y[e, t] = 1 if min(margin[e, t+1 : t+H]) < 1"""
    nEp, nT = margin.shape
    risk = (margin < 1).astype(np.int8)
    c = np.concatenate([np.zeros((nEp, 1), np.int32), np.cumsum(risk, 1)], 1)
    y = np.zeros((nEp, nT), np.int8)
    t = np.arange(nT - H)
    y[:, : nT - H] = (c[:, t + 1 + H] - c[:, t + 1]) > 0
    return y


# ----------------------------------------------------------------------------- models
class LSTMNet(nn.Module):
    def __init__(self, c_in, s_in, hid=128):
        super().__init__()
        self.rnn = nn.LSTM(c_in, hid, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Sequential(nn.Linear(hid + s_in, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 2))

    def forward(self, x, s):
        h, _ = self.rnn(x)
        return self.head(torch.cat([h[:, -1], s], 1))


class TCNNet(nn.Module):
    def __init__(self, c_in, s_in, ch=96, levels=5):
        super().__init__()
        layers, c = [], c_in
        for i in range(levels):
            d = 2 ** i
            layers += [nn.Conv1d(c, ch, 3, padding=d, dilation=d), nn.BatchNorm1d(ch), nn.SiLU()]
            c = ch
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Linear(2 * ch + s_in, 128), nn.SiLU(), nn.Dropout(0.1), nn.Linear(128, 2))

    def forward(self, x, s):
        z = self.conv(x.transpose(1, 2))
        return self.head(torch.cat([z[:, :, -1], z.mean(2), s], 1))


class TransNet(nn.Module):
    def __init__(self, c_in, s_in, W, d=64):
        super().__init__()
        self.inp = nn.Linear(c_in, d)
        self.pos = nn.Parameter(torch.zeros(1, W, d))
        enc = nn.TransformerEncoderLayer(d, 4, 128, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, 2)
        self.head = nn.Sequential(nn.Linear(d + s_in, 128), nn.SiLU(), nn.Linear(128, 2))

    def forward(self, x, s):
        z = self.enc(self.inp(x) + self.pos)
        return self.head(torch.cat([z[:, -1], s], 1))


# ----------------------------------------------------------------------------- helpers
class Windows:
    """Full series on the GPU; windows are gathered by index (memory friendly)."""

    def __init__(self, X, S, Y, W):
        self.X = torch.tensor(X, device=DEV)
        self.S = torch.tensor(S, device=DEV)
        self.Y = torch.tensor(Y, device=DEV, dtype=torch.float32)  # [nEp, nT, 2]
        self.ar = torch.arange(-W + 1, 1, device=DEV)

    def batch(self, ep, t):
        ep_t = torch.as_tensor(ep, device=DEV)
        tt = torch.as_tensor(t, device=DEV)
        x = self.X[ep_t[:, None], tt[:, None] + self.ar[None, :]]
        return x, self.S[ep_t], self.Y[ep_t, tt]


def index_pairs(eps, t0, t1, stride):
    t = np.arange(t0, t1, stride)
    return np.repeat(eps, len(t)), np.tile(t, len(eps))


def train_net(name, net, win, tr, va, epochs, pos_w, bs=1024, lr=1e-3, per_epoch=300_000, seed=0):
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_w, device=DEV))
    best, state = -1, None
    for ep in range(epochs):
        net.train()
        sel = rng.choice(len(tr[0]), min(per_epoch, len(tr[0])), replace=False)
        for i in range(0, len(sel), bs):
            j = sel[i:i + bs]
            x, s, y = win.batch(tr[0][j], tr[1][j])
            opt.zero_grad()
            loss = lossf(net(x, s), y)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sched.step()
        p, y = predict(net, win, va)
        ap = average_precision_score(y[:, 1], p[:, 1])
        print(f"  {name} epoch {ep + 1}/{epochs}  val PR-AUC(24h) {ap:.4f}")
        if ap > best:
            best, state = ap, {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(state)
    return net


@torch.no_grad()
def predict(net, win, pairs, bs=8192):
    net.eval()
    P, Y = [], []
    for i in range(0, len(pairs[0]), bs):
        x, s, y = win.batch(pairs[0][i:i + bs], pairs[1][i:i + bs])
        P.append(torch.sigmoid(net(x, s)).cpu().numpy())
        Y.append(y.cpu().numpy())
    return np.concatenate(P), np.concatenate(Y)


def window_stats(win, pairs, W, bs=20000):
    """Window statistics for XGBoost: last value, mean, max, std,
    mean of the last 6 hours, and slope (24 h)."""
    out = []
    w6 = max(1, W // 4)
    for i in range(0, len(pairs[0]), bs):
        x, s, _ = win.batch(pairs[0][i:i + bs], pairs[1][i:i + bs])
        last = x[:, -1]
        feats = [last, x.mean(1), x.amax(1), x.std(1), x[:, -w6:].mean(1), last - x[:, 0], s]
        out.append(torch.cat(feats, 1).cpu().numpy())
    return np.concatenate(out)


def metrics(name, y, p, thr):
    yhat = p >= thr
    return {"model": name, "ROC_AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
            "F1": f1_score(y, yhat), "precision": float(np.mean(y[yhat])) if yhat.any() else np.nan,
            "recall": float(np.mean(yhat[y == 1])), "threshold": float(thr)}


def best_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return th[np.argmax(f[:-1])]


def lead_times(margin, prob, ep_list, t_list, thr, dt_h, H):
    """For each risk event (safety margin crossing from above 1 to below 1), the
    time [hours] the alarm was continuously active before the event (at most H)."""
    alarm = {}
    for e, t, p in zip(ep_list, t_list, prob):
        alarm[(e, t)] = p >= thr
    leads = []
    for e in np.unique(ep_list):
        m = margin[e]
        onsets = np.where((m[1:] < 1) & (m[:-1] >= 1))[0] + 1
        ts = np.sort(np.array([t for (ee, t) in alarm if ee == e]))
        if len(ts) == 0:
            continue
        stride = ts[1] - ts[0] if len(ts) > 1 else 1
        for o in onsets:
            prev = ts[(ts < o) & (ts >= o - H)]
            if len(prev) == 0:
                continue
            k, lead = len(prev) - 1, 0.0
            while k >= 0 and alarm[(e, prev[k])]:
                lead = (o - prev[k]) * dt_h
                k -= 1
            leads.append(lead)
    return np.array(leads)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw" / "timeseries.mat"))
    ap.add_argument("--window_h", type=float, default=24)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    out = ROOT / "results" / "ml_timeseries"
    out.mkdir(parents=True, exist_ok=True)

    meas, hidden, meta, dt_h = load_data(Path(args.data))
    nEp, nT, _ = meas.shape
    W = int(round(args.window_h / dt_h))
    H6, H24 = int(round(6 / dt_h)), int(round(24 / dt_h))
    margin = hidden[..., 7]
    Y = np.stack([future_labels(margin, H6), future_labels(margin, H24)], -1)
    X = channels(meas)
    S, s_names = static_features(meta)

    # episode-based split (stratified by whether the episode has risk)
    rng = np.random.default_rng(args.seed)
    has = (margin < 1).any(1)
    tr_e, va_e, te_e = [], [], []
    for grp in [np.where(has)[0], np.where(~has)[0]]:
        g = rng.permutation(grp)
        n1, n2 = int(0.7 * len(g)), int(0.85 * len(g))
        tr_e += list(g[:n1]); va_e += list(g[n1:n2]); te_e += list(g[n2:])
    tr_e, va_e, te_e = map(np.array, (tr_e, va_e, te_e))
    # normalization (training episodes)
    mu = X[tr_e].reshape(-1, X.shape[-1]).mean(0); sd = X[tr_e].reshape(-1, X.shape[-1]).std(0) + 1e-6
    X = (X - mu) / sd

    t0, t1 = W - 1, nT - H24
    tr = index_pairs(tr_e, t0, t1, 1)
    va = index_pairs(va_e, t0, t1, 3)
    te = index_pairs(te_e, t0, t1, 3)
    win = Windows(X, S, Y, W)
    ytr = Y[tr[0], tr[1]]
    pos_w = [(1 - ytr[:, k].mean()) / max(ytr[:, k].mean(), 1e-4) for k in range(2)]
    print(f"Episodes: {nEp} (train {len(tr_e)}, val {len(va_e)}, test {len(te_e)}) | window {W} steps "
          f"| positive rate 6h {ytr[:,0].mean():.3f}, 24h {ytr[:,1].mean():.3f} | device {DEV}")

    rows, probs = [], {}
    yv, yt = Y[va[0], va[1]], Y[te[0], te[1]]

    # 1) threshold alarm: max log I_pk over the last 24 hours
    def ipk_max(pairs):
        r = []
        for i in range(0, len(pairs[0]), 50000):
            x, _, _ = win.batch(pairs[0][i:i + 50000], pairs[1][i:i + 50000])
            r.append(x[:, :, 0].amax(1).cpu().numpy())
        return np.concatenate(r)
    sv, st = ipk_max(va), ipk_max(te)
    for k, h in enumerate(["6h", "24h"]):
        thr = best_threshold(yv[:, k], sv)
        rows.append({**metrics("Threshold (max I_pk)", yt[:, k], st, thr), "horizon": h})
    probs["Threshold (max I_pk)"] = st

    # 2) XGBoost (window statistics)
    t_x = time.time()
    trs = (tr[0][::3], tr[1][::3])
    Ftr, Fva, Fte = window_stats(win, trs, W), window_stats(win, va, W), window_stats(win, te, W)
    ytrs = Y[trs[0], trs[1]]
    pxg = np.zeros((len(te[0]), 2)); pxv = np.zeros((len(va[0]), 2))
    for k in range(2):
        m = xgb.XGBClassifier(n_estimators=1500, learning_rate=0.05, max_depth=8, subsample=0.8,
                              colsample_bytree=0.8, device=DEV, tree_method="hist",
                              scale_pos_weight=pos_w[k], early_stopping_rounds=100, eval_metric="aucpr")
        m.fit(Ftr, ytrs[:, k], eval_set=[(Fva, yv[:, k])], verbose=False)
        pxv[:, k] = m.predict_proba(Fva)[:, 1]; pxg[:, k] = m.predict_proba(Fte)[:, 1]
    for k, h in enumerate(["6h", "24h"]):
        rows.append({**metrics("XGBoost (window stats)", yt[:, k], pxg[:, k], best_threshold(yv[:, k], pxv[:, k])),
                     "horizon": h, "time_s": round(time.time() - t_x)})
    probs["XGBoost (window stats)"] = pxg[:, 1]

    # 3-5) deep models
    C, Sd = X.shape[-1], S.shape[1]
    nets = {"LSTM": lambda: LSTMNet(C, Sd), "1D-CNN (TCN)": lambda: TCNNet(C, Sd),
            "Transformer": lambda: TransNet(C, Sd, W)}
    for name, mk in nets.items():
        t_n = time.time()
        net = train_net(name, mk().to(DEV), win, tr, va, args.epochs, pos_w, seed=args.seed)
        pv, _ = predict(net, win, va)
        pt, _ = predict(net, win, te)
        for k, h in enumerate(["6h", "24h"]):
            rows.append({**metrics(name, yt[:, k], pt[:, k], best_threshold(yv[:, k], pv[:, k])),
                         "horizon": h, "time_s": round(time.time() - t_n)})
        probs[name] = pt[:, 1]
        torch.save(net.state_dict(), out / f"{name.split()[0]}.pt")

    res = pd.DataFrame(rows)
    res.to_csv(out / "metrics.csv", index=False)
    print("\nTEST\n", res.round(4).to_string(index=False))

    # alarm lead time (24h horizon, best model by PR-AUC)
    best = res[(res.horizon == "24h")].sort_values("PR_AUC").iloc[-1]
    lt = lead_times(margin, probs[best.model], te[0], te[1], best.threshold, dt_h, H24)
    days_te = len(te_e) * (t1 - t0) * dt_h / 24
    fa = np.sum((probs[best.model] >= best.threshold) & (yt[:, 1] == 0)) * 3 * dt_h / 24 / days_te
    summary = {"best_model_24h": best.model, "n_onsets": int(len(lt)),
               "lead_time_median_h": float(np.median(lt)) if len(lt) else None,
               "lead_time_p25_h": float(np.percentile(lt, 25)) if len(lt) else None,
               "warned_ge_1h_frac": float(np.mean(lt >= 1)) if len(lt) else None,
               "false_alarm_days_per_day": float(fa)}
    json.dump(summary, open(out / "summary.json", "w"), indent=2)
    print("\nEarly warning:", summary)

    # plots: PR curves + example episode
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, p in probs.items():
        pr, rc, _ = precision_recall_curve(yt[:, 1], p)
        axs[0].plot(rc, pr, label=f"{name} (AP={average_precision_score(yt[:, 1], p):.3f})")
    axs[0].set_xlabel("Recall"); axs[0].set_ylabel("Precision")
    axs[0].set_title("Risk within 24 hours: PR curve (test)"); axs[0].legend(fontsize=8); axs[0].grid(alpha=0.3)
    e_ex = te_e[np.argmax(meta.loc[te_e, "frac_risk"].to_numpy())]
    sel = te[0] == e_ex
    tt = te[1][sel] * dt_h / 24
    axs[1].plot(np.arange(nT) * dt_h / 24, margin[e_ex], "k", lw=1, label="Safety margin (hidden)")
    axs[1].axhline(1, color="r", ls="--", lw=1)
    ax2 = axs[1].twinx()
    ax2.plot(tt, probs[best.model][sel], "b", lw=1, label=f"{best.model} P(24h)")
    ax2.axhline(best.threshold, color="b", ls=":", lw=1); ax2.set_ylim(0, 1)
    axs[1].set_ylim(0, 4); axs[1].set_xlabel("day"); axs[1].set_ylabel("U50 / U_isletme")
    ax2.set_ylabel("alarm probability")
    m0 = meta.loc[e_ex]
    axs[1].set_title(f"Test episode: {m0.design} {m0.V} kV, {m0.site}")
    fig.tight_layout(); fig.savefig(out / "summary.png", dpi=150)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
