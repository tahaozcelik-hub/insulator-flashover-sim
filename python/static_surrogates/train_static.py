"""Machine learning / deep learning comparison on the static dataset.

Tasks
  * Regression     : log10(U50) -> U50 [kV]  (R2, RMSE, MAPE)
  * Classification : risk class (high / medium / low / safe)  (Acc, macro F1)
                     both a direct classifier and a class derived from the regression

Splits
  * random : 70% train / 15% validation / 15% test (stratified by design)
  * holdout_<V>: that voltage level is held out entirely as the test set
                 (generalization), e.g. holdout_154

Usage:
  python train_static.py --scenario design --split random
  python train_static.py --scenario monitoring --split holdout_154 --noise 0.05
"""
from __future__ import annotations

import argparse
import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import json
import time

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_percentage_error, mean_squared_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import data_utils as du

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, width: int = 256, depth: int = 4, p: float = 0.1):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.BatchNorm1d(width), nn.SiLU(), nn.Dropout(p)]
            d = width
        layers.append(nn.Linear(d, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def fit_mlp(Xtr, ytr, Xva, yva, task: str, n_cls: int = 4, epochs: int = 300,
            bs: int = 1024, lr: float = 2e-3, patience: int = 30, seed: int = 0):
    torch.manual_seed(seed)
    d_out = 1 if task == "reg" else n_cls
    model = MLP(Xtr.shape[1], d_out).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    lossf = nn.MSELoss() if task == "reg" else nn.CrossEntropyLoss()
    tX = torch.tensor(Xtr, dtype=torch.float32, device=DEV)
    vX = torch.tensor(Xva, dtype=torch.float32, device=DEV)
    if task == "reg":
        ty = torch.tensor(ytr, dtype=torch.float32, device=DEV).unsqueeze(1)
        vy = torch.tensor(yva, dtype=torch.float32, device=DEV).unsqueeze(1)
    else:
        ty = torch.tensor(ytr, dtype=torch.long, device=DEV)
        vy = torch.tensor(yva, dtype=torch.long, device=DEV)
    best, best_state, wait = np.inf, None, 0
    n = len(tX)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=DEV)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = lossf(model(tX[idx]), ty[idx])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(vX), vy).item()
        sched.step(vl)
        if vl < best - 1e-6:
            best, wait = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


def mlp_predict(model, X, task):
    with torch.no_grad():
        out = model(torch.tensor(X, dtype=torch.float32, device=DEV))
    out = out.cpu().numpy()
    return out[:, 0] if task == "reg" else out.argmax(1)


# ----------------------------------------------------------------------------
def risk_from_margin(m):
    return np.digitize(m, [1.0, 1.2, 1.5])          # 0 high ... 3 safe


def split(df, how: str, seed: int):
    idx = np.arange(len(df))
    if how == "random":
        tr, te = train_test_split(idx, test_size=0.15, random_state=seed, stratify=df["design"])
        tr, va = train_test_split(tr, test_size=0.15 / 0.85, random_state=seed,
                                  stratify=df["design"].iloc[tr])
    elif how.startswith("holdout_"):
        v = float(how.split("_")[1])
        te = idx[np.isclose(df["Vsys_kV"], v)]
        rest = idx[~np.isclose(df["Vsys_kV"], v)]
        tr, va = train_test_split(rest, test_size=0.15, random_state=seed)
    else:
        raise ValueError(how)
    return tr, va, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--scenario", default="design", choices=["design", "monitoring"])
    ap.add_argument("--split", default="random")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_rows", type=int, default=0)
    ap.add_argument("--target", default="ecreep", choices=["u50", "ecreep"],
                    help="u50: log10(U50); ecreep: log10(U50/L_creep) - physics-informed normalization")
    args = ap.parse_args()

    out = du.RESULTS / "ml" / (f"{args.scenario}_{args.split}_n{int(round(args.noise*100))}_{args.target}"
                               + (f"_s{args.seed}" if args.seed else ""))
    out.mkdir(parents=True, exist_ok=True)

    df = du.load(args.data)
    if args.max_rows:
        df = df.sample(args.max_rows, random_state=args.seed).reset_index(drop=True)
    X = du.feature_matrix(df, args.scenario, noise=args.noise,
                          rng=np.random.default_rng(args.seed)).to_numpy(float)
    y_u50, y_margin, y_cls = du.targets(df)
    # target: log10(U50) or log10(U50 / L_creep[m]); predictions are converted back to U50
    off = np.log10(df["L_creep_cm"].to_numpy(float) / 100) if args.target == "ecreep" else np.zeros(len(df))
    y_u50_log = np.log10(y_u50)
    y_reg = y_u50_log - off
    vs = df["V_service_kV"].to_numpy(float)

    tr, va, te = split(df, args.split, args.seed)
    sc = StandardScaler().fit(X[tr])
    Xs = sc.transform(X)
    print(f"Data: {len(df)} rows, {X.shape[1]} features | train {len(tr)} val {len(va)} test {len(te)} | device {DEV}")

    reg_models = {
        "Ridge": lambda: Ridge(alpha=1.0),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1, random_state=args.seed),
        "XGBoost": lambda: xgb.XGBRegressor(n_estimators=2000, learning_rate=0.03, max_depth=8, subsample=0.8,
                                            colsample_bytree=0.8, device=DEV, tree_method="hist",
                                            early_stopping_rounds=100, random_state=args.seed),
        "LightGBM": lambda: lgb.LGBMRegressor(n_estimators=3000, learning_rate=0.03, num_leaves=127,
                                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                              random_state=args.seed, verbose=-1),
    }
    cls_models = {
        "Logistic": lambda: LogisticRegression(max_iter=3000, C=1.0),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                                       class_weight="balanced", random_state=args.seed),
        "XGBoost": lambda: xgb.XGBClassifier(n_estimators=2000, learning_rate=0.03, max_depth=8, subsample=0.8,
                                             colsample_bytree=0.8, device=DEV, tree_method="hist",
                                             early_stopping_rounds=100, random_state=args.seed),
        "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.03, num_leaves=127,
                                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                               class_weight="balanced", random_state=args.seed, verbose=-1),
    }

    rows, preds = [], {}
    # ---------------- regression ----------------
    for name, mk in reg_models.items():
        t0 = time.time()
        m = mk()
        if name == "XGBoost":
            m.fit(Xs[tr], y_reg[tr], eval_set=[(Xs[va], y_reg[va])], verbose=False)
        elif name == "LightGBM":
            m.fit(Xs[tr], y_reg[tr], eval_set=[(Xs[va], y_reg[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        else:
            m.fit(Xs[tr], y_reg[tr])
        p = m.predict(Xs[te]) + off[te]
        preds[name] = p
        if name == "XGBoost":
            imp = pd.Series(m.feature_importances_, index=du.feature_matrix(df.iloc[:5], args.scenario).columns)
            imp.sort_values(ascending=False).to_csv(out / "xgb_feature_importance.csv")
        rows.append(reg_metrics(name, y_u50_log[te], p, vs[te], time.time() - t0))
    t0 = time.time()
    ysc = StandardScaler().fit(y_reg[tr, None])
    mlp = fit_mlp(Xs[tr], ysc.transform(y_reg[tr, None])[:, 0], Xs[va], ysc.transform(y_reg[va, None])[:, 0], "reg",
                  seed=args.seed)
    p = ysc.inverse_transform(mlp_predict(mlp, Xs[te], "reg")[:, None])[:, 0] + off[te]
    preds["MLP (PyTorch)"] = p
    rows.append(reg_metrics("MLP (PyTorch)", y_u50_log[te], p, vs[te], time.time() - t0))
    reg_df = pd.DataFrame(rows)
    reg_df.to_csv(out / "metrics_regression.csv", index=False)
    print("\nREGRESSION (test)\n", reg_df.to_string(index=False))

    # ---------------- classification ----------------
    rows = []
    for name, mk in cls_models.items():
        t0 = time.time()
        m = mk()
        if name == "XGBoost":
            m.fit(Xs[tr], y_cls[tr], eval_set=[(Xs[va], y_cls[va])], verbose=False)
        elif name == "LightGBM":
            m.fit(Xs[tr], y_cls[tr], eval_set=[(Xs[va], y_cls[va])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
        else:
            m.fit(Xs[tr], y_cls[tr])
        rows.append(cls_metrics(name, y_cls[te], m.predict(Xs[te]), time.time() - t0))
    t0 = time.time()
    mlpc = fit_mlp(Xs[tr], y_cls[tr], Xs[va], y_cls[va], "cls", seed=args.seed)
    pc = mlp_predict(mlpc, Xs[te], "cls")
    rows.append(cls_metrics("MLP (PyTorch)", y_cls[te], pc, time.time() - t0))
    # risk class derived from regression (best regressor)
    best = reg_df.sort_values("RMSE_kV").iloc[0]["model"]
    pr = risk_from_margin(10 ** preds[best] / vs[te])
    rows.append(cls_metrics(f"{best} regression -> class", y_cls[te], pr, 0.0))
    cls_df = pd.DataFrame(rows)
    cls_df.to_csv(out / "metrics_classification.csv", index=False)
    print("\nCLASSIFICATION (test)\n", cls_df.to_string(index=False))

    # ---------------- plots ----------------
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
    yt = 10 ** y_u50_log[te]
    for name in ["Ridge", best]:
        axs[0].scatter(yt, 10 ** preds[name], s=3, alpha=0.35, label=name)
    lim = [yt.min(), yt.max()]
    axs[0].plot(lim, lim, "k--", lw=1)
    axs[0].set_xscale("log"); axs[0].set_yscale("log")
    axs[0].set_xlabel("Physical model U50 [kV]"); axs[0].set_ylabel("Predicted U50 [kV]")
    axs[0].legend(); axs[0].set_title("Regression (test)")
    cm = confusion_matrix(y_cls[te], pr, labels=range(4), normalize="true")
    im = axs[1].imshow(cm, cmap="Blues", vmin=0, vmax=1)
    axs[1].set_xticks(range(4), du.RISK_ORDER); axs[1].set_yticks(range(4), du.RISK_ORDER)
    for i in range(4):
        for j in range(4):
            axs[1].text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=9)
    axs[1].set_xlabel("Predicted"); axs[1].set_ylabel("Actual"); axs[1].set_title(f"Risk class ({best})")
    fig.colorbar(im, ax=axs[1], fraction=0.046)
    fig.tight_layout()
    fig.savefig(out / "summary.png", dpi=150)
    json.dump(vars(args), open(out / "args.json", "w"), indent=2)
    print(f"\nResults: {out}")


def reg_metrics(name, y_log, p_log, vs, sec):
    yt, yp = 10 ** y_log, 10 ** p_log
    return {"model": name, "R2_log": r2_score(y_log, p_log), "R2": r2_score(yt, yp),
            "RMSE_kV": float(np.sqrt(mean_squared_error(yt, yp))),
            "MAPE_%": 100 * mean_absolute_percentage_error(yt, yp),
            "margin_MAE": float(np.mean(np.abs(yp / vs - yt / vs))), "time_s": round(sec, 1)}


def cls_metrics(name, y, p, sec):
    return {"model": name, "Acc": accuracy_score(y, p), "F1_macro": f1_score(y, p, average="macro"),
            "Recall_high": float(np.mean(p[y == 0] == 0)) if np.any(y == 0) else np.nan,
            "time_s": round(sec, 1)}


if __name__ == "__main__":
    main()
