"""Consistent matrix of static ML experiments (single command, resumes where it left off).

Matrix
  A) Main experiment : target ecreep, 5% noise; scenario design/monitoring x split
                       random, holdout_34.5, holdout_154, holdout_380
  B) Noise-free      : ecreep, noise 0; design/monitoring x random
  C) Target ablation : u50 target, 5% noise; design x random, holdout_154, holdout_380
  D) Seed repeats    : design random ecreep 5%, seeds 1 and 2

Summary: results/ml/static_suite_summary.csv, static_suite_*.png

Usage:
  python run_static_suite.py            # run missing runs + summarize
  python run_static_suite.py --summary  # summary only
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data_utils as du

SPLITS = ["random", "holdout_34.5", "holdout_154", "holdout_380"]
SPLIT_LABEL = {"random": "random", "holdout_34.5": "34.5 kV held out", "holdout_154": "154 kV held out",
               "holdout_380": "380 kV held out"}


def configs():
    C = []
    for sc in ["design", "monitoring"]:
        for sp in SPLITS:
            C.append(dict(group="A", scenario=sc, split=sp, noise=0.05, target="ecreep", seed=0))
    for sc in ["design", "monitoring"]:
        C.append(dict(group="B", scenario=sc, split="random", noise=0.0, target="ecreep", seed=0))
    for sp in ["random", "holdout_154", "holdout_380"]:
        C.append(dict(group="C", scenario="design", split=sp, noise=0.05, target="u50", seed=0))
    for s in [1, 2]:
        C.append(dict(group="D", scenario="design", split="random", noise=0.05, target="ecreep", seed=s))
    return C


def outdir(c):
    name = f"{c['scenario']}_{c['split']}_n{int(round(c['noise'] * 100))}_{c['target']}"
    if c["seed"]:
        name += f"_s{c['seed']}"
    return du.RESULTS / "ml" / name


def run_all(C):
    env = dict(os.environ, LOKY_MAX_CPU_COUNT="24", PYTHONWARNINGS="ignore")
    for i, c in enumerate(C, 1):
        od = outdir(c)
        if (od / "metrics_classification.csv").exists():
            print(f"[{i}/{len(C)}] exists, skipped: {od.name}", flush=True)
            continue
        t0 = time.time()
        cmd = [sys.executable, str(Path(__file__).with_name("train_static.py")), "--scenario", c["scenario"], "--split", c["split"],
               "--noise", str(c["noise"]), "--target", c["target"], "--seed", str(c["seed"])]
        r = subprocess.run(cmd, cwd=str(Path(__file__).resolve().parent), env=env,
                           capture_output=True, text=True)
        ok = r.returncode == 0
        print(f"[{i}/{len(C)}] {od.name}: {'done' if ok else 'ERROR'} ({time.time() - t0:.0f} s)", flush=True)
        if not ok:
            print(r.stderr[-3000:], flush=True)


def summarize(C):
    rows = []
    for c in C:
        od = outdir(c)
        if not (od / "metrics_classification.csv").exists():
            continue
        R = pd.read_csv(od / "metrics_regression.csv")
        K = pd.read_csv(od / "metrics_classification.csv")
        for _, r in R.iterrows():
            rows.append(dict(**c, kind="reg", model=r.model, R2_log=r.R2_log, MAPE=r["MAPE_%"],
                             RMSE_kV=r.RMSE_kV, margin_MAE=r.margin_MAE))
        for _, k in K.iterrows():
            kind = "reg2cls" if "regression" in k.model else "cls"
            rows.append(dict(**c, kind=kind, model=k.model.replace(" regression -> class", ""),
                             Acc=k.Acc, F1=k.F1_macro, Recall_high=k.Recall_high))
    S = pd.DataFrame(rows)
    S.to_csv(du.RESULTS / "ml" / "static_suite_summary.csv", index=False)

    # --- main table: group A, best regressor and classifier for each condition ---
    A = S[S.group == "A"]
    tab = []
    for (sc, sp), g in A.groupby(["scenario", "split"], sort=False):
        reg = g[g.kind == "reg"].sort_values("MAPE")
        best = reg.iloc[0]
        r2c = g[g.kind == "reg2cls"].iloc[0]
        cls = g[g.kind == "cls"].sort_values("F1", ascending=False).iloc[0]
        tab.append(dict(scenario=sc, split=sp, best_regressor=best.model, MAPE=best.MAPE, R2_log=best.R2_log,
                        margin_MAE=best.margin_MAE,
                        MAPE_LightGBM=reg[reg.model == "LightGBM"].MAPE.iloc[0],
                        MAPE_Ridge=reg[reg.model == "Ridge"].MAPE.iloc[0],
                        reg2cls_Acc=r2c.Acc, reg2cls_F1=r2c.F1, reg2cls_Recall_high=r2c.Recall_high,
                        best_classifier=cls.model, cls_F1=cls.F1))
    T = pd.DataFrame(tab)
    T.to_csv(du.RESULTS / "ml" / "static_suite_main.csv", index=False)
    pd.set_option("display.width", 250)
    print("\nMAIN EXPERIMENT (ecreep, 5% noise)\n", T.round(4).to_string(index=False))

    # --- ablation and noise ---
    def best_reg(q):
        g = S[(S.kind == "reg")].query(q)
        return g.sort_values("MAPE").iloc[0] if len(g) else None
    ab = []
    for sp in ["random", "holdout_154", "holdout_380"]:
        for tg in ["u50", "ecreep"]:
            b = best_reg(f"scenario=='design' and split=='{sp}' and noise==0.05 and target=='{tg}' and seed==0")
            if b is not None:
                ab.append(dict(split=sp, target=tg, model=b.model, MAPE=b.MAPE, R2_log=b.R2_log))
    for sc in ["design", "monitoring"]:
        for nz in [0.0, 0.05]:
            b = best_reg(f"scenario=='{sc}' and split=='random' and noise=={nz} and target=='ecreep' and seed==0")
            if b is not None:
                ab.append(dict(split=f"random/{sc}", target=f"noise {nz}", model=b.model, MAPE=b.MAPE,
                               R2_log=b.R2_log))
    AB = pd.DataFrame(ab)
    AB.to_csv(du.RESULTS / "ml" / "static_suite_ablation.csv", index=False)
    print("\nABLATION\n", AB.round(4).to_string(index=False))
    D = S[(S.scenario == "design") & (S.split == "random") & (S.noise == 0.05) & (S.target == "ecreep")]
    if D.seed.nunique() > 1:
        sd = D[D.kind == "reg"].groupby("model").MAPE.agg(["mean", "std"])
        sd2 = D[D.kind == "reg2cls"].groupby("model").F1.agg(["mean", "std"])
        sd.to_csv(du.RESULTS / "ml" / "static_suite_seeds.csv")
        print("\nSEED VARIABILITY (MAPE %)\n", sd.round(3).to_string(), "\nreg->class F1\n", sd2.round(4).to_string())

    plot(S)


def plot(S):
    A = S[(S.group == "A") & (S.kind == "reg")]
    models = ["Ridge", "RandomForest", "XGBoost", "LightGBM", "MLP (PyTorch)"]
    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, sc in zip(axs[:2], ["design", "monitoring"]):
        g = A[A.scenario == sc]
        if g.empty:
            ax.axis("off")
            continue
        w = 0.16
        for j, m in enumerate(models):
            v = [g[(g.split == sp) & (g.model == m)].MAPE.mean() for sp in SPLITS]
            ax.bar(np.arange(4) + (j - 2) * w, v, w, label=m)
        ax.set_xticks(range(4), [SPLIT_LABEL[s] for s in SPLITS], fontsize=8)
        ax.set_yscale("log")
        ax.set_ylabel("U50 MAPE [%] (log)")
        ax.set_title(f"Regression - {'design' if sc == 'design' else 'monitoring'} scenario (5% noise)")
        ax.grid(alpha=0.3, which="both", axis="y")
        ax.legend(fontsize=7)
    R2C = S[(S.group == "A") & (S.kind == "reg2cls")]
    ax = axs[2]
    for k, sc in enumerate(["design", "monitoring"]):
        v = [R2C[(R2C.scenario == sc) & (R2C.split == sp)].F1.mean() for sp in SPLITS]
        ax.bar(np.arange(4) + (k - 0.5) * 0.35, v, 0.35, label="design" if sc == "design" else "monitoring")
    ax.set_xticks(range(4), [SPLIT_LABEL[s] for s in SPLITS], fontsize=8)
    ax.set_ylim(0.5, 1)
    ax.set_ylabel("macro F1")
    ax.set_title("Risk class (best regressor -> class)")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(du.RESULTS / "ml" / "static_suite.png", dpi=140)
    print("Figure:", du.RESULTS / "ml" / "static_suite.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    C = configs()
    if not a.summary:
        run_all(C)
    summarize(C)
