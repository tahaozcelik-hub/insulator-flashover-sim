"""Data loading and feature sets.

Two scenarios are defined:
  * 'design'     : design + site/weather conditions (inputs known to the operator/designer)
  * 'monitoring' : 'design' + quantities measurable in the field
                   (leakage current, STRI hydrophobicity class)
Internal model variables (k_h, sigma_uS, x_crit, E_creep_kVm, P_fo) are never used
as inputs in any scenario (to avoid target leakage).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

CATEGORICAL = ["design", "material", "family", "sps", "vtype"]
NUMERIC_DESIGN = [
    "Vsys_kV", "ring", "L_creep_cm", "L_arc_cm", "form_factor", "D_avg_cm", "CF",
    "kappa", "n_units", "USCD", "Emax_kVcm",
    "ESDD", "NSDD", "TB", "RH", "T_C", "fog", "rain_mmh", "kappa_rain",
    "altitude_m", "years", "UV", "t_dep_h", "t_wet_h",
]
NUMERIC_MONITORING = NUMERIC_DESIGN + ["I_leak_mA", "HC"]
LOG_FEATURES = ["ESDD", "NSDD", "t_dep_h", "t_wet_h", "kappa_rain", "I_leak_mA"]

TARGET_REG = "U50_kV"
TARGET_MARGIN = "margin"
TARGET_CLS = "risk"
RISK_ORDER = ["high", "medium", "low", "safe"]


def load(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else DATA / "raw" / "dataset_static.csv"
    df = pd.read_csv(path)
    for c in CATEGORICAL + [TARGET_CLS]:
        if c in df:
            df[c] = df[c].astype("category")
    return df


def feature_matrix(df: pd.DataFrame, scenario: str = "design",
                   noise: float = 0.0, rng: np.random.Generator | None = None) -> pd.DataFrame:
    """Numeric + one-hot feature matrix. If noise>0, relative Gaussian measurement
    noise is added to the measurable inputs (field measurement uncertainty)."""
    num = NUMERIC_MONITORING if scenario == "monitoring" else NUMERIC_DESIGN
    X = df[num].astype(float).copy()
    if noise > 0:
        rng = rng or np.random.default_rng(0)
        measured = [c for c in ["ESDD", "NSDD", "TB", "RH", "T_C", "rain_mmh",
                                "kappa_rain", "I_leak_mA", "HC"] if c in X]
        X[measured] *= 1 + noise * rng.standard_normal((len(X), len(measured)))
        X[measured] = X[measured].clip(lower=1e-6)
    # scale-free (normalized) geometry features, for generalization across
    # voltage levels
    X["F_per_m"] = df["form_factor"] / (df["L_creep_cm"] / 100)
    X["Vs_per_creep_kVm"] = df["V_service_kV"] / (df["L_creep_cm"] / 100)
    X["L_arc_m"] = df["L_arc_cm"] / 100
    for c in LOG_FEATURES:
        if c in X:
            X["log_" + c] = np.log10(X[c].clip(lower=1e-6))
    X = pd.concat([X, pd.get_dummies(df[["design", "sps", "vtype"]], dtype=float)], axis=1)
    return X


def targets(df: pd.DataFrame):
    y_reg = df[TARGET_REG].to_numpy(float)
    y_margin = df[TARGET_MARGIN].to_numpy(float)
    y_cls = pd.Categorical(df[TARGET_CLS], categories=RISK_ORDER).codes
    return y_reg, y_margin, y_cls
