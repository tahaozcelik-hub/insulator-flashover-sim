"""Build experiment_design_summary.csv from results/bayes/<run>/U50_bands.csv files."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2] / "results" / "bayes"
RUNS = [("literature", "literature only"), ("literature+E1", "+E1 SiR NSDD series"),
        ("literature+E2", "+E2 SiR HC series"), ("literature+E3", "+E3 porcelain string"),
        ("literature+E1+E2+E3", "+E1+E2+E3")]
rows = []
for folder, name in RUNS:
    b = pd.read_csv(ROOT / folder / "U50_bands.csv")
    for _, r in b.iterrows():
        rows.append(dict(run=name, scenario=r["scenario"], case=r["case"],
                         half_width_pct=100 * r["half_width"], p05=r["p05"], p95=r["p95"]))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "experiment_design_summary.csv", index=False)
print(out.pivot_table(index="run", columns=["scenario", "case"], values="half_width_pct").round(1).to_string())
