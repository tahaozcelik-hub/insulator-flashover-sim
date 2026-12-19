"""Module D entry point: synthetic spray-test images + all HC classifier experiments.

Steps (each is skipped if its output already exists, unless --force):
  1. hc_image_gen.py     -> data/raw/hc_images.npz, hc_images_meta.csv (3000 images per class)
  2. train_hc_images.py  --split random                                   -> results/ml_hc/random/
  3. train_hc_images.py  --split color                                    -> results/ml_hc/color/
  4. train_hc_images.py  --split random --aug strong --models SmallCNN,ResNet-18
                                                                          -> results/ml_hc/random_strongaug/
Afterwards run the MATLAB stage run_pipeline('hc_impact') to propagate the confusion
matrices to U50 (results/ml_hc/hc_u50_impact.csv).

Usage:
  python run_hc_suite.py              # everything that is missing
  python run_hc_suite.py --skip_gen   # use the published hc_images.npz from Zenodo
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RAW = ROOT / "data" / "raw"
RES = ROOT / "results" / "ml_hc"

RUNS = [
    ("random", ["--split", "random", "--epochs", "30"]),
    ("color", ["--split", "color", "--epochs", "30"]),
    ("random_strongaug", ["--split", "random", "--epochs", "30", "--aug", "strong",
                          "--models", "SmallCNN,ResNet-18"]),
]


def run(args):
    print(">>", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=HERE)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip_gen", action="store_true", help="do not generate images")
    ap.add_argument("--force", action="store_true", help="re-run steps whose outputs exist")
    ap.add_argument("--n_per_class", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()

    if not a.skip_gen and (a.force or not (RAW / "hc_images.npz").exists()):
        run([HERE / "hc_image_gen.py", "--n_per_class", a.n_per_class, "--out", RAW,
             "--workers", a.workers])
    if not (RAW / "hc_images.npz").exists():
        sys.exit(f"missing {RAW / 'hc_images.npz'}: generate it or download it from the Zenodo record")
    for name, extra in RUNS:
        if a.force or not (RES / name / "metrics.csv").exists():
            run([HERE / "train_hc_images.py", "--data", RAW, *extra])
        else:
            print(f"skip {name}: results exist")
    print("Done. Next (MATLAB): run_pipeline('hc_impact')")


if __name__ == "__main__":
    main()
