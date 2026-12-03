"""
Print a comparison of CF results for different center steps (for the report / professor).

Run from the project folder:  python compare_runs.py
Edit RUNS below so each label points to that run's cf_results CSV.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/subj02_cf_TO-1"

RUNS = {
    "step 2":  OUT / "cf_results_2.csv",
    "step 10": OUT / "cf_results_10.csv",
}

pd.set_option("display.width", 150)
pd.set_option("display.precision", 4)


def summary(r):
    smax = r["sigma"].max()
    return {
        "vertices": len(r),
        "mean train R2": r.r2_train.mean(),
        "mean test R2": r.r2_test.mean(),
        "median test R2": r.r2_test.median(),
        "best test R2": r.r2_test.max(),
        "test R2 > 0.05": int((r.r2_test > 0.05).sum()),
        "test R2 > 0.1": int((r.r2_test > 0.1).sum()),
        "test R2 > 0.2": int((r.r2_test > 0.2).sum()),
        "test R2 > 0.3": int((r.r2_test > 0.3).sum()),
        "negative test R2 (%)": 100 * (r.r2_test < 0).mean(),
        "at max sigma (%)": 100 * np.isclose(r["sigma"], smax).mean(),
        "different centers": r.center_index.nunique(),
    }


def main():
    res = {k: pd.read_csv(p) for k, p in RUNS.items() if Path(p).exists()}
    missing = [k for k, p in RUNS.items() if not Path(p).exists()]
    if missing:
        print("Not found (skipped):", ", ".join(missing))
    if not res:
        return

    print("\n=== Whole-brain summary ===")
    print(pd.DataFrame({k: summary(r) for k, r in res.items()}).to_string())

    for k, r in res.items():
        print(f"\n=== Top 5 vertices: {k} ===")
        top = r.sort_values("r2_test", ascending=False).head(5).copy()
        top["center_index"] = top["center_index"].astype(int)
        print(top[["vertex", "center_index", "sigma", "baseline", "amplitude", "r2_train", "r2_test"]].to_string(index=False))

    keys = list(res)
    if len(keys) >= 2:
        a, b = keys[0], keys[1]
        m = res[a].merge(res[b], on="vertex", suffixes=("_a", "_b"))
        good = (m.r2_test_a > 0.05) | (m.r2_test_b > 0.05)
        d = (m.r2_test_a - m.r2_test_b)[good]
        print(f"\n=== Vertex-by-vertex: {a} vs {b} (vertices with test R2 > 0.05 in either: {good.sum()}) ===")
        print(f"mean difference ({a} - {b}): {d.mean():.4f}")
        print(f"median difference          : {d.median():.4f}")
        print(f"{a} better: {(d > 0).mean():.1%} | {b} better: {(d < 0).mean():.1%} | equal: {(d == 0).mean():.1%}")
        print(f"same center chosen: {(m.center_index_a == m.center_index_b).mean():.1%}")


if __name__ == "__main__":
    main()