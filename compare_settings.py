"""
Compare CF results from different CENTER_STEP / sigma settings (accuracy + run time).

Put the four cf_results files in one folder and set their paths in RUNS.
Run from the project folder:  python compare_settings.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/compare_settings"

# label: (csv path, run time in hours as measured from the progress bar; None if unknown)
RUNS = {
    "step 1, 10 σ":  (ROOT / "results/subj02_cf_TO-1/step1_sig10/cf_results.csv",  4.19), 
    "step 1, 5 σ":   (ROOT / "results/subj02_cf_TO-1/step1_sig5/cf_results.csv",   2.85),
    "step 1, 15 σ": (ROOT / "results/subj02_cf_TO-1/step1_sig15/cf_results.csv", 8),   
    "step 10, 5 σ":  (ROOT / "results/subj02_cf_TO-1/step10_sig5/cf_results.csv",  1),
    "step 10, 10 σ": (ROOT / "results/subj02_cf_TO-1/step10_sig10/cf_results.csv", 0.5),
}
REFERENCE = "step 1, 10 σ"      # finest setting = reference
GOOD_R2 = 0.05                  # "good" vertices: reference test R2 above this
LS_FAIL = 1e-6                  # train R2 below this = least-squares failure (amplitude ~ 0)


def load(path):
    return pd.read_csv(path, sep=None, engine="python")     # works for comma- and tab-separated files


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {k: load(p) for k, (p, _) in RUNS.items()}
    for k, r in res.items():
        print(f"{k:14s}: {len(r):6d} vertices | sigma values: {np.round(np.sort(r.sigma.unique()), 3)}")

    # use only vertices present in all files
    common = set.intersection(*[set(r.vertex) for r in res.values()])
    print(f"\nvertices in all files: {len(common)}")
    if len(common) < 30000:
        print("WARNING: some files are incomplete (a full run has ~35,278 vertices). "
              "Use the full cf_results.csv files for the final comparison.")
    ref = res[REFERENCE].set_index("vertex").loc[sorted(common)]

    # vertices where prfmodel's least squares failed in ANY run (train R2 ~ 0): excluded from the fair comparison
    failed = np.zeros(len(ref), bool)
    for k, r in res.items():
        rr = r.set_index("vertex").loc[ref.index]
        n_fail = int((rr.r2_train < LS_FAIL).sum())
        print(f"{k:14s}: least-squares failures (train R2 < {LS_FAIL}): {n_fail}")
        failed |= (rr.r2_train < LS_FAIL).to_numpy()
    print(f"excluded from the fair comparison: {failed.sum()} vertices\n")

    keep = ~failed
    good = (ref.r2_test > GOOD_R2).to_numpy() & keep
    rows = []
    for k, r in res.items():
        rr = r.set_index("vertex").loc[ref.index]
        loss = (ref.r2_test - rr.r2_test)[good]
        rows.append({
            "setting": k,
            "hours": RUNS[k][1],
            "mean test R2": rr.r2_test[keep].mean(),
            "median test R2": rr.r2_test[keep].median(),
            "n > 0.1": int((rr.r2_test[keep] > 0.1).sum()),
            "n > 0.2": int((rr.r2_test[keep] > 0.2).sum()),
            "best": rr.r2_test.max(),
            "mean loss vs ref (good)": loss.mean(),
            "95% loss vs ref (good)": loss.quantile(0.95),
            "same center as ref": (rr.center_index == ref.center_index).mean(),
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparison.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 4):
        print(table.to_string(index=False))
    print(f"\ngood vertices (reference test R2 > {GOOD_R2}, no LS failure): {good.sum()}")

    # ---- plots ----
    others = [k for k in res if k != REFERENCE]
    fig, axes = plt.subplots(1, len(others), figsize=(5 * len(others), 4.6), squeeze=False)
    for ax, k in zip(axes[0], others):
        rr = res[k].set_index("vertex").loc[ref.index]
        ax.scatter(ref.r2_test[keep], rr.r2_test[keep], s=2, alpha=0.3)
        lo = min(ref.r2_test[keep].min(), rr.r2_test[keep].min()); hi = max(ref.r2_test.max(), rr.r2_test.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.set_xlabel(f"test R² ({REFERENCE})"); ax.set_ylabel(f"test R² ({k})")
        ax.set_title(f"{k} vs reference")
    fig.tight_layout(); fig.savefig(OUT / "scatter_vs_reference.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    data = [(ref.r2_test - res[k].set_index("vertex").loc[ref.index].r2_test)[good] for k in others]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks(range(1, len(others) + 1), others)
    ax.axhline(0, color="k", lw=1); ax.axhline(0.005, color="gray", ls="--", lw=1, label="0.005")
    ax.set_ylabel("test R² loss vs reference (good vertices)"); ax.legend()
    ax.set_title("Accuracy lost compared with step 1, 10 σ (above 0 = worse)")
    fig.tight_layout(); fig.savefig(OUT / "loss_vs_reference.png", dpi=150)

    t = table.dropna(subset=["hours"])
    if len(t):
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.scatter(t["hours"], t["n > 0.1"], s=80)
        for _, row in t.iterrows():
            ax.annotate(row.setting, (row.hours, row["n > 0.1"]), xytext=(5, 3), textcoords="offset points")
        ax.set_xlabel("run time (hours)"); ax.set_ylabel("vertices with test R² > 0.1")
        ax.set_title("Accuracy vs. run time")
        fig.tight_layout(); fig.savefig(OUT / "accuracy_vs_time.png", dpi=150)

    print(f"\nplots and table saved to {OUT}")
    plt.show()


if __name__ == "__main__":
    main()