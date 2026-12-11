"""
Predictions vs TEST data for several settings side by side - from saved results, no refitting.

The same vertices are shown for every setting (the best ones in REFERENCE), so you can
compare how each setting predicts the same data.

  Figure 1: predicted beta vs actual test beta   (rows = vertices, columns = settings)
  Figure 2: tuning curves                        (same layout)

Predictions are rebuilt from each cf_results.csv: baseline + amplitude x prfmodel's Gaussian.

Run from the project folder:  python plot_test_fit_compare.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform

# ---------------- settings ----------------
ROOT = Path(__file__).resolve().parent
SUBJ = "subj02"
RUNS = {                                              # label: folder with cf_results.csv
    "step 1, 5 σ":   ROOT / "results/subj02_cf_TO-1/step1_sig5",
    "step 1, 10 σ":  ROOT / "results/subj02_cf_TO-1/step1_sig10",
    "step 1, 15 σ":  ROOT / "results/subj02_cf_TO-1/step1_sig15",
    "step 10, 5 σ":  ROOT / "results/subj02_cf_TO-1/step10_sig5",
    "step 10, 10 σ": ROOT / "results/subj02_cf_TO-1/step10_sig10",
}
REFERENCE = "step 1, 5 σ"          # vertices are chosen as the best in this run
N_BEST    = 3
VERTICES  = None                   # or a list of vertex numbers, e.g. [13145, 13155]
RDM_PATH  = ROOT / f"rdm/{SUBJ}/{SUBJ}_TO-1_fullrdm_correlation_train.npy"
MASK_PATH = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train_test_mask.npy"
TEST_PATH = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_test.npy"
TRAIN_PATH = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train.npy"
DATA      = "train"                # "train" = data the model was fitted on, "test" = new data
OUT_DIR   = ROOT / "results/subj02_cf_TO-1"


def gaussian(d, sigma):
    """prfmodel's Gaussian CF tuning."""
    s2 = sigma * sigma
    return np.exp(-(d * d) / (2.0 * s2)) / (2.0 * np.pi * s2)


def main():
    res = {k: pd.read_csv(p / "cf_results.csv", sep=None, engine="python").set_index("vertex")
           for k, p in RUNS.items()}

    if VERTICES is None:
        vertices = res[REFERENCE]["r2_test"].sort_values(ascending=False).index[:N_BEST].tolist()
    else:
        vertices = list(VERTICES)
    print("vertices:", vertices)

    mask = np.load(MASK_PATH).astype(bool)
    rdm = squareform(np.asarray(np.load(RDM_PATH, mmap_mode="r"), dtype=np.float32))[np.ix_(mask, mask)]
    y_test_all = np.load(TRAIN_PATH if DATA == "train" else TEST_PATH, mmap_mode="r")
    print("comparing predictions with the", DATA.upper(), "betas")

    nr, nc = len(vertices), len(RUNS)
    fig1, ax1 = plt.subplots(nr, nc, figsize=(3.8 * nc, 3.6 * nr), squeeze=False)
    fig2, ax2 = plt.subplots(nr, nc, figsize=(3.8 * nc, 3.6 * nr), squeeze=False)

    for row, vtx in enumerate(vertices):
        y = np.asarray(y_test_all[vtx][mask], dtype=np.float64)
        lo, hi = np.percentile(y, [0.5, 99.5])
        for col, (label, r_all) in enumerate(res.items()):
            r = r_all.loc[vtx]
            c, s = int(r["center_index"]), float(r["sigma"])
            d = rdm[c].astype(np.float64)
            p = r["baseline"] + r["amplitude"] * gaussian(d, s)
            r2 = 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            failed = r["r2_train"] < 1e-6
            note = "  (LS failed)" if failed else ""

            # figure 1: predicted vs actual
            a = ax1[row, col]
            a.scatter(p, y, s=2, alpha=0.2)
            a.plot([lo, hi], [lo, hi], "k--", lw=1)
            a.set_title(f"{label}\nvertex {vtx}: {DATA} R² = {r2:.3f}{note}", fontsize=9)
            if row == nr - 1: a.set_xlabel("predicted beta")
            if col == 0:      a.set_ylabel(f"actual {DATA} beta")

            # figure 2: tuning curve
            a = ax2[row, col]
            order = np.argsort(d)
            a.scatter(d, y, s=2, alpha=0.12)
            bins = np.linspace(d.min(), d.max(), 25)
            idx = np.digitize(d, bins)
            means = [y[idx == b].mean() if np.any(idx == b) else np.nan for b in range(1, len(bins))]
            a.plot((bins[:-1] + bins[1:]) / 2, means, "o-", ms=3, color="tab:orange", label=f"mean {DATA} beta")
            a.plot(d[order], p[order], "r", lw=2, label="prediction")
            a.set_title(f"{label}\nvertex {vtx}: center {c}, σ = {s:.2f}", fontsize=9)
            if row == nr - 1: a.set_xlabel("RDM distance from preferred image")
            if col == 0:      a.set_ylabel(f"{DATA} beta")
            if row == 0 and col == 0: a.legend(fontsize=7)

    # same axis ranges within each row, so the settings are easy to compare
    for axes in (ax1, ax2):
        for row in range(nr):
            xs = [axes[row, c].get_xlim() for c in range(nc)]
            ys = [axes[row, c].get_ylim() for c in range(nc)]
            for c in range(nc):
                axes[row, c].set_xlim(min(x[0] for x in xs), max(x[1] for x in xs))
                axes[row, c].set_ylim(min(y[0] for y in ys), max(y[1] for y in ys))

    fig1.suptitle(f"Predicted vs actual {DATA} betas, per setting (one dot = one image)", fontsize=13)
    fig2.suptitle(f"Tuning curves on the {DATA} data, per setting", fontsize=13)
    for f, name in ((fig1, f"compare_pred_vs_{DATA}.png"), (fig2, f"compare_tuning_curves_{DATA}.png")):
        f.tight_layout()
        f.savefig(OUT_DIR / name, dpi=150)
        print("saved", OUT_DIR / name)
    plt.show()


if __name__ == "__main__":
    main()