
"""
Correlation r between prediction and TEST betas, per vertex, shown per ROI.

r ignores baseline and amplitude: it only asks whether the pattern across the
10,000 images matches (high where the vertex responds high, low where it responds low).

Predictions are rebuilt from cf_results.csv (baseline + amplitude x prfmodel's Gaussian),
so no refitting is needed.

Run from the project folder:  python roi_correlation.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent
SUBJ = "subj02"
RESULTS_CSV = ROOT / "results/subj02_cf_TO-1/step1_sig5/cf_results.csv"
RDM_PATH    = ROOT / f"rdm/{SUBJ}/{SUBJ}_TO-1_fullrdm_correlation_train.npy"
MASK_PATH   = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train_test_mask.npy"
TEST_PATH   = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_test.npy"
TRAIN_PATH  = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train.npy"      # new
LABELS      = ROOT / f"betasMasks/short.reduced.{SUBJ}.testrois.npy"
LABELS_LH   = ROOT / f"betasMasks/lh.short.reduced.{SUBJ}.testrois.npy" 
OUT = RESULTS_CSV.parent
CHUNK = 1000                     # vertices per chunk (lower if RAM is tight)

roi_names = {1: "V1", 2: "V2", 3: "V3", 4: "hV4", 5: "VO-1", 6: "VO-2",
             7: "PHC-1", 8: "PHC-2", 9: "LO-1", 10: "LO-2", 11: "TO-1", 12: "TO-2"}
order = list(roi_names.values())

lab = np.load(LABELS, allow_pickle=True).astype(int)
y_train_check = np.load(TRAIN_PATH, mmap_mode="r")
y_test_check  = np.load(TEST_PATH,  mmap_mode="r")

# 1. look at the labels
print("first 20 labels :", lab[:20])
print("last 20 labels  :", lab[-20:])
print("counts per label:", dict(zip(*np.unique(lab, return_counts=True))))

# 2. same number of rows as the betas?
print("labels :", lab.shape[0])
print("train  :", y_train_check.shape)
print("test   :", y_test_check.shape)
print("match  :", lab.shape[0] == y_train_check.shape[0] == y_test_check.shape[0])

def gaussian(d, sigma):
    """prfmodel's Gaussian CF tuning (rows = vertices)."""
    s2 = (sigma * sigma)[:, None]
    return np.exp(-(d * d) / (2.0 * s2)) / (2.0 * np.pi * s2)


def main():
    res = pd.read_csv(RESULTS_CSV, sep=None, engine="python")
    res = res[res["r2_train"] > 1e-6].reset_index(drop=True)
    lab = np.load(LABELS, allow_pickle=True).astype(int)
    res["roi"] = pd.Series(lab[res["vertex"].to_numpy().astype(int)]).map(roi_names)

    mask = np.load(MASK_PATH).astype(bool)
    rdm = squareform(np.asarray(np.load(RDM_PATH, mmap_mode="r"), dtype=np.float32))[np.ix_(mask, mask)]
    y_all = np.load(TEST_PATH, mmap_mode="r")

    vtx = res["vertex"].to_numpy().astype(int)
    cen = res["center_index"].to_numpy().astype(int)
    sig = res["sigma"].to_numpy().astype(np.float64)
    base = res["baseline"].to_numpy()
    amp = res["amplitude"].to_numpy()

    r = np.empty(len(res))
    for i in range(0, len(res), CHUNK):
        sl = slice(i, i + CHUNK)
        d = rdm[cen[sl]].astype(np.float64)                         # (chunk, n_img)
        p = base[sl, None] + amp[sl, None] * gaussian(d, sig[sl])   # predictions
        y = np.asarray(y_all[vtx[sl]][:, mask], dtype=np.float64)   # test betas
        pc = p - p.mean(1, keepdims=True)
        yc = y - y.mean(1, keepdims=True)
        r[sl] = (pc * yc).sum(1) / np.sqrt((pc ** 2).sum(1) * (yc ** 2).sum(1))
        print(f"  vertices {min(i + CHUNK, len(res))}/{len(res)}")
    res["r_test"] = r

    summary = res.groupby("roi").agg(
        vertices=("r_test", "size"),
        median_r=("r_test", "median"),
        mean_r=("r_test", "mean"),
        share_r_above_0_3=("r_test", lambda x: (x > 0.3).mean()),
        best_r=("r_test", "max"),
    ).reindex(order)
    print(summary.to_string(float_format=lambda x: f"{x:.3f}"))
    summary.to_csv(OUT / "roi_correlation.csv")
    res[["vertex", "roi", "r_test"]].to_csv(OUT / "vertex_correlation.csv", index=False)

    # ---- plots ----
    fig, ax = plt.subplots(1, 2, figsize=(16, 5))

    a = ax[0]
    a.boxplot([res.loc[res["roi"] == n, "r_test"] for n in order], showfliers=False)
    a.set_xticks(range(1, len(order) + 1)); a.set_xticklabels(order, rotation=45)
    a.axhline(0, color="k", lw=0.8)
    a.set_ylabel("correlation r (prediction vs test betas)")
    a.set_title("Correlation per vertex, per ROI")

    a = ax[1]
    colors = plt.cm.tab20(np.r_[0:20:2, 1, 3])          # 12 distinct colours
    for n, col in zip(order, colors):
        x = np.sort(res.loc[res["roi"] == n, "r_test"].to_numpy())
        a.plot(x, 1 - np.arange(len(x)) / len(x), label=n, color=col, lw=1.8)
    a.set_xlabel("correlation r")
    a.set_ylabel("fraction of vertices with at least this r")
    a.set_title("How many vertices reach each r (further right = better)")
    a.legend(fontsize=8, ncol=2)

    fig.suptitle(f"CF model on the TO-1 RDM, {SUBJ}: prediction vs test correlation per ROI", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT / "roi_correlation.png", dpi=150)
    print(f"saved roi_correlation.png, roi_correlation.csv, vertex_correlation.csv in {OUT}")
    plt.show()


if __name__ == "__main__":
    main()