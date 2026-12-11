"""
Is a coarse sigma grid (5 values) good enough?

For every good vertex we keep its center image (from your step-1 results) and
compute train and test R2 for MANY sigma values between 0.35 and 2.0.
Then we simulate grids with 2, 3, 5, 10, 15, 20 and 100 sigma values:
each grid picks the sigma with the best TRAIN fit (like GridFitter),
and we look at the TEST R2 of that choice.

If the 5-value grid loses almost nothing compared with 100 values,
the coarse grid is as accurate as a fine one, and it is 2-20x cheaper.

Run from the project folder:  python sigma_grid_proof.py
Takes a few minutes (no prfmodel needed, only NumPy).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform

# ---------------- settings ----------------
ROOT = Path(__file__).resolve().parent
SUBJ = "subj02"
RDM_PATH    = ROOT / f"rdm/{SUBJ}/{SUBJ}_TO-1_fullrdm_correlation_train.npy"
MASK_PATH   = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train_test_mask.npy"
TRAIN_PATH  = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train.npy"
TEST_PATH   = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_test.npy"
RESULTS_CSV = ROOT / "results/subj02_cf_TO-1/step1_sig10/cf_results.csv"   # gives each vertex's center
OUT_PNG     = ROOT / "sigma_grid_proof.png"

SIG_LO, SIG_HI = 0.35, 2.0
GRIDS  = [2, 3, 5, 10, 15, 20, 100]  # number of sigma values to compare (100 = "fine"); 15 = your step-1 / 15-sigma run
GOOD   = 0.1                        # good vertex = test R2 above this
CHUNK  = 500                        # vertices per chunk (lower if RAM is tight)


def sigma_curves(rdm, y_train, y_test, centers, sigmas):
    """
    For each vertex and each sigma: train correlation and test R2.
    Baseline/amplitude are fitted on TRAIN (least squares), then tested on TEST.
    Returns two arrays (n_vertices, n_sigmas).
    """
    n_v, n_s = len(centers), len(sigmas)
    r_train = np.empty((n_v, n_s))
    r2_test = np.empty((n_v, n_s))

    for i in range(0, n_v, CHUNK):
        sl = slice(i, i + CHUNK)
        d2 = rdm[centers[sl]].astype(np.float64) ** 2              # (chunk, n_img)
        ytr = np.asarray(y_train[sl], dtype=np.float64)
        yte = np.asarray(y_test[sl], dtype=np.float64)
        ytr_c = ytr - ytr.mean(axis=1, keepdims=True)
        yte_ss = ((yte - yte.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        ytr_ss = (ytr_c ** 2).sum(axis=1)

        for j, s in enumerate(sigmas):
            w = np.exp(-d2 / (2.0 * s * s))                       # Gaussian tuning
            wm = w.mean(axis=1, keepdims=True)
            wc = w - wm
            var = (wc ** 2).sum(axis=1)
            cov = (wc * ytr_c).sum(axis=1)
            r_train[sl, j] = cov / np.sqrt(var * ytr_ss)           # what the grid maximises
            amp = cov / var                                        # least squares on train
            base = ytr.mean(axis=1) - amp * wm[:, 0]
            pred = base[:, None] + amp[:, None] * w
            r2_test[sl, j] = 1.0 - ((yte - pred) ** 2).sum(axis=1) / yte_ss
        print(f"  vertices {min(i + CHUNK, n_v)}/{n_v}")
    return r_train, r2_test


def pick_with_grid(r_train, r2_test, all_sig, grid_sig):
    """Test R2 when only the sigmas in grid_sig are allowed (choose by best train r)."""
    cols = np.searchsorted(all_sig, grid_sig)
    best = cols[np.argmax(r_train[:, cols], axis=1)]
    return r2_test[np.arange(len(best)), best], all_sig[best]


def main():
    # ---- data ----
    res = pd.read_csv(RESULTS_CSV, sep=None, engine="python")
    good = res[(res["r2_test"] > GOOD) & (res["r2_train"] > 1e-6)]
    vertices = good["vertex"].to_numpy().astype(int)       # rows in the betas files
    centers  = good["center_index"].to_numpy().astype(int)
    print(f"good vertices: {len(good)}")

    mask = np.load(MASK_PATH).astype(bool)
    rdm = squareform(np.asarray(np.load(RDM_PATH, mmap_mode="r"), dtype=np.float32))
    rdm = rdm[np.ix_(mask, mask)]
    y_train = np.asarray(np.load(TRAIN_PATH, mmap_mode="r")[vertices][:, mask], dtype=np.float32)
    y_test  = np.asarray(np.load(TEST_PATH,  mmap_mode="r")[vertices][:, mask], dtype=np.float32)

    # ---- all sigma values used by any grid ----
    grids = {n: np.geomspace(SIG_LO, SIG_HI, n) for n in GRIDS}
    all_sig = np.unique(np.round(np.concatenate(list(grids.values())), 10))
    grids = {n: np.round(g, 10) for n, g in grids.items()}
    print(f"computing {len(all_sig)} sigma values ...")
    r_train, r2_test = sigma_curves(rdm, y_train, y_test, centers, all_sig)

    # ---- simulate each grid ----
    fine_r2, _ = pick_with_grid(r_train, r2_test, all_sig, grids[max(GRIDS)])
    rows, losses = [], {}
    for n in GRIDS:
        r2, _ = pick_with_grid(r_train, r2_test, all_sig, grids[n])
        loss = fine_r2 - r2
        losses[n] = loss
        rows.append({"sigma values": n,
                     "grid candidates": 10000 * n,
                     "mean test R2": r2.mean(),
                     "mean loss vs 100": loss.mean(),
                     "95% loss vs 100": np.percentile(loss, 95),
                     "% vertices loss > 0.005": (loss > 0.005).mean() * 100})
    table = pd.DataFrame(rows)
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # ---- plots ----
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))

    # (a) loss vs number of sigma values
    a = ax[0, 0]
    a.plot(table["sigma values"], table["mean loss vs 100"], "o-", label="mean loss")
    a.plot(table["sigma values"], table["95% loss vs 100"], "s--", label="95% loss")
    a.axhline(0.005, color="gray", ls=":", label="threshold 0.005")
    a.axvline(5, color="tab:green", alpha=0.4, lw=6, label="chosen: 5 values")
    a.set_xscale("log"); a.set_xticks(GRIDS); a.set_xticklabels(GRIDS)
    a.set_xlabel("number of sigma values in the grid")
    a.set_ylabel("test R² lost vs 100 sigma values")
    a.set_title("(a) Accuracy lost with a coarser sigma grid")
    a.legend()

    # (b) accuracy vs cost
    a = ax[0, 1]
    a.plot(table["grid candidates"], table["mean test R2"], "o-")
    for _, r in table.iterrows():
        a.annotate(f"{int(r['sigma values'])} σ", (r["grid candidates"], r["mean test R2"]),
                   textcoords="offset points", xytext=(5, -12))
    a.set_xscale("log")
    a.set_xlabel("grid candidates per vertex (= cost, step 1)")
    a.set_ylabel(f"mean test R² (good vertices, n = {len(good)})")
    a.set_title("(b) Accuracy vs cost: flat after a few sigma values")

    # (c) test R2 as a function of sigma for the 3 best vertices
    a = ax[1, 0]
    best3 = np.argsort(-fine_r2)[:3]
    cols5 = np.searchsorted(all_sig, grids[5])
    for k in best3:
        line, = a.plot(all_sig, r2_test[k], lw=1.5, label=f"vertex {vertices[k]}")
        a.plot(all_sig[cols5], r2_test[k, cols5], "o", color=line.get_color())
    a.set_xscale("log")
    a.set_xticks(all_sig[cols5]); a.set_xticklabels([f"{s:.2f}" for s in all_sig[cols5]])
    a.minorticks_off()
    a.set_xlabel("sigma"); a.set_ylabel("test R²")
    a.set_title("(c) Test R² across sigma (dots = the 5-value grid)\nbroad curves → few sigma values suffice")
    a.legend(fontsize=8)

    # (d) distribution of the loss for the 5-value grid
    a = ax[1, 1]
    a.hist(losses[5], bins=60, color="tab:green", alpha=0.8)
    a.axvline(losses[5].mean(), color="k", ls="--", label=f"mean = {losses[5].mean():.4f}")
    a.axvline(0.005, color="gray", ls=":", label="threshold 0.005")
    a.set_xlabel("test R² lost: 5 vs 100 sigma values")
    a.set_ylabel("number of good vertices")
    a.set_title("(d) Loss per vertex with the 5-value grid")
    a.legend()

    fig.suptitle("Is a coarse sigma grid enough?  (center fixed, sigma between "
                 f"{SIG_LO} and {SIG_HI})", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    print(f"saved {OUT_PNG}")
    plt.show()


if __name__ == "__main__":
    main()