"""
Connective field (CF) model in TO-1 representational space (NSD, subj02).

Adapted from Practical 4 (popylar workshop, 04-cf-visual-fmri):
  - distance_matrix : TO-1 image x image RDM  (instead of V1 cortical distance)
  - source_response : identity matrix         (image j is "shown" in column j)
  - targets         : betas, vertices x images (instead of BOLD timecourses)

Fit on the training betas (showings 1+2), evaluate on the test betas (showing 3).

Run from the project folder:  python fit_cf_rdm.py
"""

import os

os.environ["KERAS_BACKEND"] = "tensorflow"

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.spatial.distance import squareform

from prfmodel.fitters import GridFitter, LeastSquaresFitter
from prfmodel.models.cf import GaussianCFModel
from prfmodel.stimuli import CFStimulus
from prfmodel.utils import batched, calculate_r_squared

pd.set_option("display.precision", 3)

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
SUBJ = "subj02"

RDM_PATH   = ROOT / f"rdm/{SUBJ}/{SUBJ}_TO-1_fullrdm_correlation_train.npy"
MASK_PATH  = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train_test_mask.npy"
TRAIN_PATH = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train.npy"
TEST_PATH  = ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_test.npy"
OUT_DIR    = ROOT / f"results/{SUBJ}_cf_TO-1"

# Start small to check everything runs, then scale up:
N_VERTICES  = None     # None = all 35,278 target vertices
CENTER_STEP = 10       # 1 = every image as candidate center; 10 = every 10th image
SIGMAS      = np.geomspace(0.05, 1.0, 10)   # in RDM units (RDM runs ~0.17-1.8)

GRID_BATCH = 5
LS_BATCH   = 200
PRED_BATCH = 200


# --------------------------------------------------------------------------
# 1. Load data and apply the image mask
# --------------------------------------------------------------------------
def load_data():
    rdm_c = np.load(RDM_PATH, mmap_mode="r")
    mask = np.load(MASK_PATH).astype(bool)
    y_train = np.load(TRAIN_PATH, mmap_mode="r")
    y_test = np.load(TEST_PATH, mmap_mode="r")

    # n_img = int((1 + np.sqrt(1 + 8 * rdm_c.size)) / 2)
    # assert mask.size == n_img == y_train.shape[1] == y_test.shape[1], "image counts don't match"
    # assert y_train.shape[0] == y_test.shape[0], "train/test have different numbers of vertices"

    rdm = squareform(np.asarray(rdm_c, dtype=np.float32))  # (n_img, n_img)

    # Image mask: rows+cols of the RDM, columns (images) of the betas
    rdm = rdm[np.ix_(mask, mask)]
    y_train = np.asarray(y_train[:, mask], dtype=np.float32)
    y_test = np.asarray(y_test[:, mask], dtype=np.float32)

    # Vertex validity: drop vertices with NaN/inf in train or test (like response_is_valid)
    # check if this is needed by  checking if any nan or inifinite values exist in y_train or y_test
    vertex_ok = np.all(np.isfinite(y_train), axis=1) & np.all(np.isfinite(y_test), axis=1)
    y_train, y_test = y_train[vertex_ok], y_test[vertex_ok]
    vertex_idx = np.where(vertex_ok)[0]  # row numbers in the original betas file

    if N_VERTICES is not None:
        y_train, y_test, vertex_idx = y_train[:N_VERTICES], y_test[:N_VERTICES], vertex_idx[:N_VERTICES]

    print(f"RDM     : {rdm.shape}")
    print(f"y_train : {y_train.shape}")
    print(f"y_test  : {y_test.shape}")
    return rdm, y_train, y_test, vertex_idx


# --------------------------------------------------------------------------
# 2. Fit (train only), predict, evaluate (test)
# --------------------------------------------------------------------------
def fit_and_evaluate(rdm, y_train, y_test, label="real"):
    # what is n_img?  it is the number of images, which is the number of rows (or columns) in the RDM
    n_img = rdm.shape[0]

    # Stimulus: RDM as "distance matrix", identity as "source response"
    stimulus = CFStimulus(
        distance_matrix=rdm,
        source_response=np.eye(n_img, dtype=np.float32),
    )
    cf_model = GaussianCFModel()

    grid_param_ranges = {
        "center_index": np.arange(0, n_img, CENTER_STEP),  # candidate preferred images
        "sigma": SIGMAS,
        "baseline": [0.0],
        "amplitude": [1.0],
    }

    # Grid search: best center + sigma per vertex
    grid_fitter = GridFitter(model=cf_model, stimulus=stimulus, compile_step=True)
    grid_history, grid_params = grid_fitter.fit(
        data=y_train,
        parameter_values=grid_param_ranges,
        batch_size=GRID_BATCH,
    )

    # Least squares: baseline + amplitude per vertex
    ls_fitter = LeastSquaresFitter(model=cf_model, stimulus=stimulus)
    ls_history, ls_params = ls_fitter.fit(
        data=y_train,
        parameters=grid_params,
        slope_name="amplitude",
        intercept_name="baseline",
        batch_size=LS_BATCH,
    )

    # Predict with frozen parameters (same images -> same prediction for train and test)
    predict_batched = batched(cf_model)
    pred = np.asarray(predict_batched(stimulus, ls_params, batch_size=PRED_BATCH))

    r2_train = np.asarray(calculate_r_squared(y_train, pred))
    r2_test = np.asarray(calculate_r_squared(y_test, pred))

    print(f"[{label}] median R2 train = {np.median(r2_train):.4f} | median R2 test = {np.median(r2_test):.4f}")
    return ls_params, pred, r2_train, r2_test


# --------------------------------------------------------------------------
# 3. Reference: how well do train betas predict test betas directly?
#    (rough ceiling for how much a model can explain per vertex)
# --------------------------------------------------------------------------
def train_test_reliability(y_train, y_test):
    a = y_train - y_train.mean(1, keepdims=True)
    b = y_test - y_test.mean(1, keepdims=True)
    r = (a * b).sum(1) / np.sqrt((a**2).sum(1) * (b**2).sum(1))
    return r  # Pearson r per vertex; r**2 ~ variance ceiling


# --------------------------------------------------------------------------
# 4. Plots
# --------------------------------------------------------------------------
RDM_PLOT_STEP = 1    # show every 20th image in the RDM plot (10000 -> 500), full size is too big to draw


def plot_rdm(rdm):
    sub = rdm[::RDM_PLOT_STEP, ::RDM_PLOT_STEP]
    off = rdm[np.triu_indices_from(rdm, k=1)]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    im = axes[0].imshow(sub, cmap="viridis", vmin=np.percentile(off, 1), vmax=np.percentile(off, 99))
    axes[0].set_title(f"TO-1 RDM (every {RDM_PLOT_STEP}th image, {sub.shape[0]} x {sub.shape[1]})")
    axes[0].set_xlabel("image"); axes[0].set_ylabel("image")
    fig.colorbar(im, ax=axes[0], label="correlation distance (1 - r)")

    axes[1].hist(off[:: max(1, off.size // 2_000_000)], bins=100, color="gray")
    axes[1].set_title("Distribution of RDM distances")
    axes[1].set_xlabel("correlation distance (1 - r)"); axes[1].set_ylabel("count")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "rdm.png", dpi=150)


def plot_prediction_fit(rdm, y_test, pred, results, n_best=3):
    r2_test = results["r2_test"].to_numpy()
    best = np.argsort(r2_test)[::-1][:n_best]          # row positions of the best vertices

    fig, axes = plt.subplots(n_best, 2, figsize=(12, 4 * n_best), squeeze=False)
    for row, i in enumerate(best):
        vtx = int(results["vertex"].iloc[i])
        c = int(results["center_index"].iloc[i])
        s = float(results["sigma"].iloc[i])

        # (a) predicted vs actual test betas
        ax = axes[row, 0]
        ax.scatter(pred[i], y_test[i], s=2, alpha=0.2)
        lo, hi = np.percentile(np.r_[pred[i], y_test[i]], [0.5, 99.5])
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        r = np.corrcoef(pred[i], y_test[i])[0, 1]
        ax.set_title(f"vertex {vtx}: test R2 = {r2_test[i]:.3f}, r = {r:.3f}")
        ax.set_xlabel("predicted beta"); ax.set_ylabel("actual test beta")

        # (b) tuning curve: betas vs RDM distance from the preferred image
        ax = axes[row, 1]
        d = rdm[c]
        order = np.argsort(d)
        ax.scatter(d, y_test[i], s=2, alpha=0.15, label="actual test betas")
        # binned mean of test betas, to see the trend through the noise
        bins = np.linspace(d.min(), d.max(), 25)
        idx = np.digitize(d, bins)
        means = [y_test[i][idx == b].mean() if np.any(idx == b) else np.nan for b in range(1, len(bins))]
        ax.plot((bins[:-1] + bins[1:]) / 2, means, "o-", color="orange", label="binned mean (test)")
        ax.plot(d[order], pred[i][order], "r", lw=2, label="model prediction")
        ax.set_title(f"tuning around image {c} (sigma = {s:.3f})")
        ax.set_xlabel("TO-1 RDM distance from preferred image"); ax.set_ylabel("beta")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "prediction_vs_test.png", dpi=150)


def plot_r2_summary(results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(results["r2_train"], bins=60, alpha=0.6, label="train")
    axes[0].hist(results["r2_test"], bins=60, alpha=0.6, label="test")
    axes[0].axvline(0, color="k", lw=1)
    axes[0].set_title("R2 per vertex"); axes[0].set_xlabel("R2"); axes[0].set_ylabel("vertices")
    axes[0].legend()

    axes[1].scatter(results["reliability_r"] ** 2, results["r2_test"], s=4, alpha=0.4)
    lim = max(results["reliability_r"].max() ** 2, results["r2_test"].max())
    axes[1].plot([0, lim], [0, lim], "k--", lw=1, label="ceiling (test R2 = reliability r^2)")
    axes[1].set_title("Test R2 vs. noise ceiling")
    axes[1].set_xlabel("reliability r^2 (train vs test betas)"); axes[1].set_ylabel("test R2")
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "r2_summary.png", dpi=150)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rdm, y_train, y_test, vertex_idx = load_data()

    params, pred, r2_train, r2_test = fit_and_evaluate(rdm, y_train, y_test, label="real")

    reliability = train_test_reliability(y_train, y_test)

    results = params.copy() if isinstance(params, pd.DataFrame) else pd.DataFrame(params)
    results.insert(0, "vertex", vertex_idx)
    results["r2_train"] = r2_train
    results["r2_test"] = r2_test
    results["reliability_r"] = reliability

    results.to_csv(OUT_DIR / "cf_results.csv", index=False)
    np.save(OUT_DIR / "pred.npy", pred.astype(np.float32))
    print(f"saved to {OUT_DIR}")
    print(results.describe()) 
    print(results.sort_values("r2_test", ascending=False).head(10))
    print(results["center_index"].value_counts().head())


     # --- show some predictions next to the real betas ---
    np.set_printoptions(precision=3, suppress=True)
    print("pred shape:", pred.shape)
    for v in range(3):                       # first 3 vertices
        print(f"\nvertex {vertex_idx[v]}")
        print("  predicted :", pred[v, :8])   # first 8 images
        print("  train     :", y_train[v, :8])
        print("  test      :", y_test[v, :8])

    # --- plots (saved as PNG in OUT_DIR, and shown on screen) ---
    plot_rdm(rdm)
    plot_prediction_fit(rdm, y_test, pred, results, n_best=3)
    plot_r2_summary(results)
    print(f"plots saved to {OUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()