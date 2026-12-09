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
from prfmodel.models.cf import CFStimulusEncoder, GaussianCFModel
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
# old result was for center step = 10 now lets try 5
# now at 2
CENTER_STEP = 1      # 1 = every image as candidate center; 10 = every 10th image 

# Old value
# SIGMAS      = np.geomspace(0.05, 1.0, 10)   # in RDM units (RDM runs ~0.17-1.8)

# New value lets try it 

# SIGMAS = np.geomspace(0.1, 2.5, 15)

# Best selected and it selects 3705
SIGMAS = np.geomspace(0.35, 2.0, 5)


# old GRID_BATCH  was 10 and now lets try 5
GRID_BATCH = 5
LS_BATCH   = 200
PRED_BATCH = 200

# True  = compute baseline + amplitude with a numerically stable regression (recommended:
#         prfmodel's LeastSquaresFitter returned amplitude ~ 0 for broad sigma)
# False = use prfmodel's LeastSquaresFitter, as in Practical 4
STABLE_LS = True


# --------------------------------------------------------------------------
# Encoder without the identity-matrix multiplication
# --------------------------------------------------------------------------
class IdentityCFEncoder(CFStimulusEncoder):
    """
    Same as prfmodel's CFStimulusEncoder, but skips 'response @ source_response'.

    Our source response is the identity matrix (image j shown in column j), so
    response @ identity == response. Returning the response directly gives exactly
    the same prediction without 10,000 x 10,000 multiplications per candidate.
    """

    def call(self, stimulus, response, parameters):
        return response


# --------------------------------------------------------------------------
# 1. Load data and apply the image mask
# --------------------------------------------------------------------------
def load_data():
    rdm_c = np.load(RDM_PATH, mmap_mode="r")
    mask = np.load(MASK_PATH).astype(bool)
    y_train = np.load(TRAIN_PATH, mmap_mode="r")
    y_test = np.load(TEST_PATH, mmap_mode="r")

    n_img = int((1 + np.sqrt(1 + 8 * rdm_c.size)) / 2)
    assert mask.size == n_img == y_train.shape[1] == y_test.shape[1], "image counts don't match"
    assert y_train.shape[0] == y_test.shape[0], "train/test have different numbers of vertices"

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
    
    print(f"originial rdm condensed: {rdm_c.shape}")
    print(f"Mask    : {mask.shape}")
    print(f"RDM     : {rdm.shape}")
    print(f"y_train : {y_train.shape}")
    print(f"y_test  : {y_test.shape}")

    r, c = 6, 6

    if mask.all():
        print("Mask is all True: no images removed")
        print("  mask           :", mask.shape, "Mask is all True:", int(mask.sum()))
    else:
        print(f"Mask removes {(~mask).sum()} images")

    print(f"\nRDM (first {r} images x first {c} images):")
    print(rdm[:r, :c])

    print(f"\ny_train (first {r} vertices x first {c} images):")
    print(y_train[:r, :c])

    print(f"\ny_test (first {r} vertices x first {c} images):")
    print(y_test[:r, :c])

    return rdm, y_train, y_test, vertex_idx


def stable_least_squares(rdm, y_train, grid_params, chunk=2000):
    """
    Baseline + amplitude per vertex, for the center and sigma found by the grid search.

    Uses exactly prfmodel's Gaussian (normalised by 2*pi*sigma^2), so the parameters work with
    GaussianCFModel for prediction. The regression uses centred values (cov / var), which stays
    stable when sigma is broad and the weights are almost constant.
    """
    params = pd.DataFrame(grid_params).copy()
    centers = params["center_index"].round().astype(int).to_numpy()
    sigmas = params["sigma"].to_numpy(dtype=np.float64)
    base = np.empty(len(params))
    amp = np.empty(len(params))
    for start in range(0, len(params), chunk):
        sl = slice(start, start + chunk)
        d = rdm[centers[sl]].astype(np.float64)
        s2 = sigmas[sl, None] ** 2
        w = np.exp(-(d * d) / (2.0 * s2)) / (2.0 * np.pi * s2)     # prfmodel's GaussianCFTuning
        y = y_train[sl].astype(np.float64)
        wm, ym = w.mean(1, keepdims=True), y.mean(1, keepdims=True)
        var = ((w - wm) ** 2).sum(1)
        cov = ((w - wm) * (y - ym)).sum(1)
        a = np.divide(cov, var, out=np.zeros_like(cov), where=var > 0)
        amp[sl] = a
        base[sl] = ym[:, 0] - a * wm[:, 0]
    params["baseline"] = base
    params["amplitude"] = amp
    return params


# 2. Fit (train only), predict, evaluate (test)
def fit_and_evaluate(rdm, y_train, y_test, label="real"):
    n_img = rdm.shape[0]
    # Original
    # source_response=np.eye(n_img, dtype=np.float32)
    # new
    # source_response=np.zeros((n_img, 1), dtype=np.float32),
    # Stimulus: RDM as "distance matrix", identity as "source response"
    stimulus = CFStimulus(
        distance_matrix=rdm,
        source_response=np.zeros((n_img, 1), dtype=np.float32),
    )

    # Gaussian CF model as in Practical 4, with the identity encoder (no identity multiplication)
    cf_model = GaussianCFModel(encoding_model=IdentityCFEncoder)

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

    # Least squares: baseline + amplitude per vertex (training betas only)
    if STABLE_LS:
        ls_params = stable_least_squares(rdm, y_train, grid_params)
    else:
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


# 4. Plots
RDM_PLOT_STEP = 1


def plot_rdm(rdm):
    n = rdm.shape[0]
    sub = rdm[::RDM_PLOT_STEP, ::RDM_PLOT_STEP]

    # all unique image pairs (upper triangle) as one flat list: n*(n-1)/2 distances
    off = squareform(rdm, checks=False)            # condensed form, no big index arrays
    n_pairs = off.size

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    # --- left: the RDM itself ---
    im = axes[0].imshow(sub, cmap="viridis",
                        vmin=np.percentile(off, 1), vmax=np.percentile(off, 99),
                        extent=(0, n, n, 0))       # axis runs 0 ... n, so 10000 is labelled
    axes[0].set_title(f"TO-1 RDM ({n:,} x {n:,} images)")
    axes[0].set_xlabel("image index"); axes[0].set_ylabel("image index")
    ticks = np.linspace(0, n, 6).astype(int)       # 0, 2000, ..., 10000
    axes[0].set_xticks(ticks); axes[0].set_yticks(ticks)
    fig.colorbar(im, ax=axes[0], label="correlation distance (1 - r)")

    # --- right: distribution of ALL pairwise distances ---
    axes[1].hist(off, bins=100, color="gray")
    med = np.median(off)
    axes[1].axvline(med, color="k", ls="--", lw=1, label=f"median = {med:.2f}")
    axes[1].set_title(f"Distribution of RDM distances\n(all {n_pairs:,} image pairs from {n:,} images)")
    axes[1].set_xlabel("correlation distance (1 - r) between two images")
    axes[1].set_ylabel("number of image pairs per bin")
    axes[1].legend(fontsize=8)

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

def plot_test_vs_pred_hist(y_test, pred, results, n_best=3):
    """Histograms of the TEST betas and the predicted betas for the best vertices."""
    r2_test = results["r2_test"].to_numpy()
    best = np.argsort(r2_test)[::-1][:n_best]

    fig, axes = plt.subplots(1, n_best, figsize=(5 * n_best, 4), squeeze=False)
    for col, i in enumerate(best):
        vtx = int(results["vertex"].iloc[i])
        ax = axes[0, col]
        lo, hi = np.percentile(np.r_[y_test[i], pred[i]], [0.5, 99.5])
        bins = np.linspace(lo, hi, 60)
        ax.hist(y_test[i], bins=bins, alpha=0.6, color="tab:blue", label="test betas")
        ax.hist(pred[i], bins=bins, alpha=0.6, color="tab:orange", label="predicted betas")
        ax.set_title(f"vertex {vtx} (test R2 = {r2_test[i]:.3f})")
        ax.set_xlabel("beta"); ax.set_ylabel("images")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "test_vs_pred_hist.png", dpi=150)


# Main
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rdm, y_train, y_test, vertex_idx = load_data()

    params, pred, r2_train, r2_test = fit_and_evaluate(rdm, y_train, y_test, label="real")

    results = params.copy() if isinstance(params, pd.DataFrame) else pd.DataFrame(params)
    results.insert(0, "vertex", vertex_idx)
    results["r2_train"] = r2_train
    results["r2_test"] = r2_test

    results.to_csv(OUT_DIR / "cf_results.csv", index=False)
    np.save(OUT_DIR / "pred.npy", pred.astype(np.float32))
    print(f"saved to {OUT_DIR}")
    print(results.describe()) 
    print(results.sort_values("r2_test", ascending=False).head(10))
    print(results["center_index"].value_counts().head())


    #  # --- show some predictions next to the real betas ---
    np.set_printoptions(precision=3, suppress=True)
    print("pred shape:", pred.shape)
    for v in range(3):                       # first 3 vertices
        print(f"\nvertex {vertex_idx[v]}")
        print("  predicted :", pred[v, :8])   # first 8 images
        print("  train     :", y_train[v, :8])
        print("  test      :", y_test[v, :8])

    # # --- plots (saved as PNG in OUT_DIR, and shown on screen) ---
    # plot_rdm(rdm)
    plot_prediction_fit(rdm, y_test, pred, results, n_best=3)
    plot_test_vs_pred_hist(y_test, pred, results, n_best=3)
    print(f"plots saved to {OUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()