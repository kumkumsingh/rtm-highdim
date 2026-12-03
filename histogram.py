# plot_hist_after.py  (run from ~/rtm-highdim after fit_predict.py has finished)
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SUBJ = "subj02"
OUT_DIR = ROOT / f"results/{SUBJ}_cf_TO-1"

results = pd.read_csv(OUT_DIR / "cf_results_2.csv")
pred = np.load(OUT_DIR / "pred_2.npy")

mask = np.load(ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_train_test_mask.npy").astype(bool)
y_test = np.load(ROOT / f"betasMasks/{SUBJ}_betas_list_nativesurface_test.npy", mmap_mode="r")
y_test = np.asarray(y_test[results["vertex"].to_numpy()][:, mask], dtype=np.float32)   # same rows/cols as pred

assert y_test.shape == pred.shape, (y_test.shape, pred.shape)

r2_test = results["r2_test"].to_numpy()
best = np.argsort(r2_test)[::-1][:3]

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, i in zip(axes, best):
    lo, hi = np.percentile(np.r_[y_test[i], pred[i]], [0.5, 99.5])
    bins = np.linspace(lo, hi, 60)
    n_img = y_test.shape[1]

    c_test, _ = np.histogram(y_test[i], bins=bins)
    c_pred, _ = np.histogram(pred[i], bins=bins)
    overlap = np.minimum(c_test, c_pred).sum()          # images in the shared area
    overlap_pct = 100 * overlap / n_img

    ax.hist(y_test[i], bins=bins, alpha=0.6, color="tab:blue",
            label=f"test betas (n = {n_img:,})")
    ax.hist(pred[i], bins=bins, alpha=0.6, color="tab:orange",
            label=f"predicted betas (n = {n_img:,})")
    ax.plot([], [], " ", label=f"overlap = {overlap:,} images ({overlap_pct:.1f}%)")   # text-only legend entry

    ax.set_title(f"vertex {int(results['vertex'].iloc[i])} (test R2 = {r2_test[i]:.3f})")
    ax.set_xlabel("beta value")
    ax.set_ylabel(f"number of images per bin\n(bin width = {bins[1] - bins[0]:.3f})")
    ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(OUT_DIR / "test_vs_pred_hist_2.png", dpi=150)
plt.show()