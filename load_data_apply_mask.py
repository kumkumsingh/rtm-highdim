import numpy as np 
from pathlib import Path
from scipy.spatial.distance import squareform

ROOT = Path(__file__).resolve().parent

# ---- load ----
rdm_c   = np.load(ROOT / "rdm/subj02/subj02_TO-1_fullrdm_correlation_train.npy", mmap_mode="r")
mask    = np.load(ROOT / "betasMasks/subj02_betas_list_nativesurface_train_test_mask.npy")
y_train = np.load(ROOT / "betasMasks/subj02_betas_list_nativesurface_train.npy", mmap_mode="r")
y_test  = np.load(ROOT / "betasMasks/subj02_betas_list_nativesurface_test.npy",  mmap_mode="r")

print("BEFORE mask")
print("  rdm (condensed):", rdm_c.shape)
print("  mask           :", mask.shape, "Mask is all True:", int(mask.sum()))
print("  train          :", y_train.shape)   # (vertices, images)
print("  test           :", y_test.shape)

# ---- apply the image mask (columns of betas, rows+cols of RDM) ----
rdm = squareform(np.asarray(rdm_c, dtype=np.float32))        # (n_img, n_img)
if not mask.all():                                           # skip the copy if nothing to drop
    rdm     = rdm[np.ix_(mask, mask)]
    y_train = y_train[:, mask]
    y_test  = y_test[:, mask]

print("AFTER mask")
print("  rdm   :", rdm.shape)
print("  train :", y_train.shape)
print("  test  :", y_test.shape)