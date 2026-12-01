import numpy as np
from scipy.spatial.distance import squareform

def inspect_npy(path):
    # mmap_mode="r" reads only what's needed, so it works on very large files
    try:
        a = np.load(path, mmap_mode="r")
    except ValueError:
        # object arrays (e.g. a saved Python list) need allow_pickle
        a = np.load(path, allow_pickle=True)

    print("file :", path)
    print("type :", type(a))
    print("dtype:", a.dtype)
    print("shape:", a.shape)
    # a = squareform(np.asarray(a, dtype=np.float32))
    # print('a shape', a.shape) 

    if a.dtype == object:
        print("items:", len(a))
        for i, x in enumerate(a[:5]):
            print(f"  [{i}] type={type(x).__name__}, shape={getattr(x, 'shape', None)}, dtype={getattr(x, 'dtype', None)}")
        return

    print("first values:", np.asarray(a.ravel()[:10]))
    if a.dtype == bool:
        print("True:", int(a.sum()), "False:", int((~a).sum()))
    elif np.issubdtype(a.dtype, np.number):
        sample = np.asarray(a.ravel()[:10_000_000])   # sample, to stay fast on huge files
        print("min / max :", np.nanmin(sample), np.nanmax(sample))
        print("mean      :", np.nanmean(sample))
        print("NaNs      :", int(np.isnan(sample).sum()) if a.dtype.kind == "f" else 0)

# inspect_npy("rdm/subj02/subj02_TO-1_fullrdm_correlation_train.npy")
# inspect_npy("betasMasks/subj02_betas_list_nativesurface_train_test_mask.npy")
# inspect_npy("betasMasks/subj02_betas_list_nativesurface_test.npy")
inspect_npy("betasMasks/subj02_betas_list_nativesurface_train.npy")