import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from fit_predict import OUT_DIR,  MASK_PATH, TEST_PATH, plot_test_vs_pred_hist

def plot_from_results_fast():

    results = pd.read_csv(OUT_DIR / "cf_results_identity_matrix.csv")
    pred = np.load(OUT_DIR / "pred_identity_matrix.npy", mmap_mode="r")

    mask = np.load(MASK_PATH, mmap_mode="r")
    y_test = np.load(TEST_PATH, mmap_mode="r")

    y_test = np.asarray(y_test[results["vertex"].to_numpy()][:, mask], dtype=np.float32)

    print(f"check vertes result: {results['vertex'][:5]}")
    print(f"check vertes result to numpy: {results['vertex'][:5].to_numpy()}")
    plot_test_vs_pred_hist(y_test, pred, results, n_best=3)

    plt.show()

if __name__ == "__main__":
    plot_from_results_fast()