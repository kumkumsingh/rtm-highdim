from pathlib import Path

import pandas as pd 


ROOT = Path(__file__).resolve().parent

OUT = "results/subj02_cf_TO-1/step1_sig5"
res = pd.read_csv(f"{OUT}/cf_results.csv")
corr= pd.read_csv(f"{OUT}/vertex_correlation.csv")

res = res[res["r2_train"] > 1e-6]        # leave out least-squares failures

print(f"train R² : min = {res['r2_train'].min():.3f}   max = {res['r2_train'].max():.3f}")
print(f"test R²  : min = {res['r2_test'].min():.3f}   max = {res['r2_test'].max():.3f}")
print(f"test r   : min = {corr['r_test'].min():.3f}   max = {corr['r_test'].max():.3f}")

