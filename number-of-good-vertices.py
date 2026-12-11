import pandas as pd

files = {
    "step 1, 5 σ":   "results/subj02_cf_TO-1/step1_sig5/cf_results.csv",
    "step 1, 10 σ":  "results/subj02_cf_TO-1/step1_sig10/cf_results.csv",
    "step 1, 15 σ":  "results/subj02_cf_TO-1/step1_sig15/cf_results.csv",
    "step 10, 5 σ":  "results/subj02_cf_TO-1/step10_sig5/cf_results.csv",
    "step 10, 10 σ": "results/subj02_cf_TO-1/step10_sig10/cf_results.csv",
}
GOOD = 0.05
FAIL = 1e-6

rows = []
for name, path in files.items():
    df = pd.read_csv(path, sep=None, engine="python")
    ok = df["r2_train"] > FAIL                 # least squares worked
    rows.append({
        "setting": name,
        "total vertices": len(df),
        "LS failures": (~ok).sum(),
        "good (R2 > 0.05)": ((df["r2_test"] > GOOD) & ok).sum(),
        "R2 > 0.1": ((df["r2_test"] > 0.1) & ok).sum(),
        "R2 > 0.2": ((df["r2_test"] > 0.2) & ok).sum(),
    })

print(pd.DataFrame(rows).to_string(index=False))