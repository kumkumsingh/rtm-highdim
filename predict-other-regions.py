import pandas as pd

res = pd.read_csv("results/subj02_cf_TO-1/cf_results_10.csv")
res["roi_id"] = row_labels[res["vertex"].to_numpy()]

roi_names = {1: "V1v", 2: "V1d", 3: "V2v", 4: "V2d", 5: "V3v", 6: "V3d",
             7: "hV4", 8: "VO1", 9: "VO2"}          # fill in from the ctab file
res["roi"] = res["roi_id"].map(roi_names)

summary = res.groupby("roi").agg(
    vertices=("r2_test", "size"),
    median_test_R2=("r2_test", "median"),
    mean_test_R2=("r2_test", "mean"),
    share_above_0_1=("r2_test", lambda x: (x > 0.1).mean()),
    median_sigma=("sigma", "median"),
).sort_values("median_test_R2", ascending=False)

print(summary)