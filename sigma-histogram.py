# import pandas as pd
# import numpy as np
# import matplotlib.pyplot as plt
# from pathlib import Path

# ROOT = Path(__file__).resolve().parent
# OUT_DIR = ROOT / "results/subj02_cf_TO-1"
# R2_THRESHOLD = 0.1

# res = pd.read_csv(OUT_DIR / "cf_results_2.csv")

# res["s"] = res["sigma"].round(3)

# sigmas = np.sort(res["s"].unique())

# print(f"for sigma : {res["s"].sort_values()}")

# # All vertices : how many each vertices select each sigma value
# print(res["s"].value_counts().sort_index())

# good_vertices = res[res["r2_test"] > R2_THRESHOLD]

# print(good_vertices["s"].count())

# all_counts  = res["s"].value_counts().reindex(sigmas, fill_value=0)
# good_counts = good_vertices["s"].value_counts().reindex(sigmas, fill_value=0)

# print("sigma value counts (all vs good):")
# print(pd.DataFrame({"all vertices": all_counts, f"test R2 > {R2_THRESHOLD}": good_counts}))

# labels = [f"{s:.2f}" for s in sigmas]
# x = np.arange(len(sigmas))

# fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

# axes[0].bar(x, all_counts.values, color="gray")
# axes[0].set_title(f"All vertices (n = {len(res):,})")

# axes[1].bar(x, good_counts.values, color="tab:blue")
# axes[1].set_title(f"Well-predicted vertices: test R² > {R2_THRESHOLD} (n = {len(good_vertices):,})")

# for ax in axes:
#     ax.set_xticks(x)
#     ax.set_xticklabels(labels, rotation=45)
#     ax.set_xlabel("chosen sigma (RDM units)")
#     ax.set_ylabel("number of vertices")

# fig.suptitle("Which sigma values the vertices chose")
# fig.tight_layout()
# fig.savefig(OUT_DIR / "sigma_counts.png", dpi=150)
# plt.show()

# from pathlib import Path

# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd

# ROOT = Path(__file__).resolve().parent
# OUT_DIR = ROOT / "results/subj02_cf_TO-1"
# R2_THRESHOLD = 0.1

# res = pd.read_csv(OUT_DIR / "cf_results_2.csv")
# res["s"] = res["sigma"].round(3)

# good = res[res["r2_test"] > R2_THRESHOLD]

# # the same sigma values on both panels, in order
# sigmas = np.sort(res["s"].unique())
# all_counts  = res["s"].value_counts().reindex(sigmas, fill_value=0)
# good_counts = good["s"].value_counts().reindex(sigmas, fill_value=0)

# print("sigma value counts (all vs good):")
# print(pd.DataFrame({"all vertices": all_counts, f"test R2 > {R2_THRESHOLD}": good_counts}))

# labels = [f"{s:.2f}" for s in sigmas]
# x = np.arange(len(sigmas))

# fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

# axes[0].bar(x, all_counts.values, color="gray")
# axes[0].set_title(f"All vertices (n = {len(res):,})")

# axes[1].bar(x, good_counts.values, color="tab:blue")
# axes[1].set_title(f"Well-predicted vertices: test R² > {R2_THRESHOLD} (n = {len(good):,})")

# for ax in axes:
#     ax.set_xticks(x)
#     ax.set_xticklabels(labels, rotation=45)
#     ax.set_xlabel("chosen sigma (RDM units)")
#     ax.set_ylabel("number of vertices")

# fig.suptitle("Which sigma values the vertices chose")
# fig.tight_layout()
# fig.savefig(OUT_DIR / "sigma_counts.png", dpi=150)
# plt.show()

# check if this is possible to show as a value and add it in the value

# The tall σ = 2.50 bar on the left is made of vertices where the model found no tuning at all. It doesn't mean many vertices are broadly tuned. I checked all 9,811 vertices at σ = 2.5 in your step-2 results:

# 	Vertices at σ = 2.5	All other vertices
# median train R²	≈ 0.00000004	0.098
# train R² below 0.001	100%	1.4%
# median amplitude	≈ 0.0002	13.3
# test R² > 0.1	4 of 9,811	thousands

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results/subj02_cf_TO-1"
R2_THRESHOLD = 0.1

res = pd.read_csv(OUT_DIR / "cf_results_2.csv")
res["s"] = res["sigma"].round(3)

good = res[res["r2_test"] > R2_THRESHOLD]

# the same sigma values on both panels, in order
sigmas = np.sort(res["s"].unique())
all_counts  = res["s"].value_counts().reindex(sigmas, fill_value=0)
good_counts = good["s"].value_counts().reindex(sigmas, fill_value=0)

print("sigma value counts (all vs good):")
print(pd.DataFrame({"all vertices": all_counts, f"test R2 > {R2_THRESHOLD}": good_counts}))

labels = [f"{s:.2f}" for s in sigmas]
x = np.arange(len(sigmas))

# median test R2 of the vertices in each bar (NaN where a bar is empty)
all_med_r2  = res.groupby("s")["r2_test"].median().reindex(sigmas)
good_med_r2 = good.groupby("s")["r2_test"].median().reindex(sigmas)


def label_bars(ax, bars, med_r2):
    """Write the median test R2 above each non-empty bar."""
    texts = [f"{v:.3f}" if np.isfinite(v) else "" for v in med_r2.values]
    ax.bar_label(bars, labels=texts, padding=2, fontsize=7, rotation=90)
    ax.margins(y=0.15)                      # room above the tallest bar for its label


fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharex=True)

bars0 = axes[0].bar(x, all_counts.values, color="gray")
label_bars(axes[0], bars0, all_med_r2)
axes[0].set_title(f"All vertices (n = {len(res):,})")

bars1 = axes[1].bar(x, good_counts.values, color="tab:blue")
label_bars(axes[1], bars1, good_med_r2)
axes[1].set_title(f"Well-predicted vertices: test R² > {R2_THRESHOLD} (n = {len(good):,})")

fig.text(0.5, 0.01, "Number above each bar = median test R² of the vertices in that bar",
         ha="center", fontsize=9)

for ax in axes:
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45)
    ax.set_xlabel("chosen sigma (RDM units)")
    ax.set_ylabel("number of vertices")

fig.suptitle("Which sigma values the vertices chose")
fig.tight_layout(rect=(0, 0.04, 1, 1))     # leave space for the note at the bottom
fig.savefig(OUT_DIR / "sigma_counts.png", dpi=150)
plt.show()