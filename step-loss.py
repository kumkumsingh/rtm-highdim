"""
Show how much test accuracy is lost when the center step goes from 1 to 10.

Compares two cf_results.csv files vertex by vertex:
  - reference : step 1
  - coarse    : step 10
Saves step_loss.png with 4 panels and prints a small summary.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---- settings: change the paths if your folders differ ----
REF_CSV    = "results/subj02_cf_TO-1/step1_sig5/cf_results.csv"   # step 1
COARSE_CSV = "results/subj02_cf_TO-1/step10_sig5/cf_results.csv"  # step 10
R2_COL     = "r2_test"     # test R2 column name in your CSV
TRAIN_COL  = "r2_train"    # train R2 column (to find least-squares failures)
CENTER_COL = "center_index"
GOOD       = 0.01          # "good" vertex = step-1 test R2 above this
FAIL       = 1e-6          # train R2 below this = least-squares failure

ref    = pd.read_csv(REF_CSV, sep=None, engine="python")
coarse = pd.read_csv(COARSE_CSV, sep=None, engine="python")
assert len(ref) == len(coarse), "files must have the same vertices in the same order"

r1  = ref[R2_COL].to_numpy()
r10 = coarse[R2_COL].to_numpy()

# leave out vertices where least squares failed in either run
ok = (ref[TRAIN_COL].to_numpy() > FAIL) & (coarse[TRAIN_COL].to_numpy() > FAIL)
good = ok & (r1 > GOOD)
loss = r1 - r10                     # positive = step 10 is worse

print(f"vertices compared (no LS failure): {ok.sum()}")
print(f"good vertices (step-1 R2 > {GOOD}): {good.sum()}")
print(f"mean loss on good vertices  : {loss[good].mean():.4f}")
print(f"median loss on good vertices: {np.median(loss[good]):.4f}")
print(f"95% loss on good vertices   : {np.percentile(loss[good], 95):.4f}")
print(f"good vertices where step 10 is worse: {(loss[good] > 0).mean()*100:.1f}%")

# top 10 vertices that lost the most
top = np.argsort(-np.where(good, loss, -np.inf))[:10]
print("\nvertices with the largest loss:")
print(pd.DataFrame({
    "vertex": top,
    "R2 step 1": r1[top].round(3),
    "R2 step 10": r10[top].round(3),
    "loss": loss[top].round(3),
    "center step 1": ref[CENTER_COL].to_numpy()[top],
    "center step 10": coarse[CENTER_COL].to_numpy()[top],
}).to_string(index=False))

# ---------------- plots ----------------
fig, ax = plt.subplots(2, 2, figsize=(12, 10))

# 1) step 1 vs step 10 test R2 per vertex
a = ax[0, 0]
a.scatter(r1[ok], r10[ok], s=3, alpha=0.3, color="tab:blue")
lim = [min(r1[ok].min(), r10[ok].min()), max(r1[ok].max(), r10[ok].max())]
a.plot(lim, lim, "k--", lw=1, label="no change")
a.set_xlabel("test R² – step 1")
a.set_ylabel("test R² – step 10")
a.set_title("Each dot = one vertex\n(below the line = step 10 is worse)")
a.legend()

# 2) histogram of the loss on good vertices
a = ax[0, 1]
a.hist(loss[good], bins=60, color="tab:red", alpha=0.8)
a.axvline(0, color="k", lw=1)
a.axvline(loss[good].mean(), color="tab:orange", ls="--",
          label=f"mean loss = {loss[good].mean():.4f}")
a.axvline(0.005, color="gray", ls=":", label="threshold 0.005")
a.set_xlabel("R² lost (step 1 − step 10)")
a.set_ylabel("number of good vertices")
a.set_title(f"Loss on good vertices (n = {good.sum()})")
a.legend()

# 3) mean loss by how well step 1 predicts the vertex
a = ax[1, 0]
bins = [0.05, 0.1, 0.15, 0.2, 0.25, 1.0]
labels = ["0.05–0.1", "0.1–0.15", "0.15–0.2", "0.2–0.25", "> 0.25"]
grp = pd.cut(r1[good], bins=bins, labels=labels)
m = pd.Series(loss[good]).groupby(grp, observed=False).mean()
n = pd.Series(loss[good]).groupby(grp, observed=False).size()
bars = a.bar(labels, m.values, color="tab:purple")
for b, k in zip(bars, n.values):
    a.text(b.get_x() + b.get_width()/2, b.get_height(), f"n={k}",
           ha="center", va="bottom", fontsize=9)
a.axhline(0.005, color="gray", ls=":", label="threshold 0.005")
a.set_xlabel("test R² with step 1")
a.set_ylabel("mean R² lost with step 10")
a.set_title("Loss is larger for the best-predicted vertices?")
a.legend()

# 4) how many vertices pass each R2 threshold
a = ax[1, 1]
thr = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3]
c1  = [(r1[ok] > t).sum() for t in thr]
c10 = [(r10[ok] > t).sum() for t in thr]
x = np.arange(len(thr))
a.bar(x - 0.2, c1, 0.4, label="step 1", color="tab:blue")
a.bar(x + 0.2, c10, 0.4, label="step 10", color="tab:red")
for i in range(len(thr)):
    drop = (c1[i] - c10[i]) / c1[i] * 100 if c1[i] else 0
    a.text(x[i], max(c1[i], c10[i]), f"−{drop:.0f}%", ha="center",
           va="bottom", fontsize=9)
a.set_xticks(x)
a.set_xticklabels([f"> {t}" for t in thr])
a.set_xlabel("test R² threshold")
a.set_ylabel("number of vertices")
a.set_title("Vertices above each threshold")
a.legend()

fig.suptitle("Accuracy lost when the center step goes from 1 to 10", fontsize=14)
fig.tight_layout()
fig.savefig("step_loss.png", dpi=150)
print("\nsaved step_loss.png")
plt.show()