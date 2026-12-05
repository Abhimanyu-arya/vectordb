"""Plot recall@10 vs QPS from bench_sift CSV output.
Usage: python plot_results.py results.csv [dataset] [out.png]
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt

csv = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
df = pd.read_csv(csv)
ds = sys.argv[2] if len(sys.argv) > 2 else df["dataset"].iloc[0]
png = sys.argv[3] if len(sys.argv) > 3 else f"recall_vs_qps_{ds}.png"
df = df[df["dataset"] == ds]

fig, ax = plt.subplots(figsize=(7, 5))
h = df[df["index"] == "hnsw"]
for (M, efc), g in h.groupby(["M", "ef_construction"]):
    g = g.sort_values("ef")
    ax.plot(g["recall10"], g["qps"], marker="o", label=f"M={M}, efC={efc}")
# Exact search has no tuning knob, so it is a single measured point, not a curve.
e = df[df["index"] == "exact"]
if len(e):
    row = e.iloc[-1]
    ax.plot(row["recall10"], row["qps"], marker="*", color="k", markersize=14,
            ls="none", label=f"exact search ({row['qps']:.0f} q/s)")
ax.set_yscale("log")
ax.set_xlabel("recall@10")
ax.set_ylabel("queries / second (1 thread)")
ax.set_title(f"HNSW on {ds}")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(png, dpi=150)
print("wrote", png)