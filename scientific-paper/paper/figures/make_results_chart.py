import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv("../../result/07_pdl_evaluation/pdl_eval_summary.csv")

metrics = ["precision", "recall", "ndcg"]
titles = ["Precision@k", "Recall@k", "NDCG@k"]
ks = [5, 10, 20]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=False)
width = 0.35
x = np.arange(len(ks))

for ax, metric, title in zip(axes, metrics, titles):
    bm25_vals = [df[(df.method == "bm25") & (df.k == k)][metric].values[0] for k in ks]
    minilm_vals = [df[(df.method == "minilm") & (df.k == k)][metric].values[0] for k in ks]
    ax.bar(x - width / 2, bm25_vals, width, label="BM25", color="#4C72B0")
    ax.bar(x + width / 2, minilm_vals, width, label="MiniLM (dense)", color="#DD8452")
    ax.set_xticks(x)
    ax.set_xticklabels([f"k={k}" for k in ks])
    ax.set_title(title)
    ax.set_ylim(0, 0.75)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

axes[0].set_ylabel("Score")
axes[0].legend(loc="upper left", frameon=False)
fig.suptitle("BM25 vs. MiniLM dense retrieval on the PDL open-dataset benchmark (24 queries, 907 pooled candidates)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig("results_bm25_vs_minilm.png", dpi=200, bbox_inches="tight")
print("saved results_bm25_vs_minilm.png")
