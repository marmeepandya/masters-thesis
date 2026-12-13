import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("../../result/03_generate_pdl_summaries_full/pdl_summaries_full.csv")
sims = df["similarity_to_real_goi_summary"].dropna()

fig, ax = plt.subplots(figsize=(6.4, 3.8))
ax.hist(sims, bins=60, color="#4C72B0", alpha=0.85)
ax.axvline(0.6, color="#DD8452", linestyle="--", linewidth=1.5, label="good-match threshold (0.6)")
ax.axvline(sims.mean(), color="black", linestyle="-", linewidth=1.2, label=f"mean = {sims.mean():.3f}")
ax.set_xlabel("Cosine similarity: generated summary vs. real GOI summary")
ax.set_ylabel("Number of companies")
ax.set_title(f"LLM-generated PDL summaries vs. real GOI summaries (n={len(sims):,})", fontsize=10)
ax.legend(frameon=False)
ax.grid(axis="y", linestyle="--", alpha=0.4)
fig.tight_layout()
fig.savefig("validation_similarity_distribution.png", dpi=200, bbox_inches="tight")
print(f"saved validation_similarity_distribution.png, n={len(sims)}, mean={sims.mean():.4f}, median={sims.median():.4f}")
print(f"pct above 0.6: {(sims > 0.6).mean()*100:.1f}%, pct below 0.3: {(sims < 0.3).mean()*100:.1f}%")
