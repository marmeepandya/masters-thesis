import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(8.5, 5.6))
ax.set_xlim(0, 8.5)
ax.set_ylim(0, 5.6)
ax.axis("off")


def box(cx, cy, w, h, text, color, edgecolor, fontsize=7.6):
    ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 linewidth=1.3, edgecolor=edgecolor, facecolor=color))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fontsize)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.1, color="black"))


center = (4.25, 2.9)
box(*center, 2.6, 1.1,
    "Silver Relevance Labels\nqwen2.5:14b judge, 907 candidates\n0:134 (14.8%)  1:353 (38.9%)  2:420 (46.3%)",
    "#dae8fc", "#6c8ebf", fontsize=8)

box(1.55, 4.75, 2.7, 1.5,
    "1. Manual Pilot Review\nHuman re-read 118 labels + reasons.\nCaught a systematic error (billing/\naggregator firms over-labeled),\nprompt fixed, fix confirmed on re-run",
    "#d5e8d4", "#82b366")

box(6.95, 4.75, 2.7, 1.5,
    "2. Cross-Judge Check\nllama3.1:8b vs. qwen2.5:14b\non the same 118 candidates.\nkappa=0.334, but 43/47 disagreements\ntrace to llama under-applying the\nrubric, not qwen self-preference bias",
    "#ffe6cc", "#d79b00")

box(4.25, 0.85, 2.9, 1.3,
    "3. Blind Human Self-Label\nMarmee labels n=144, blind to the\nsilver label, independently.\nkappa=0.721 (3-class), 0.816 (binary)\nboth above the thesis's own\nself-label precedent (0.603)",
    "#e1d5e7", "#9673a6")

arrow(1.55 + 0.3, 4.75 - 0.75 + 0.1, center[0] - 0.9, center[1] + 0.5)
arrow(6.95 - 0.3, 4.75 - 0.75 + 0.1, center[0] + 0.9, center[1] + 0.5)
arrow(4.25, 0.85 + 0.65, center[0], center[1] - 0.55)

fig.tight_layout()
fig.savefig("validation_triangulation.png", dpi=200, bbox_inches="tight")
print("saved validation_triangulation.png")
