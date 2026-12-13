import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(10, 5.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 5.6)
ax.axis("off")

BOX_W, BOX_H = 1.9, 0.95


def box(x, y, text, color, edgecolor):
    ax.add_patch(FancyBboxPatch((x, y), BOX_W, BOX_H, boxstyle="round,pad=0.02,rounding_size=0.08",
                                 linewidth=1.3, edgecolor=edgecolor, facecolor=color))
    ax.text(x + BOX_W / 2, y + BOX_H / 2, text, ha="center", va="center", fontsize=7.3, wrap=True)


def arrow(x1, y1, x2, y2, style="-", color="black"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                  linewidth=1.1, color=color, linestyle=style))


grey, grey_e = "#f5f5f5", "#666666"
blue, blue_e = "#dae8fc", "#6c8ebf"
green, green_e = "#d5e8d4", "#82b366"
orange, orange_e = "#ffe6cc", "#d79b00"

y_top = 4.3
box(0.1, y_top, "PDL Free Company\nDataset\n23.1M domains", grey, grey_e)
box(2.3, y_top, "Phase 1\nDataset comparison\n40.4% overlap w/ GOI\n-> 121,300 companies", blue, blue_e)
box(4.5, y_top, "Phase 2\nPilot generation\nn=400, mean sim 0.809", blue, blue_e)
box(6.7, y_top, "Phase 3\nFull generation\nn=121,300, mean sim 0.816\n88.7% > 0.6 threshold", blue, blue_e)

y_bot = 2.2
box(0.1, y_bot, "Phase 4a\nQuery set\n24 queries", green, green_e)
box(2.3, y_bot, "Phase 4b\nPooling\nBM25 + MiniLM\n907 candidates", green, green_e)
box(4.5, y_bot, "Phase 4c\nLLM judging\nqwen2.5:14b\nsilver labels 0/1/2", green, green_e)
box(6.7, y_bot, "Phase 4d\nEvaluation\nPrecision/Recall/NDCG\nBM25 vs. MiniLM", green, green_e)

y_val = 0.1
box(4.5, y_val, "Validation:\ncross-judge check\nkappa=0.334 (explained)", orange, orange_e)
box(6.7, y_val, "Validation:\nhuman blind label\nkappa=0.721 / 0.816", orange, orange_e)

for x in [0.1, 2.3, 4.5]:
    arrow(x + BOX_W, y_top + BOX_H / 2, x + 2.2, y_top + BOX_H / 2)
arrow(6.7 + BOX_W / 2, y_top, 0.1 + BOX_W / 2, y_bot + BOX_H)
for x in [0.1, 2.3, 4.5]:
    arrow(x + BOX_W, y_bot + BOX_H / 2, x + 2.2, y_bot + BOX_H / 2)
arrow(4.5 + BOX_W / 2, y_val + BOX_H, 4.5 + BOX_W / 2, y_bot, style="--", color="#d79b00")
arrow(6.7 + BOX_W / 2, y_val + BOX_H, 6.7 + BOX_W / 2, y_bot, style="--", color="#d79b00")

fig.tight_layout()
fig.savefig("pipeline_overview.png", dpi=200, bbox_inches="tight")
print("saved pipeline_overview.png")
