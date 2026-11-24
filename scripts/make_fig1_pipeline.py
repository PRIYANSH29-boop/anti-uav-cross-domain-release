"""Fig. 1 - cascade pipeline. Boxes are sized from measured text extents so nothing
overflows, and the per-stage cross-domain note sits inside its own box (no collisions).
Drawn at LNCS textwidth (12.2 cm = 4.8 in) so width=\textwidth applies no downscaling."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig5_pipeline.png"
W_IN, H_IN, DPI = 4.8, 1.24, 600
EDGE, FACE, PLAIN = "#222222", "#f2f2f2", "#ffffff"
GAP_IN, PAD_IN = 0.13, 0.085          # gap between boxes, horizontal padding inside a box

STAGES = [
    ("Input frame", "visible, daytime", None,               PLAIN),
    ("Detector",    "YOLO11s, 960 px",  "▼ mAP 0.97→0.52",  FACE),
    ("Verifier",    "ResNet-18, 128 px","▼ supp. ~100→25–33%", FACE),
    ("Classifier",  "EfficientNet-B0",  "✓ recall 90–97%",  FACE),
    ("Output",      "typed detection",  None,               PLAIN),
]

def build(fs_title, fs_sub):
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_IN); ax.set_ylim(0, H_IN); ax.axis("off")
    r = fig.canvas.get_renderer()
    widths = []
    for title, sub, note, _ in STAGES:
        w = 0
        for s, fs, bold in ((title, fs_title, True), (sub, fs_sub, False), (note, fs_sub, False)):
            if not s:
                continue
            t = ax.text(0, -5, s, fontsize=fs, fontweight="bold" if bold else "normal")
            w = max(w, t.get_window_extent(renderer=r).width / DPI)
            t.remove()
        widths.append(w + 2 * PAD_IN)
    return fig, ax, widths

fs_title, fs_sub = 7.8, 6.6
while True:
    fig, ax, widths = build(fs_title, fs_sub)
    total = sum(widths) + GAP_IN * (len(STAGES) - 1)
    if total <= W_IN - 0.04 or fs_sub < 5.2:
        break
    plt.close(fig); fs_title -= 0.2; fs_sub -= 0.2

x = (W_IN - (sum(widths) + GAP_IN * (len(STAGES) - 1))) / 2
box_h, y0 = 0.60, 0.50
centres = []
for (title, sub, note, face), w in zip(STAGES, widths):
    ax.add_patch(FancyBboxPatch((x, y0), w, box_h,
                 boxstyle="round,pad=0.012,rounding_size=0.05",
                 linewidth=1.0, edgecolor=EDGE, facecolor=face))
    cx = x + w / 2
    centres.append((cx, w))
    if note:
        ax.text(cx, y0 + box_h * 0.74, title, ha="center", va="center",
                fontsize=fs_title, fontweight="bold")
        ax.text(cx, y0 + box_h * 0.46, sub, ha="center", va="center",
                fontsize=fs_sub, color="#333333")
        ax.text(cx, y0 + box_h * 0.17, note, ha="center", va="center",
                fontsize=fs_sub, color="#000000")
    else:
        ax.text(cx, y0 + box_h * 0.66, title, ha="center", va="center",
                fontsize=fs_title, fontweight="bold")
        ax.text(cx, y0 + box_h * 0.30, sub, ha="center", va="center",
                fontsize=fs_sub, color="#333333")
    x += w + GAP_IN

for i in range(len(STAGES) - 1):
    x1 = centres[i][0] + centres[i][1] / 2
    x2 = centres[i + 1][0] - centres[i + 1][1] / 2
    ax.add_patch(FancyArrowPatch((x1, y0 + box_h / 2), (x2, y0 + box_h / 2),
                 arrowstyle="-|>", mutation_scale=8, linewidth=1.0, color=EDGE))

vx = centres[2][0]
ax.add_patch(FancyArrowPatch((vx, y0), (vx, 0.22), arrowstyle="-|>",
             mutation_scale=8, linewidth=1.0, color=EDGE))
ax.text(vx + 0.06, 0.14, "bird-like false positive rejected",
        fontsize=fs_sub, va="center", ha="left", color="#444444")

fig.savefig(OUT, bbox_inches=None, pad_inches=0)
print("wrote", OUT, "fonts", round(fs_title, 1), round(fs_sub, 1))
