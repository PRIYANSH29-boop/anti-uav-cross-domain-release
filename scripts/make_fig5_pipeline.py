"""Cascade pipeline figure (Fig. 5). Pure matplotlib, no torch. 300 dpi, column width."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "figures" / "fig5_pipeline.png"
fig, ax = plt.subplots(figsize=(7.0, 2.55), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 38); ax.axis("off")

EDGE="#222222"; FACE="#f2f2f2"; ACC="#d9d9d9"
def box(x,y,w,h,title,sub,face=FACE):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.4,rounding_size=1.6",
                 linewidth=1.2,edgecolor=EDGE,facecolor=face))
    ax.text(x+w/2,y+h*0.62,title,ha="center",va="center",fontsize=8.2,fontweight="bold")
    ax.text(x+w/2,y+h*0.26,sub,ha="center",va="center",fontsize=6.4,color="#333333")
def arrow(x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=11,
                 linewidth=1.2,color=EDGE))

y=20; h=11; w=20
box(1, y, 13, h, "Input frame", "visible, daytime", face="#ffffff")
box(18, y, w, h, "YOLO11s", "detect 'drone'\n(loc. candidates)")
box(41, y, w, h, "ResNet-18 ValCNN", "verify drone\nvs bird (128px)")
box(64, y, w, h, "EfficientNet-B0", "fixed- vs\nrotary-wing")
box(86, y, 13, h, "Output", "typed\ndetection", face="#ffffff")
for x1,x2 in [(14,18),(38,41),(61,64),(84,86)]:
    arrow(x1,y+h/2,x2,y+h/2)

# rejection branch from verifier
arrow(51, y, 51, 7)
ax.text(53, 5.5, "reject: bird-like false positive", fontsize=6.3, va="center", color="#444444")

# per-stage cross-domain behaviour annotations (the paper's spine)
notes=[(28,"▼ ~0.97→0.52 mAP"),(51,"▼ ~100→30% supp."),(74,"✓ 92–99% recall")]
for x,t in notes:
    ax.text(x, y+h+3.2, t, ha="center", fontsize=6.6, color="#000000")
ax.text(50, 1.2, "Annotations: in-distribution → cross-domain behaviour per stage",
        ha="center", fontsize=6.0, color="#666666", style="italic")

plt.tight_layout(pad=0.3)
fig.savefig(OUT, bbox_inches="tight"); print("wrote", OUT)
