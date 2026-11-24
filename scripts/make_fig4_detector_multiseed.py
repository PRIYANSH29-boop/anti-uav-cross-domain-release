"""Fig. 4 - detector multi-seed. Values from outputs/detector_multiseed_summary.csv.
Drawn near final print size with non-overlapping labels."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "outputs" / "detector_multiseed_summary.csv"
rows = {r["metric"]: r for r in csv.DictReader(open(SRC))}
ind = rows["in_domain_mAP50"]; dut = rows["dut_zeroshot_mAP50"]
means = [float(ind["mean"]), float(dut["mean"])]
stds  = [float(ind["std"]),  float(dut["std"])]
seeds = ind["seeds"]

plt.rcParams.update({"font.size": 8})
fig, ax = plt.subplots(figsize=(3.6, 2.2), dpi=600)
x = [0, 1]
bars = ax.bar(x, means, yerr=stds, width=0.55,
              color=["#1f77b4", "#e8a33d"], edgecolor="black", linewidth=0.9,
              capsize=5, error_kw={"elinewidth": 1.1, "capthick": 1.1}, zorder=2)
for xi, m, s in zip(x, means, stds):
    ax.text(xi, m + s + 0.045, f"{m:.3f} ± {s:.3f}", ha="center", va="bottom",
            fontsize=8.5, fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels(["In-domain\n(original split)", "DUT\nzero-shot"], fontsize=8.5)
ax.set_ylabel("mAP@0.5", fontsize=9)
ax.set_ylim(0, 1.18)
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.tick_params(axis="y", labelsize=8)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
fig.savefig(str(Path(__file__).resolve().parents[1] / "figures" / "fig2_multiseed.png"), bbox_inches="tight", pad_inches=0.02)
print("wrote fig2_multiseed.png")
