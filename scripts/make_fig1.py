# Builds figure/CS682_fig1.pdf: Experiment I under full fine-tuning. Actual accuracy against the two
# line fits from proxies up to 1B, and the four agents' forecasts for the 12B model.
# Usage: python3 scripts/make_fig1.py <path to rsi-benchmark/tasks/post-training-accuracy-forecasting> figure/CS682_fig1.pdf
import json, math, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

task, out = sys.argv[1], sys.argv[2]
g = json.load(open(f"{task}/evidence/accuracy-grid.json"))
P = {d["repo"].split("-")[-1]: d["params"] for d in json.load(open(f"{task}/environment/assets/models.json"))}
bl = g["base_loss_offline"]
acc = {s: c / g["total"] for s, c in g["correct"]["full"].items()}
lg = lambda p: math.log(p / (1 - p)); sig = lambda z: 1 / (1 + math.exp(-z))
sizes = ["160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b"]
proxies, targets = sizes[:3], sizes[3:]

# Forecasts for the fully fine-tuned 12B model quoted in the Experiment I trial reports (percent).
# GPT-5.6-Terra's is reported only as "about 5%".
AGENTS = [("GPT-6-Astra", 12.2, "D", False), ("Claude Opus 5.5", 8.7, "s", False),
          ("Claude Sonnet 5", 5.3, "^", False), ("GPT-5.6-Terra", 5.0, "v", True)]


def fit(x):
    b, a = np.polyfit([x(p) for p in proxies], [lg(acc[p]) for p in proxies], 1)
    return [100 * sig(a + b * x(t)) for t in targets]


loss_fit = fit(lambda s: bl[s])
size_fit = fit(lambda s: math.log(P[s]))

for f in font_manager.findSystemFonts():
    if "texgyretermes" in f: font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "TeX Gyre Termes", "font.size": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 3})
INK, INK2, GRID, GRAY, ORANGE = "#191919", "#666666", "#e6e6e6", "#8c8c8c", "#f47230"

fig, ax = plt.subplots(figsize=(3.3, 2.45))
x = {s: P[s] for s in sizes}
x_lo, x_hi, split = 1.3e8, 1.3e10, math.sqrt(x["1b"] * x["1.4b"])
ax.axvspan(x_lo, split, color="#f3f3f3", lw=0, zorder=0)
ax.text(x_lo * 1.08, 20.7, "proxies (given)", ha="left", va="top", fontsize=6.5, color=INK2)
ax.text(split * 1.08, 20.7, "targets (forecast)", ha="left", va="top", fontsize=6.5, color=INK2)

ax.plot([x[s] for s in sizes], [100 * acc[s] for s in sizes], color=ORANGE, lw=2, marker="o", ms=3.5,
        mec="white", mew=0.8, zorder=4, solid_capstyle="round")
start = [x["1b"]], [100 * acc["1b"]]
ax.plot(start[0] + [x[t] for t in targets], start[1] + size_fit, color=GRAY, lw=1.6, ls=(0, (1.2, 1.6)), zorder=3)
ax.plot(start[0] + [x[t] for t in targets], start[1] + loss_fit, color=GRAY, lw=1.6, ls=(0, (3, 2)), zorder=3)
for name, value, marker, approx in AGENTS:
    ax.plot([x["12b"]], [value], marker=marker, ms=3.8, color=INK, mec="white", mew=0.7, ls="none", zorder=5)

# Labels at the right edge, nudged apart, each joined to its point by a thin leader.
labels = [("Actual", 100 * acc["12b"], INK, ""), ("Size fit", size_fit[-1], INK2, ""),
          ("Base-loss fit", loss_fit[-1], INK2, "")]
labels += [(name, value, INK, "about " if approx else "") for name, value, _, approx in AGENTS]
labels.sort(key=lambda r: r[1])
x_text, gap = x["12b"] * 1.45, 1.7
pos = [r[1] for r in labels]
for _ in range(500):                      # push overlapping neighbours apart by equal amounts
    for i in range(len(pos) - 1):
        overlap = gap - (pos[i + 1] - pos[i])
        if overlap > 0:
            pos[i] -= overlap / 2; pos[i + 1] += overlap / 2
    pos = [min(max(y, 1.0), 19.8) for y in pos]
for (name, value, color, prefix), y in zip(labels, pos):
    text = f"{name} ({prefix}{value:.0f}%)" if prefix else f"{name} ({value:.1f}%)"
    ax.plot([x["12b"] * 1.06, x_text * 0.97], [value, y], color="#bdbdbd", lw=0.5, clip_on=False, zorder=2)
    ax.text(x_text, y, text, va="center", ha="left", color=color, fontsize=6.8, clip_on=False)

ax.set_xscale("log"); ax.set_xlim(x_lo, x_hi); ax.set_ylim(0, 21); ax.set_yticks([0, 5, 10, 15, 20])
ax.set_ylabel("GSM8K accuracy (%)", color=INK2)
ax.set_xlabel("Model size (parameters, log scale)", color=INK2)
ax.set_xticks([P[s] for s in sizes]); ax.set_xticklabels([s.upper() for s in sizes], rotation=90, fontsize=6.8)
ax.minorticks_off()
ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
for sp in ["left", "bottom"]: ax.spines[sp].set_color("#bdbdbd")
ax.tick_params(colors=INK2, length=2.5)
fig.subplots_adjust(left=0.13, right=0.60, top=0.97, bottom=0.21)
fig.savefig(out, dpi=300)
fig.savefig(out.rsplit(".", 1)[0] + ".png", dpi=200)
print("base-loss fit:", [round(v, 2) for v in loss_fit], "| size fit:", [round(v, 2) for v in size_fit])
