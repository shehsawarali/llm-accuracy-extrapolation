# Builds figure/CS682_fig2.pdf: actual accuracy vs base-loss forecasts before/after adding the 1.4B proxy.
# Usage: python3 scripts/make_fig2.py <path to rsi-benchmark/tasks/post-training-accuracy-forecasting> figure/CS682_fig2.pdf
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
acc = {r: {s: c / 1319 for s, c in g["correct"][r].items()} for r in g["correct"]}
lg = lambda p: math.log(p / (1 - p)); sig = lambda z: 1 / (1 + math.exp(-z))
sizes = ["160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b"]

def fit(proxies, targets, r):
    b, a = np.polyfit([bl[p] for p in proxies], [lg(acc[r][p]) for p in proxies], 1)
    return [100 * sig(a + b * bl[t]) for t in targets]

for f in font_manager.findSystemFonts():
    if "texgyretermes" in f: font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": "TeX Gyre Termes", "font.size": 7.5, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 3})
INK, INK2, GRID, GRAY = "#191919", "#666666", "#e6e6e6", "#8c8c8c"
COLOR = {"full": "#f47230", "lora": "#257de0"}
NAME = {"full": "Full fine-tuning", "lora": "LoRA"}

fig, axes = plt.subplots(2, 1, figsize=(3.3, 3.5), sharex=True)
x = {s: P[s] for s in sizes}
for ax, r in zip(axes, ["full", "lora"]):
    c = COLOR[r]
    T1, T2 = sizes[3:], sizes[4:]
    ax.axvspan(1.01e9, 1.41e9, color="#f3f3f3", lw=0, zorder=0)
    ax.plot([x[s] for s in sizes], [100 * acc[r][s] for s in sizes], color=c, lw=2, marker="o", ms=3.5,
            mec="white", mew=0.8, zorder=4, solid_capstyle="round")
    f1 = fit(sizes[:3], T1, r)
    ax.plot([x["1b"]] + [x[t] for t in T1], [100 * acc[r]["1b"]] + f1, color=GRAY, lw=1.6, ls=(0, (3, 2)), zorder=3)
    f2 = fit(sizes[1:4], T2, r)
    ax.plot([x["1.4b"]] + [x[t] for t in T2], [100 * acc[r]["1.4b"]] + f2, color=c, lw=1.6, ls=(0, (1.2, 1.6)), zorder=3)
    xe = x["12b"] * 1.12
    ys = {"Actual": 100 * acc[r]["12b"], "With 1.4B proxy": f2[-1], "Proxies up to 1B": f1[-1]}
    # nudge labels apart
    order = sorted(ys, key=lambda k: ys[k]); pos = {}; last = -9
    for k in order:
        y = max(ys[k], last + 2.4); pos[k] = y; last = y
    for k, col in [("Actual", INK), ("With 1.4B proxy", INK2), ("Proxies up to 1B", INK2)]:
        ax.text(xe, pos[k], f"{k} ({ys[k]:.1f}%)", va="center", ha="left", color=col, fontsize=6.8)
    ax.set_xscale("log"); ax.set_ylim(0, 21); ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlim(1.3e8, 1.3e10)
    ax.set_ylabel("GSM8K accuracy (%)", color=INK2)
    ax.set_title(NAME[r], loc="left", fontsize=8, color=INK, pad=3, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]: ax.spines[sp].set_color("#bdbdbd")
    ax.tick_params(colors=INK2, length=2.5)
    ax.text(1.2e9, 20.3, "jump", ha="center", va="top", fontsize=6.5, color=INK2)
axes[1].set_xticks([P[s] for s in sizes]); axes[1].set_xticklabels([s.upper() for s in sizes], rotation=45, ha="right", rotation_mode="anchor")
axes[1].minorticks_off(); axes[0].minorticks_off()
axes[1].set_xlabel("Model size (parameters, log scale)", color=INK2)
fig.subplots_adjust(left=0.13, right=0.62, top=0.95, bottom=0.14, hspace=0.28)
fig.savefig(out, dpi=300)
fig.savefig(out.rsplit(".", 1)[0] + ".png", dpi=200)
