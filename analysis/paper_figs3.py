"""Final-revision figures (Jake's Nov 30 comments): F_speed redrawn for readability, F_len with explicit keyframe-
baseline labels. Compute node only:
  ~/.venvs/slides/bin/python -I analysis/paper_figs3.py <numbers_out_dir> <fig_out_dir>
Reads fig_len.csv and fig_speed.csv written by analysis/paper_numbers.py (same values as paper_figs.py; only the
presentation changes). Writes <name>.pdf (vector, TrueType), <name>.png preview and <name>.csv (plotted values).
F_speed: two stacked panels with their own y ranges (VGGT* above, pi3 and the keyframe baseline below), one colour per
backbone/budget, only the configurations the text discusses, every point labelled directly (full grid: Table 3)."""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

IN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                     "lines.linewidth": 1.2, "lines.markersize": 4, "savefig.dpi": 300, "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, GREY, BLACK = "#0072B2", "#777777", "#000000"
PI3 = {"6": "#56B4A0", "10": "#009E73", "16": "#00563F"}
STYLE = {  # label, color, marker, linestyle
    "CUT3R": ("CUT3R", "#E69F00", "v", "-"),
    "TTT3R": ("TTT3R", "#D55E00", "^", "-"),
    "InfV 1.2M": ("InfiniteVGGT", "#CC79A7", "D", "-"),
    "B2 chunk": ("VGGT* chunked", BLUE, "o", "-"),
    "pi3 6 KQ": ("π³ K+Q 6 GiB", "#7FD1B9", "s", "-"),
    "pi3 10 KQ": ("π³ K+Q 10 GiB", "#009E73", "s", "-"),
    "kf15": ("KF baseline 15", "#999999", "x", "--"),
    "kf110": ("KF baseline 110", BLACK, "x", "--"),
}


def rows(name):
    with open(IN / name) as f:
        return list(csv.DictReader(f))


def save(fig, name, header, data):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)
    plt.close(fig)
    print("wrote", name)


def fixed_log(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


# ---------------- F_len: camera error vs N on matched scenes (labels only changed vs paper_figs.py)
L = rows("fig_len.csv")
NS = [300, 500, 1000, 2000]
nmatch = {int(r["N"]): r["n_scenes_matched"] for r in L if r["method"] == "CUT3R"}
fig, ax = plt.subplots(figsize=(3.25, 2.35))
data = []
for m in ["CUT3R", "TTT3R", "InfV 1.2M", "B2 chunk", "kf15", "kf110", "pi3 6 KQ", "pi3 10 KQ"]:
    pts = sorted((NS.index(int(r["N"])), float(r["ate_cm"]), r) for r in L if r["method"] == m)
    if not pts:
        print("MISSING", m)
        continue
    lab, c, mk, ls = STYLE[m]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c, marker=mk, label=lab, ms=3.5,
            mfc="none" if m.startswith("kf") else c)
    data += [[m, NS[p[0]], p[2]["n_scenes_matched"], f"{p[1]:.4f}"] for p in pts]
for m, lab, c in (("pi3 full", "π³ unchunked", "#009E73"), ("VGGT* full", "VGGT* unchunked", BLUE)):
    for r in L:
        if r["method"] == m:
            ax.plot([0], [float(r["ate_cm"])], "*", color=c, ms=8, mec="black", mew=0.4, label=lab, ls="none")
            data.append([m, 300, r["n_scenes_matched"], r["ate_cm"]])
ax.set_xticks(range(4))
ax.set_xticklabels([f"{n}\n(n={nmatch.get(n, '?')})" for n in NS])
ax.set_xlabel("sequence length N (frames)")
ax.set_ylabel("camera error ATE (cm, log)")
ax.set_yscale("log")
fixed_log(ax.yaxis, [3, 5, 10, 20, 50, 100])
ax.set_ylim(2.5, 150)
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), handlelength=1.6, columnspacing=0.8,
          labelspacing=0.25)
save(fig, "F_len", ["method", "N", "n_scenes", "ate_cm"], data)


# ---------------- F_speed: s/frame (RTX 6000) vs camera error (50 scenes, N=500)
# Layout (final): two panels with their own y ranges and a plain title each; inside the axes only the points, the
# "adding M" arrows and a few direct labels; the per-budget colours and speed-ups sit in a legend below the plot,
# so no text block competes with the data.
S = {r["method"]: (float(r["s_per_frame_rtx6000"]), float(r.get("ate_cm_g50") or r["ate_cm_grid10"]), r["timing_run"])
     for r in rows("fig_speed.csv")}
fig, (top, bot) = plt.subplots(2, 1, figsize=(3.25, 2.95), sharex=True, gridspec_kw={"height_ratios": [1, 2.2],
                                                                                     "hspace": 0.32})
data = []
LAB = 6.5  # point-label font size


def pt(ax, m, mk, c, lab=None, off=(5, 0), ha="left", hollow=False, ms=5.0):
    x, y, run = S[m]
    ax.plot(x, y, mk, color=c, ms=ms, mfc="white" if hollow else c, mec=c if hollow else "black",
            mew=0.9 if hollow else 0.3, ls="none", zorder=3)
    if lab:
        ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", ha=ha, va="center", fontsize=LAB, color=c)
    data.append([m, f"{x:.4f}", f"{y:.4f}", run])
    return x, y


def arrow(ax, a, b, c):
    (x0, y0), (x1, y1) = S[a][:2], S[b][:2]
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "-|>", "color": c, "lw": 0.8, "shrinkA": 4, "shrinkB": 4,
                            "mutation_scale": 6}, zorder=2)


# VGGT* panel (fixed 100-frame chunks, so one point per variant)
pt(top, "B2 chunk", "o", BLUE, "chunk only (≈ +K+Q)", (6, 0))
pt(top, "B2 MQ", "^", BLUE, "+M+Q", (-6, 0), "right", hollow=True)
pt(top, "B2 KM", "^", BLUE, "+K+M", (-6, 0), "right", hollow=True)
pt(top, "B2 KMp", "D", BLUE, "+K+M protected", (6, 6), ms=4.2)  # above-right: clear of the chunk-only dot
arrow(top, "B2 KM", "B2 KMp", BLUE)
top.set_ylim(9.1, 10.85)
top.yaxis.set_major_locator(FixedLocator([9.5, 10.5]))
top.set_title("VGGT*  (chunks of 100 frames)", loc="left", fontsize=7, color=BLUE, fontweight="bold", pad=2)

# pi3 panel: K+Q -> K+M+Q per budget (arrows), protected at 10 GiB, keyframe baseline
for b in ("6", "10", "16"):
    pt(bot, f"pi3 {b} KQ", "o", PI3[b])
    pt(bot, f"pi3 {b} KMQ", "^", PI3[b], hollow=True)
    arrow(bot, f"pi3 {b} KQ", f"pi3 {b} KMQ", PI3[b])
pt(bot, "pi3 10 KMQp", "D", PI3["10"], "+M protected", (-6, 0), "right", ms=4.2)
pt(bot, "kf110", "X", GREY, "KF baseline 110", (0, -8), "center", ms=5)
pt(bot, "kf260", "X", GREY, "KF baseline 260", (0, -8), "center", ms=5)
bot.set_ylim(4.15, 5.5)
bot.yaxis.set_major_locator(FixedLocator([4.5, 5.0, 5.5]))
bot.set_title("π³  (6, 10 and 16 GiB budgets)", loc="left", fontsize=7, color=PI3["10"], fontweight="bold", pad=2)

for ax in (top, bot):
    ax.set_xscale("log")
    ax.grid(color="#ececec", lw=0.5)
    ax.set_axisbelow(True)
fixed_log(bot.xaxis, [0.1, 0.2, 0.5, 1.0])
bot.set_xlim(0.04, 1.2)
bot.set_xlabel("seconds per frame (RTX 6000, N=500, log scale)")
fig.text(0.0, 0.5, "camera error ATE (cm)", rotation=90, va="center", ha="left", fontsize=8)

h1 = [plt.Line2D([], [], color="#444444", marker="o", ls="none", ms=4.5, mec="black", mew=0.3,
                 label="no merging (π³: K+Q)"),
      plt.Line2D([], [], color="#444444", marker="^", ls="none", ms=5, mfc="white", mew=0.9,
                 label="with merging (π³: K+M+Q)"),
      plt.Line2D([], [], color="#444444", marker="D", ls="none", ms=4.2, mec="black", mew=0.3,
                 label="protected merging"),
      plt.Line2D([], [], color=GREY, marker="X", ls="none", ms=5, label="KF baseline (n keyframes)")]
sp = {b: S[f"pi3 {b} KQ"][0] / S[f"pi3 {b} KMQ"][0] for b in ("6", "10", "16")}
h2 = [plt.Line2D([], [], color=PI3[b], marker="o", ls="-", lw=0.8, ms=4, mec="black", mew=0.3,
                 label=f"{b} GiB: {sp[b]:.1f}×") for b in ("6", "10", "16")]
# legends centred under the plotting area and narrower than the column, so nothing is clipped
l1 = bot.legend(handles=h1, ncol=2, frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.27),
                labelspacing=0.3, columnspacing=1.0, handletextpad=0.3)
bot.add_artist(l1)
bot.legend(handles=h2, ncol=3, frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.53),
           columnspacing=1.0, handletextpad=0.4, handlelength=1.4, title="π³ budget: speed-up from adding M (arrows)",
           title_fontsize=6.5)
fig.subplots_adjust(left=0.14)
save(fig, "F_speed", ["method", "s_per_frame_rtx6000", "ate_cm_50scenes", "timing_run"], data)
for b in ("6", "10", "16"):
    print(f"speed-up from M at {b} GiB: {sp[b]:.2f}x")
