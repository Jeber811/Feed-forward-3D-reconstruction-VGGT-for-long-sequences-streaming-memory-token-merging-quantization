"""Paper figures (R3) from the CSVs written by analysis/paper_numbers.py. Compute node only:
  ~/.venvs/slides/bin/python -I analysis/paper_figs.py <numbers_out_dir> <fig_out_dir>
Writes <name>.pdf (vector, TrueType fonts), <name>.png (preview) and <name>.csv (exact plotted values) per figure.
CVPR two-column: single column 3.25 in, full width 6.9 in; fonts 7-9 pt at final size; no in-figure titles.
Colors (Okabe-Ito, color-blind safe; same in every figure): VGGT* = blue, pi3 = green (darker = bigger budget),
streaming = orange (CUT3R) / vermillion (TTT3R) / purple (InfiniteVGGT), keyframe baseline = grey / black."""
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
STYLE = {  # label, color, marker, linestyle
    "CUT3R": ("CUT3R (stream)", "#E69F00", "v", "-"),
    "TTT3R": ("TTT3R (stream)", "#D55E00", "^", "-"),
    "InfV 1.2M": ("InfiniteVGGT 1.2M", "#CC79A7", "D", "-"),
    "B2 chunk": ("VGGT* chunk", "#0072B2", "o", "-"),
    "pi3 6 KQ": ("π³ K+Q 6 GiB", "#7FD1B9", "s", "-"),
    "pi3 10 KQ": ("π³ K+Q 10 GiB", "#009E73", "s", "-"),
    "pi3 16 KQ": ("π³ K+Q 16 GiB", "#00563F", "s", "-"),
    "kf15": ("keyframes 15", "#999999", "x", "--"),
    "kf110": ("keyframes 110", "#000000", "x", "--"),
    "kf260": ("keyframes 260", "#555555", "+", "--"),
}
PI3_SHADE = {"6": "#7FD1B9", "10": "#009E73", "16": "#00563F"}
VAR_MARK = {"none": "o", "K": "s", "Q": "^", "KQ": "D", "M": "v", "KM": "<", "MQ": ">", "KMQ": "*"}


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


def log_y(ax, ticks):
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


# ---------------- F-len: ATE-cc vs N on matched scenes
L = rows("fig_len.csv")
NS = [300, 500, 1000, 2000]
nmatch = {int(r["N"]): r["n_scenes_matched"] for r in L if r["method"] == "CUT3R"}
fig, ax = plt.subplots(figsize=(3.25, 2.35))
data = []
for m in ["CUT3R", "TTT3R", "InfV 1.2M", "B2 chunk", "kf15", "kf110", "pi3 6 KQ", "pi3 10 KQ"]:
    pts = sorted((NS.index(int(r["N"])), float(r["ate_cm"]), r) for r in L if r["method"] == m)
    if not pts:
        continue
    lab, c, mk, ls = STYLE[m]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c, marker=mk, label=lab, ms=3.5,
            mfc="none" if m.startswith("kf") else c)
    data += [[m, NS[p[0]], p[2]["n_scenes_matched"], f"{p[1]:.4f}"] for p in pts]
for m, lab, c in (("pi3 full", "π³ unchunked", "#009E73"), ("VGGT* full", "VGGT* unchunked", "#0072B2")):
    for r in L:
        if r["method"] == m:
            ax.plot([0], [float(r["ate_cm"])], "*", color=c, ms=8, mec="black", mew=0.4, label=lab, ls="none")
            data.append([m, 300, r["n_scenes_matched"], r["ate_cm"]])
ax.set_xticks(range(4))
ax.set_xticklabels([f"{n}\n(n={nmatch.get(n, '?')})" for n in NS])
ax.set_xlabel("sequence length N (frames)")
ax.set_ylabel("ATE-cc (cm, log)")
log_y(ax, [3, 5, 10, 20, 50, 100])
ax.legend(ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), handlelength=1.6, columnspacing=0.8,
          labelspacing=0.25)
ax.set_ylim(2.5, 150)
save(fig, "F_len", ["method", "N", "n_scenes", "ate_cm"], data)

# ---------------- F-drift: |drift| vs N
D = rows("fig_drift.csv")
fig, ax = plt.subplots(figsize=(3.25, 2.2))
data = []
for m in ["CUT3R", "TTT3R", "InfV 1.2M", "B2 chunk", "kf15", "kf110", "kf260", "pi3 6 KQ", "pi3 10 KQ", "pi3 16 KQ"]:
    pts = sorted((NS.index(int(r["N"])), float(r["abs_drift_mean_cm"]), r) for r in D if r["method"] == m)
    if not pts:
        continue
    lab, c, mk, ls = STYLE[m]
    ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, color=c, marker=mk, label=lab, ms=3.5,
            mfc="none" if m.startswith("kf") else c)
    data += [[m, NS[p[0]], p[2]["n_scenes"], p[2]["abs_drift_mean_cm"], p[2]["abs_drift_median_cm"], p[2]["note"]]
             for p in pts]
ax.set_xticks(range(4))
ax.set_xticklabels([str(n) for n in NS])
ax.set_xlabel("sequence length N (frames)")
ax.set_ylabel("mean |drift| (cm, log)")
log_y(ax, [0.5, 1, 2, 5, 10, 20, 50])
ax.legend(ncol=3, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), labelspacing=0.25,
          columnspacing=0.8, handlelength=1.6)
save(fig, "F_drift", ["method", "N", "n_scenes", "abs_drift_mean_cm", "abs_drift_median_cm", "note"], data)

# ---------------- F-speed: s/frame (RTX 6000) vs ATE-cc (50 scenes, N=500; grid10 only if a 50-scene value is missing)
S = rows("fig_speed.csv")
for r in S:
    r["ate_cm_grid10"] = r.get("ate_cm_g50") or r["ate_cm_grid10"]
fig, ax = plt.subplots(figsize=(3.25, 2.4))
data = []
pi3 = {(r["budget_gib"], r["variant"]): r for r in S if r["method"].startswith("pi3") and r["variant"] in VAR_MARK}
for (b, v), r in pi3.items():
    ax.plot(float(r["s_per_frame_rtx6000"]), float(r["ate_cm_grid10"]), VAR_MARK[v], color=PI3_SHADE[b], ms=4.5,
            mec="black", mew=0.3, ls="none")
    data.append([r["method"], r["s_per_frame_rtx6000"], r["ate_cm_grid10"], r["timing_run"]])
for b in ("6", "10", "16"):
    a, z = pi3.get((b, "KQ")), pi3.get((b, "KMQ"))
    if a and z:
        x0, y0, x1, y1 = (float(a["s_per_frame_rtx6000"]), float(a["ate_cm_grid10"]), float(z["s_per_frame_rtx6000"]),
                          float(z["ate_cm_grid10"]))
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops={"arrowstyle": "->", "color": PI3_SHADE[b], "lw": 0.9, "shrinkA": 3, "shrinkB": 3})
        ax.text((x0 * x1) ** 0.5, (y0 + y1) / 2 + 0.12, f"{x0 / x1:.1f}×", color=PI3_SHADE[b], fontsize=7, ha="center")
for r in S:
    if r["method"].startswith("pi3") and r["variant"] in VAR_MARK:
        continue
    m = r["method"]
    c, mk = (("#0072B2", {"B2 chunk": "o", "B2 KQ": "D", "B2 MQ": ">", "B2 KM": "<", "B2 KMp": "P"}[m])
             if m.startswith("B2") else (PI3_SHADE["10"], "P") if m == "pi3 10 KMQp" else (STYLE[m][1], "X"))
    ax.plot(float(r["s_per_frame_rtx6000"]), float(r["ate_cm_grid10"]), mk, color=c, ms=4.5, mec="black", mew=0.3)
    lab = {"B2 chunk": "VGGT* chunk, K+Q", "B2 KQ": None, "B2 MQ": "VGGT* M+Q", "B2 KM": "VGGT* K+M",
           "B2 KMp": "VGGT* K+M prot.", "pi3 10 KMQp": "prot.", "kf110": "kf 110", "kf260": "kf 260"}.get(m, m)
    dx, dy, ha = {"B2 chunk": (0, -10, "center"), "B2 MQ": (-5, -3, "right"), "B2 KMp": (0, 5, "left"),
                  "pi3 10 KMQp": (0, -10, "center"), "kf260": (0, -10, "center")}.get(m, (4, -2, "left"))
    if lab:
        ax.annotate(lab, (float(r["s_per_frame_rtx6000"]), float(r["ate_cm_grid10"])), xytext=(dx, dy), ha=ha,
                    textcoords="offset points", fontsize=7, color=c)
    data.append([m, r["s_per_frame_rtx6000"], r["ate_cm_grid10"], r["timing_run"]])
ax.set_xscale("log")
ax.set_xlabel("s/frame (RTX 6000, N=500, log)")
ax.set_ylabel("ATE-cc (cm), 50 scenes")
ax.set_xlim(0.055, 1.1)
ax.set_ylim(3.8, None)
h = [plt.Line2D([], [], color=PI3_SHADE[b], marker="s", ls="none", label=f"π³ {b} GiB") for b in ("6", "10", "16")]
h += [plt.Line2D([], [], color="grey", marker=VAR_MARK[v], ls="none", label=v.replace("KMQ", "K+M+Q").replace("KQ", "K+Q")
                 .replace("KM", "K+M").replace("MQ", "M+Q")) for v in VAR_MARK]
ax.legend(handles=h, ncol=4, frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2),
          labelspacing=0.25, columnspacing=0.8, handletextpad=0.3)
save(fig, "F_speed", ["method", "s_per_frame_rtx6000", "ate_cm_50scenes", "timing_run"], data)
