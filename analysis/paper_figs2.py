"""Paper figures F_scenes (per-scene spread, 50 scenes) and F_traj (scene0071_00 camera paths). Compute node only:
  ~/.venvs/slides/bin/python -I analysis/paper_figs2.py <numbers_out_dir> <fig_out_dir>
Reads <numbers_out_dir>/g50_per_scene.json (written by analysis/paper_numbers.py). Same style rules as paper_figs.py:
vector PDF with TrueType fonts + PNG preview + CSV of plotted values; 7-9 pt; no titles; VGGT* blue, pi3 green,
keyframe baseline grey. Trajectory alignment = tools/drift_analysis.py (one global Sim(3) on camera centres)."""
import csv
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from drift_analysis import gt_centres, umeyama  # noqa: E402

IN, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "DejaVu Sans", "axes.linewidth": 0.6,
                     "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False})
BLUE, GREEN, GREY, GT, MUTED = "#0072B2", "#009E73", "#777777", "#BBBBBB", "#59636e"
G = json.loads((IN / "g50_per_scene.json").read_text())


def save(fig, name, header, data):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    with open(OUT / f"{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(data)
    plt.close(fig)
    print("wrote", name)


def lab(v):
    v = v.replace("p", "")
    out = "chunk only" if v in ("chunk", "none") else "+" + "+".join(v)
    return out


# ---------------- F_scenes: per-scene ATE / Acc / |drift| for every combination, both backbones, 50 scenes
ROWS = [("B2 " + v, BLUE) for v in ("chunk", "Q", "K", "KQ", "M", "MQ", "KM", "KMQ", "KMp", "KMQp")]
ROWS += [("pi3 10 " + v, GREEN) for v in ("none", "Q", "K", "KQ", "M", "MQ", "KM", "KMQ", "KMQp")]
ROWS = [(k, c) for k, c in ROWS if k in G and G[k]]
PANELS = [("ate", "camera error ATE\n(cm, log)", [2, 5, 10, 20]),
          ("adrift", "|drift|\n(cm, log)", [0.1, 1, 10])]
fig, axes = plt.subplots(1, 2, figsize=(3.35, 3.0), sharey=True)
rng = np.random.default_rng(0)
data = []
for ax, (m, xl, ticks) in zip(axes, PANELS):
    for i, (k, c) in enumerate(ROWS):
        recs = G[k]
        if m == "adrift":
            v = np.array([abs(r["drift"]) for r in recs.values() if r["drift"] is not None], float)
        else:
            v = np.array([r[m] for r in recs.values()], float)
        q = "Q" in k.split()[-1]
        mean = float(v.mean())
        ax.scatter(np.clip(v, 0.1, None), i + rng.uniform(-0.18, 0.18, len(v)), s=2.5, color="white" if q else c,
                   edgecolor=c, lw=0.4, alpha=0.7, zorder=2)
        ax.scatter(mean, i, s=16, marker="D", color="white" if q else c, edgecolor="black" if not q else c, lw=0.8,
                   zorder=3)
        ax.text(1.02, i, f"{mean:.1f}", transform=ax.get_yaxis_transform(), va="center", fontsize=5.5, color=c)
        data.append([k, m, len(v), f"{mean:.4f}", f"{float(np.median(v)):.4f}"])
    nb = sum(1 for k, _ in ROWS if k.startswith("B2"))
    ax.axhline(nb - 0.5, color=MUTED, lw=0.5)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel(xl, fontsize=7)
    ax.tick_params(axis="x", labelsize=6)
    ax.grid(axis="x", color="#e5e5e5", lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
ylabels = [("VGGT* " if k.startswith("B2") else "π³ ") + lab(k.split()[-1]) +
           (" (prot.)" if k.endswith("p") else "") for k, _ in ROWS]
axes[0].set_yticks(range(len(ROWS)), ylabels, fontsize=6)
axes[0].set_ylim(len(ROWS) - 0.5, -0.6)
fig.tight_layout(w_pad=1.6)
save(fig, "F_scenes", ["config", "metric", "n", "mean", "median"], data)

# ---------------- F_traj: scene0071_00 top view, 5 runs at N=500, GT grey
SC = "scene0071_00"


def kf15_dir():
    for root in ("/home/ja396977/cap6411_b3/results/rtx6000", "/home/ja396977/cap6411_b3/results/v100_cap24"):
        for d in sorted(glob.glob(f"{root}/jake_v04_ctrl_kfinterp15_N500*")):
            if Path(d, "input_frame_500", SC, "metrics.json").exists():
                return d
    return None


RUNS = [("B2 chunk", "VGGT* chunk", BLUE), ("B2 KM", "VGGT* +K+M", BLUE), ("B2 KMp", "VGGT* +K+M protected", BLUE),
        ("pi3 6 KQ", "π³ +K+Q, 6 GiB", GREEN), ("pi3 10 KMQp", "π³ +K+M+Q prot., 10 GiB", GREEN)]
# (keyframes 15 was planned here, but its N=500 runs did not save trajectory.npz)
fig, axes = plt.subplots(1, 5, figsize=(6.9, 1.6))
data = []
for ax, (k, name, c) in zip(axes, RUNS):
    if k == "kf15":
        d = kf15_dir()
        met = json.loads(Path(d, "input_frame_500", SC, "metrics.json").read_text())
        dj = Path(d, f"drift_500_{SC}.json")
        rec = {"dir": d, "ate": 100 * met["ate_cc"],
               "drift": 100 * json.loads(dj.read_text())["drift_last_minus_first"] if dj.exists() else None}
    else:
        rec = G[k][SC]
    z = np.load(Path(rec["dir"], "input_frame_500", SC, "trajectory.npz"))
    print(k, rec["dir"], sorted(z.files))
    X = z["c2w_est"][:, :3, 3].astype(np.float64)
    Y = gt_centres(SC, z["frame_ids"])
    s, R, t = umeyama(X, Y)
    A = s * X @ R.T + t
    ax.plot(Y[:, 0], Y[:, 1], color=GT, lw=1.4, zorder=2)
    ax.plot(A[:, 0], A[:, 1], color=c, lw=0.9, zorder=3)
    ax.plot(*Y[0, :2], "^", color="black", ms=3.5, zorder=4)
    ax.plot(*A[-1, :2], "o", color=c, ms=3, mec="white", mew=0.5, zorder=4)
    dr = rec["drift"]
    ax.set_title(f"{name}\nATE {rec['ate']:.1f}" + (f", |drift| {abs(dr):.1f} cm" if dr is not None else " cm"),
                 fontsize=6, loc="left", pad=1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    end_err = float(np.linalg.norm(A[-1] - Y[-1]) * 100)
    data.append([k, rec["dir"], f"{rec['ate']:.3f}", f"{dr:.3f}" if dr is not None else "", f"{end_err:.2f}"])
    print(f"  {name}: ATE {rec['ate']:.2f} drift {dr} end error {end_err:.1f} cm")
fig.tight_layout(w_pad=0.4)
save(fig, "F_traj", ["config", "run_dir", "ate_cm", "drift_cm", "end_error_cm"], data)

# ---------------- F_strip: the same scene (scene0071_00) as the real room, above F_traj in Fig. 5.
# Four of the 500 evaluated frames (evenly spaced) and the ground-truth camera path of those 500 frames from above,
# drawn in the same x-y top view as F_traj, coloured by time, with the four frames numbered on the path.
from matplotlib.collections import LineCollection  # noqa: E402
from drift_analysis import DATA  # noqa: E402

z = np.load(Path(G["B2 chunk"][SC]["dir"], "input_frame_500", SC, "trajectory.npz"))
fids = np.asarray(z["frame_ids"]).astype(int)
Y = gt_centres(SC, fids)
pick = [0, len(fids) // 3, 2 * len(fids) // 3, len(fids) - 1]
INK = "#1f2328"
fig = plt.figure(figsize=(6.9, 1.32))
gsp = fig.add_gridspec(1, 5, width_ratios=[1, 1, 1, 1, 0.95], wspace=0.05)
data = []
for j, i in enumerate(pick):
    ax = fig.add_subplot(gsp[0, j])
    img = plt.imread(str(DATA / SC / "color" / f"{fids[i]}.jpg"))[::3, ::3]  # 1296x968 -> 432x323 (~320 dpi here)
    ax.imshow(img)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.04, 0.95, str(j + 1), transform=ax.transAxes, va="top", ha="left", fontsize=6.5, fontweight="bold",
            color="white", bbox=dict(boxstyle="circle,pad=0.25", fc=INK, ec="none"))
    ax.set_title(f"frame {i + 1} of {len(fids)}", fontsize=6, loc="left", pad=1, color=MUTED)
    data.append([f"thumb{j + 1}", int(fids[i]), i + 1, f"{Y[i, 0]:.3f}", f"{Y[i, 1]:.3f}"])
ax = fig.add_subplot(gsp[0, 4])
seg = np.stack([Y[:-1, :2], Y[1:, :2]], 1)
lc = LineCollection(seg, cmap="viridis", lw=1.3)
lc.set_array(np.arange(len(Y) - 1, dtype=float))
ax.add_collection(lc)
for j, i in enumerate(pick):
    ax.scatter(*Y[i, :2], s=34, color=INK, edgecolor="white", lw=0.6, zorder=3)
    ax.text(*Y[i, :2], str(j + 1), ha="center", va="center", fontsize=5, fontweight="bold", color="white", zorder=4)
(xa, ya), (xb, yb) = Y[:, :2].min(0), Y[:, :2].max(0)
w, hgt = xb - xa, yb - ya
by = ya - 0.16 * hgt  # 1 m scale bar below the path, so it never touches the path or the numbers
ax.plot([xa, xa + 1.0], [by, by], color=INK, lw=1.0, solid_capstyle="butt")
ax.text(xa + 1.08, by, "1 m", ha="left", va="center", fontsize=5.5, color=INK)
ax.set_xlim(xa - 0.06 * w, xb + 0.06 * w)
ax.set_ylim(by - 0.06 * hgt, yb + 0.06 * hgt)
ax.set_aspect("equal", adjustable="datalim")
ax.set_xticks([])
ax.set_yticks([])
for s in ax.spines.values():
    s.set_visible(False)
walked = float(np.linalg.norm(np.diff(Y, axis=0), axis=1).sum())
ax.set_title(f"ground-truth path ({walked:.1f} m)", fontsize=6, loc="left", pad=1, color=MUTED)
data.append(["path", f"{len(fids)} frames", f"{walked:.2f} m", "", ""])
save(fig, "F_strip", ["item", "scannet_frame_id", "index_in_500", "x_m", "y_m"], data)
print("strip frames (ScanNet ids):", [int(fids[i]) for i in pick], "walked", round(walked, 2), "m")
