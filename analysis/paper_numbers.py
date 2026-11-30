"""Every number for the paper, rebuilt from the per-scene protocol JSON, and checked against PAPER_BRIEF.md (R0/R1).
Compute node only (reads GT poses for drift when a drift_*.json is missing):
  srun -p normal -c 2 --mem=8G -t 00:30:00 ~/.venvs/slides/bin/python -I analysis/paper_numbers.py <out_dir>
Writes <out_dir>/paper_numbers.txt (report), numbers.json, audit.csv (brief vs JSON) and fig_*.csv (inputs for paper_figs.py).
Units: cm, GiB (peak_allocated_gb = max_memory_allocated / 2**30), s/frame (RTX 6000 timing runs only).
|drift| = |mean per-frame camera error in the last tenth - first tenth| after one global Sim(3) (tools/drift_analysis.py)."""
import csv
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

H = os.path.expanduser
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "paper_numbers_out")
OUT.mkdir(parents=True, exist_ok=True)
ROOTS = [H("~/cap6411_b3/results"), H("~/cap6411_res/results"), H("~/cap6411_mres/results"), H("~/cap6411_repo/results")]
ZR = "/home/zhyw86/WorkSpace/cap6411/protocol_clone/results"
SS = Path(H("~/cap6411_b3/protocol/scene_sets"))
GRID = SS.joinpath("scannet50_v03_grid10_N500.txt").read_text().split()
COH = {n: SS.joinpath(f"scannet50_v03_N{n}.txt").read_text().split() for n in (300, 500, 1000, 2000)}
sys.path.insert(0, H("~/cap6411_b3/tools"))
import drift_analysis  # noqa: E402

LOG = open(OUT / "paper_numbers.txt", "w", encoding="utf-8")
RES = {}
AUDIT = []


def P(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


def cfg(d):
    f = sorted(glob.glob(f"{d}/run_config_*.json"))
    return json.loads(Path(f[-1]).read_text()) if f else {}


def J(tier, name):
    return [f"{r}/{tier}/{name}" for r in ROOTS]


def Z(*names):
    return [f"{ZR}/rtx6000/{x}" for x in names]


def load(patterns, n, model=None):
    """scene -> record for ok scenes (latest mtime wins across clones); prints disagreements."""
    out = {}
    for pat in patterns:
        for d in sorted(glob.glob(pat)):
            c = cfg(d)
            if model and c.get("model") not in (model if isinstance(model, tuple) else (model,)):
                continue
            for sd in glob.glob(f"{d}/input_frame_{n}/scene*"):
                mp, tp = Path(sd, "memory.json"), Path(sd, "metrics.json")
                if not (mp.exists() and tp.exists()):
                    continue
                mem = json.loads(mp.read_text())
                if mem.get("status") != "ok":
                    continue
                try:
                    met = json.loads(tp.read_text())
                    met["ate_cc"], met["rc_acc_med"], met["rc_f5"]  # noqa: B018  (incomplete while a job writes)
                except (KeyError, ValueError) as e:
                    P(f"  ! skipped incomplete {tp}: {e!r}")
                    continue
                sc = Path(sd).name
                drift = None
                dj = Path(d, f"drift_{n}_{sc}.json")
                if dj.exists():
                    drift = 100 * json.loads(dj.read_text())["drift_last_minus_first"]
                elif Path(sd, "trajectory.npz").exists():
                    try:
                        drift = 100 * drift_analysis.analyse(Path(sd, "trajectory.npz"))["drift_last_minus_first"]
                    except Exception as e:  # noqa: BLE001
                        P(f"  ! drift failed {sd}: {e}")
                rec = {"ate": 100 * met["ate_cc"], "acc": 100 * met["rc_acc_med"], "f5": met["rc_f5"],
                       "f10": met.get("rc_f10"), "peak": mem["peak_allocated_gb"],
                       "spf": mem["inference_time_ms"] / 1000 / mem["num_frames"], "drift": drift,
                       "dir": d, "model": c.get("model"), "commit": c.get("git_commit"), "proto": c.get("protocol"),
                       "gpu": mem.get("gpu", c.get("gpu")), "mtime": tp.stat().st_mtime}
                if sc in out and abs(out[sc]["ate"] - rec["ate"]) > 1e-2:
                    P(f"  ! {sc} differs: {out[sc]['dir']} {out[sc]['ate']:.3f} vs {d} {rec['ate']:.3f}")
                if sc not in out or rec["mtime"] > out[sc]["mtime"]:
                    out[sc] = rec
    return out


def agg(rows, scenes):
    rs = [rows[s] for s in scenes if s in rows]
    if not rs:
        return None
    m = lambda k: float(np.mean([r[k] for r in rs]))
    dr = np.array([abs(r["drift"]) for r in rs if r["drift"] is not None])
    return {"n": len(rs), "ate": m("ate"), "acc": m("acc"), "f5": m("f5"),
            "f10": float(np.mean([r["f10"] for r in rs])) if all(r["f10"] is not None for r in rs) else None,
            "peak": max(r["peak"] for r in rs), "spf_run": m("spf"),
            "drift_n": int(len(dr)), "adrift": float(dr.mean()) if len(dr) else None,
            "adrift_med": float(np.median(dr)) if len(dr) else None, "adrift_max": float(dr.max()) if len(dr) else None,
            "drift_gt5": int((dr > 5).sum()) if len(dr) else None,
            "sdrift": float(np.mean([r["drift"] for r in rs if r["drift"] is not None])) if len(dr) else None,
            "models": sorted({str(r["model"]) for r in rs}), "commits": sorted({str(r["commit"]) for r in rs}),
            "protos": sorted({str(r["proto"]) for r in rs}), "gpus": sorted({str(r["gpu"])[:24] for r in rs}),
            "dirs": sorted({Path(r["dir"]).name for r in rs}), "missing": [s for s in scenes if s not in rows]}


def fmt(a, keys=("n", "peak", "ate", "acc", "f5", "adrift", "adrift_med", "adrift_max", "drift_gt5")):
    if a is None:
        return "MISSING"
    f = {"n": "{:d}", "peak": "{:.2f}", "ate": "{:.2f}", "acc": "{:.2f}", "f5": "{:.3f}", "f10": "{:.3f}",
         "adrift": "{:.2f}", "adrift_med": "{:.2f}", "adrift_max": "{:.2f}", "drift_gt5": "{:d}", "sdrift": "{:+.2f}"}
    return "  ".join(f"{k}={'-' if a.get(k) is None else f[k].format(a[k])}" for k in keys)


def sign_p(w, n):
    k = min(w, n - w)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def paired(ra, rb, scenes, metric):
    """b - a over scenes both have; metric 'adrift' uses |drift|. Bootstrap 95% CI (seed 0, 20k) + exact sign test."""
    get = (lambda r: abs(r["drift"]) if r["drift"] is not None else None) if metric == "adrift" else (lambda r: r[metric])
    sc = [s for s in scenes if s in ra and s in rb and get(ra[s]) is not None and get(rb[s]) is not None]
    if not sc:
        return None
    d = np.array([get(rb[s]) - get(ra[s]) for s in sc])
    bt = d[np.random.default_rng(0).integers(0, len(d), (20000, len(d)))].mean(1)
    better = int(((d > 0) if metric in ("f5", "f10") else (d < 0)).sum())
    nz = int((d != 0).sum())
    lo, hi = np.percentile(bt, [2.5, 97.5])
    return {"n": len(sc), "mean": float(d.mean()), "ci": [float(lo), float(hi)], "better": better,
            "p": sign_p(better, nz), "sig": bool(lo > 0 or hi < 0)}


def pfmt(r, metric):
    if r is None:
        return "MISSING"
    f = ".3f" if metric in ("f5", "f10") else ".2f"
    return (f"{r['mean']:+{f}} [{r['ci'][0]:+{f}}, {r['ci'][1]:+{f}}]{'*' if r['sig'] else ' '} "
            f"better {r['better']}/{r['n']} p={r['p']:.3g}")


def check(label, value, expected):
    """Compare at the brief's own precision (number of decimals in the expected string)."""
    if value is None:
        AUDIT.append((label, expected, "MISSING", "MISSING"))
        return
    e = expected.lstrip("+")
    nd = len(e.split(".")[1]) if "." in e else 0
    got = f"{value:.{nd}f}"
    if e.startswith("."):
        got = got.lstrip("0") if not got.startswith("-") else "-" + got[1:].lstrip("0")
    ok = abs(float(got) - float(e)) < 1e-9
    AUDIT.append((label, expected, got, "ok" if ok else "MISMATCH"))


def timing(name_globs):
    """RTX 6000 timing runs: name -> (spf, peak, gpu, extra_env)."""
    out = {}
    for g in name_globs:
        for d in sorted(glob.glob(g)):
            c = cfg(d)
            for sd in glob.glob(f"{d}/input_frame_*/scene*"):
                try:
                    mem = json.loads(Path(sd, "memory.json").read_text())
                except Exception:  # noqa: BLE001
                    continue
                if mem.get("status") == "ok":
                    out[Path(d).name] = {"spf": mem["inference_time_ms"] / 1000 / mem["num_frames"],
                                         "peak": mem["peak_allocated_gb"], "gpu": str(mem.get("gpu", c.get("gpu"))),
                                         "scene": Path(sd).name, "N": mem["num_frames"], "model": c.get("model"),
                                         "extra_env": c.get("extra_env"), "commit": c.get("git_commit")}
    return out


# ---------------------------------------------------------------- runs
B2G = {"chunk": Z("zhy_v03_chunk_N500_88G"), "M": Z("zhy_v03_chunkM_N500")}
for v in ("K", "Q", "KQ", "KM", "MQ", "KMQ"):
    B2G[v] = Z(f"zhy_v03_grid_chunk{v}_N500*")
B2G["KMp"] = J("rtx6000", "jake_v04_r5_b2_KMp_N500_b*")
B2G["KMQp"] = J("rtx6000", "jake_v04_r5_b2_KMQp_N500_b*")
grid = {f"B2 {v}": load(p, 500) for v, p in B2G.items()}
for b in (6, 10, 16):
    for v in ("none", "K", "Q", "KQ", "M", "KM", "MQ", "KMQ"):
        r = load(J("v100_cap24", f"jake_v04_grid_b1_b{b}_{v}"), 500)
        if r:
            grid[f"pi3 {b} {v}"] = r
grid["pi3 10 KMQp"] = load(J("rtx6000", "jake_v04_r5_pi3_b10_KMQp_N500*"), 500)
for k in (15, 110, 260):
    grid[f"kf{k}"] = load(J("v100_cap24", f"jake_v04_ctrl_kfinterp{k}_N500"), 500)
grid["CUT3R"] = load(J("rtx6000", "jake_v04_ctrl_cut3r_offload_N500"), 500)
grid["TTT3R"] = load(J("rtx6000", "jake_v04_ctrl_ttt3r_offload_N500"), 500)
grid["InfV 1.2M"] = load(J("rtx6000", "jake_v04_b3_infv_N500"), 500)
grid["InfV 1.2M Q"] = load(J("rtx6000", "jake_v04_b3_grid_infv_q"), 500)
for b in ("600k", "300k"):
    grid[f"InfV {b}"] = load(J("rtx6000", f"jake_v04_b3_grid_infv_bud{b}"), 500)
    grid[f"InfV {b} Q"] = load(J("rtx6000", f"jake_v04_b3_grid_infv_bud{b}_q"), 500)

coh = {}
for n in (300, 500, 1000, 2000):
    c = {"B2 chunk": load(Z(f"zhy_v03_chunk_N{n}", f"zhy_v03_chunk_N{n}_b*", f"zhy_v03_chunk_N{n}_88G"), n, "vggt_chunk"),
         "B2 chunk+M": load(Z(f"zhy_v03_chunkM_N{n}", f"zhy_v03_chunkM_N{n}_b*", f"zhy_v03_chunkMfix_N{n}_b*"), n,
                            "fastvggt_chunk"),
         "B2 chunk+M+Q": load(Z(f"zhy_v03_chunkMQ_N{n}_*"), n, "fastvggt_chunk"),
         "CUT3R": load(J("rtx6000", f"jake_v04_ctrl_cut3r_offload_N{n}"), n),
         "TTT3R": load(J("rtx6000", f"jake_v04_ctrl_ttt3r_offload_N{n}"), n),
         "InfV 1.2M": load(J("rtx6000", f"jake_v04_b3_infv_N{n}"), n)}
    for b in (6, 10, 16):
        c[f"pi3 {b} KQ"] = load(J("v100_cap24", f"jake_v04_b1_b{b}_KQ_N{n}"), n)
    for k in (15, 110, 260):
        c[f"kf{k}"] = load(J("v100_cap24", f"jake_v04_ctrl_kfinterp{k}_N{n}"), n)
    if n == 300:
        for k, d in (("pi3 full", "pi3"), ("VGGT* full", "vggt_star"), ("FastVGGT full", "fastvggt")):
            c[k] = load(J("v100_cap24", f"jake_v04_ctrl_{d}_N300"), n)
        c["VGGT* chunk 300 (R6)"] = load(J("rtx6000", "jake_v04_r6_b2_chunk_N300*"), n, "vggt_chunk")
        if not c["B2 chunk"]:  # no v0.3 chunk run at N=300: use the R6 runs (same config) for the cohort and F_len
            c["B2 chunk"] = c["VGGT* chunk 300 (R6)"]
    coh[n] = c
g50 = {v: load(J("rtx6000", f"jake_v04_g50_b1_b10_{v}"), 500) for v in ("none", "K", "KQ", "KMQ")}

T = timing(J("rtx6000", "*_timing") + Z("zhy_*timing"))

# ---------------------------------------------------------------- report
P("=" * 100, "\nTIMING RUNS (RTX 6000 only; s/frame = median of 3 repeats when CAP_TIMING_REPEATS=3)")
for k, t in sorted(T.items()):
    P(f"  {k:42s} {t['scene']} N={t['N']:<5d} {t['spf']:.4f} s/f  peak {t['peak']:.2f}  {t['gpu'][:22]}  {t['model']}  "
      f"[{t['extra_env']}] @{t['commit']}")
RES["timing"] = T
tsp = lambda k: T[k]["spf"] if k in T else None

P("\n6.1 UNCHUNKED @300 (50-scene cohort) and FULL COHORTS (cohort mean; |drift| = mean |drift|)")
RES["cohort"] = {}
for n, c in coh.items():
    RES["cohort"][n] = {}
    P(f"-- N={n} (cohort {len(COH[n])} scenes)")
    for k, r in c.items():
        a = agg(r, COH[n])
        RES["cohort"][n][k] = a
        if a:
            P(f"  {k:22s} {fmt(a)}  {a['models']} {a['protos']} {a['gpus']}" +
              (f"  missing={a['missing']}" if a["missing"] and len(a["missing"]) < 6 else
               (f"  missing {len(a['missing'])}" if a["missing"] else "")))
        else:
            P(f"  {k:22s} MISSING")
co = lambda n, k: RES["cohort"][n].get(k) or {}
for k, e in (("pi3 full", ("4.39", ".744", "17.78")), ("VGGT* full", ("8.47", ".502", "16.29")),
             ("FastVGGT full", ("8.33", ".492", "21.80"))):
    check(f"6.1 {k} @300 ATE", co(300, k).get("ate"), e[0])
    check(f"6.1 {k} @300 F5", co(300, k).get("f5"), e[1])
    check(f"6.1 {k} @300 peak", co(300, k).get("peak"), e[2])
for k, tn, e in (("pi3", "jake_v04_ctrl_pi3_N300_timing", "0.79"), ("VGGT*", "jake_v04_ctrl_vggt_star_N300_timing", "1.05"),
                 ("FastVGGT", "jake_v04_ctrl_fastvggt_N300_timing", "0.27"), ("VGGT@200", "jake_v04_ctrl_vggt_orig_N200_timing", "0.74"),
                 ("StreamVGGT@70", "jake_v04_ctrl_streamvggt_N70_timing", "0.47")):
    check(f"6.1 speed {k}", tsp(tn), e)
STREAM = {"CUT3R": (["48.7", "62.3", "75.9", "90.7"], ".156 .087 .058 .035", "jake_v04_ctrl_cut3r_offload_N500_timing", "0.20"),
          "TTT3R": (["19.0", "25.1", "44.4", "59.4"], ".330 .257 .157 .122", "jake_v04_ctrl_ttt3r_offload_N500_timing", "0.22"),
          "InfV 1.2M": (["32.8", "35.9", "48.2", "62.8"], None, "jake_v04_b3_infv_N500_timing", "0.54"),
          "B2 chunk": ([None, "9.5", "9.4", "11.2"], None, "zhy_v03_chunk_N500_timing", "0.42"),
          "pi3 6 KQ": (["4.8", "4.8", "6.0", "6.3"], None, "jake_v04_b1_b6_KQ_N500_timing", "0.32")}
for k, (ates, f5s, tn, sp) in STREAM.items():
    for n, e in zip((300, 500, 1000, 2000), ates):
        if e:
            check(f"6.1 stream {k} N={n} ATE", co(n, k).get("ate"), e)
    if f5s:
        for n, e in zip((300, 500, 1000, 2000), f5s.split()):
            check(f"6.1 stream {k} N={n} F5", co(n, k).get("f5"), e)
    check(f"6.1 stream {k} s/f", tsp(tn), sp)
check("6.1 stream CUT3R peak", max(co(n, "CUT3R").get("peak", 0) for n in COH), "6.0")
check("6.1 stream TTT3R peak", max(co(n, "TTT3R").get("peak", 0) for n in COH), "6.0")
check("6.1 stream InfV peak", max(co(n, "InfV 1.2M").get("peak", 0) for n in COH), "15.3")
check("6.1 stream B2 chunk peak", max(co(n, "B2 chunk").get("peak", 0) for n in COH), "6.9")
check("6.1 stream pi3 6 KQ peak", max(co(n, "pi3 6 KQ").get("peak", 0) for n in COH), "5.2")

P("\n6.2/6.4/R1b GRID (10 scenes, N=500): every config")
RES["grid"] = {}
for k, r in grid.items():
    a = agg(r, GRID)
    RES["grid"][k] = a
    P(f"  {k:14s} {fmt(a, ('n', 'peak', 'ate', 'acc', 'f5', 'f10', 'adrift', 'adrift_max', 'drift_gt5', 'sdrift'))}"
      + (f"  {a['models']} {a['protos']} {a['gpus']}" if a else ""))
gr = lambda k: RES["grid"].get(k) or {}
for k, e in (("B2 chunk", ("6.9", "9.97", "5.53", "0.54")), ("B2 KQ", ("6.1", "8.71", "6.36", "0.50")),
             ("B2 MQ", ("7.9", "9.72", "5.89", "0.50")), ("pi3 6 KQ", ("5.2", "4.15", "2.69", "0.81")),
             ("pi3 10 KQ", ("9.3", "3.78", "2.38", "0.84")), ("pi3 10 KMQ", ("9.8", "4.09", "2.64", "0.80")),
             ("kf110", ("9.8", "4.18", "2.28", "0.85")), ("InfV 1.2M", ("15.2", "50.96", "21.24", "0.21"))):
    for m, ev in zip(("peak", "ate", "acc", "f5"), e):
        check(f"6.2 {k} {m}", gr(k).get(m), ev)
G64 = {"pi3 6 Q": ("5.18", "4.47", "3.14", ".748"), "pi3 6 KQ": ("5.18", "4.15", "2.69", ".806"),
       "pi3 6 MQ": ("5.38", "4.61", "3.01", ".756"), "pi3 6 KMQ": ("5.38", "4.43", "2.92", ".777"),
       "pi3 10 none": ("9.93", "4.21", "2.93", ".771"), "pi3 10 K": ("9.93", "3.81", "2.49", ".819"),
       "pi3 10 Q": ("9.34", "4.04", "2.70", ".795"), "pi3 10 KQ": ("9.34", "3.78", "2.38", ".836"),
       "pi3 10 M": ("9.98", "4.28", "2.73", ".791"), "pi3 10 KM": ("9.98", "4.03", "2.61", ".808"),
       "pi3 10 MQ": ("9.78", "4.22", "2.95", ".777"), "pi3 10 KMQ": ("9.78", "4.09", "2.64", ".804"),
       "pi3 16 none": ("15.30", "3.67", "2.53", ".825"), "pi3 16 K": ("15.30", "3.55", "2.37", ".849"),
       "pi3 16 Q": ("14.28", "3.55", "2.34", ".839"), "pi3 16 KQ": ("14.28", "3.52", "2.33", ".844"),
       "pi3 16 M": ("15.90", "3.85", "2.72", ".804"), "pi3 16 KM": ("15.90", "3.66", "2.54", ".819"),
       "pi3 16 MQ": ("14.66", "3.80", "2.85", ".794"), "pi3 16 KMQ": ("14.66", "3.79", "2.77", ".798")}
for k, e in G64.items():
    for m, ev in zip(("peak", "ate", "acc", "f5"), e):
        check(f"6.4 {k} {m}", gr(k).get(m), ev)
for k, e in (("pi3 10 none", "1.45"), ("pi3 10 K", "0.79"), ("pi3 16 none", "1.40"), ("pi3 16 K", "1.00"),
             ("pi3 10 M", "1.70"), ("pi3 10 KM", "1.32"), ("pi3 10 KMQ", "1.39"), ("B2 chunk", "4.66"), ("B2 K", "5.67"),
             ("B2 Q", "4.70"), ("B2 KQ", "4.87"), ("B2 M", "4.11"), ("B2 MQ", "4.41"), ("B2 KM", "7.96"), ("B2 KMQ", "9.28"),
             ("InfV 1.2M Q", "26.5"), ("InfV 600k Q", "49.8"), ("InfV 300k Q", "51.3")):
    check(f"6.8 grid |drift| {k}", gr(k).get("adrift"), e)
INFV = {"InfV 1.2M": ("15.2", "51.0", "21.2", "0.21", "jake_v04_b3_infv_N500_timing", "0.54"),
        "InfV 1.2M Q": ("11.0", "49.3", "21.2", "0.21", None, "0.55"),
        "InfV 600k": ("10.9", "70.2", "26.5", "0.19", None, "0.36"), "InfV 600k Q": ("6.7", "68.7", "27.4", "0.19", None, "0.38"),
        "InfV 300k": ("8.9", "86.5", "34.2", "0.12", None, "0.27"), "InfV 300k Q": ("4.7", "85.8", "34.7", "0.12", None, "0.29")}
for k, e in INFV.items():
    for m, ev in zip(("peak", "ate", "acc", "f5"), e[:4]):
        check(f"6.7 {k} {m}", gr(k).get(m), ev)
    check(f"6.7 {k} s/f (grid-run mean, not a timing run)", gr(k).get("spf_run"), e[5])

P("\nPAIRED (grid, b - a)")
RES["paired_grid"] = []
PAIRS = [("B2 KQ", "pi3 6 KQ"), ("B2 chunk", "pi3 6 KQ")]
PAIRS += [("B2 chunk", f"B2 {v}") for v in ("K", "Q", "KQ", "M", "MQ", "KM", "KMQ", "KMp", "KMQp")]
PAIRS += [("B2 KM", "B2 KMp"), ("B2 KMQ", "B2 KMQp"), ("pi3 10 KMQ", "pi3 10 KMQp")]
for b in (10, 16):
    PAIRS += [(f"pi3 {b} none", f"pi3 {b} {v}") for v in ("K", "Q", "M", "KQ", "KM", "MQ", "KMQ")]
    PAIRS += [(f"pi3 {b} KQ", f"pi3 {b} KMQ"), (f"pi3 {b} M", f"pi3 {b} KM")]
PAIRS += [("pi3 6 Q", "pi3 6 KQ"), ("pi3 6 KQ", "pi3 6 KMQ"), ("pi3 6 MQ", "pi3 6 KMQ")]
for a, b in PAIRS:
    if not grid.get(a) or not grid.get(b):
        P(f"  {a:12s} -> {b:12s} MISSING")
        continue
    for m in ("ate", "acc", "f5", "adrift"):
        r = paired(grid[a], grid[b], GRID, m)
        RES["paired_grid"].append({"a": a, "b": b, "metric": m, **(r or {})})
        P(f"  {a:12s} -> {b:12s} {m:6s} {pfmt(r, m)}")
pg = {(x["a"], x["b"], x["metric"]): x for x in RES["paired_grid"]}
x = pg.get(("B2 KQ", "pi3 6 KQ", "ate"), {})
check("6.2 paired B2 KQ->pi3 6KQ ATE mean", x.get("mean"), "-4.57")
check("6.2 paired B2 KQ->pi3 6KQ ATE CI lo", (x.get("ci") or [None])[0], "-7.96")
check("6.2 paired B2 KQ->pi3 6KQ ATE CI hi", (x.get("ci") or [None, None])[1], "-2.02")
check("6.2 paired B2 KQ->pi3 6KQ p", x.get("p"), "0.002")
check("6.2 paired B2 KQ->pi3 6KQ Acc", pg.get(("B2 KQ", "pi3 6 KQ", "acc"), {}).get("mean"), "-3.67")
check("6.2 paired B2 KQ->pi3 6KQ F5", pg.get(("B2 KQ", "pi3 6 KQ", "f5"), {}).get("mean"), "0.301")
check("6.2 paired B2 chunk->pi3 6KQ ATE", pg.get(("B2 chunk", "pi3 6 KQ", "ate"), {}).get("mean"), "-5.82")

P("\n6.3 ALL 50 SCENES @500 (pi3 10 GiB) + B2 chunk + InfV on the same cohort")
RES["g50"] = {}
rows50 = {"B2 chunk": coh[500]["B2 chunk"], "B2 chunk+M": coh[500]["B2 chunk+M"], "InfV 1.2M": coh[500]["InfV 1.2M"],
          **{f"pi3 10 {v}": r for v, r in g50.items()}}
# 50-scene B2 rows (Sat Nov 28): grid10 runs + jake_v04_g50_b2_<v>_N500_p1..4 on the other 40 cohort scenes
for v in ("MQ", "KM", "KMQ"):
    rows50[f"B2 {v}"] = load(Z(f"zhy_v03_grid_chunk{v}_N500*") + J("rtx6000", f"jake_v04_g50_b2_{v}_N500_p*"), 500,
                             "fastvggt_chunk")
for v in ("KMp", "KMQp"):
    rows50[f"B2 {v}"] = load(J("rtx6000", f"jake_v04_r5_b2_{v}_N500_b*") + J("rtx6000", f"jake_v04_g50_b2_{v}_N500_p*"),
                             500, "fastvggt_chunk")
for k, r in rows50.items():
    a = agg(r, COH[500])
    RES["g50"][k] = a
    P(f"  {k:16s} {fmt(a, ('n', 'peak', 'ate', 'acc', 'f5', 'f10', 'adrift', 'adrift_med'))}" +
      (f"  {a['models']} {a['protos']} missing={a['missing']}" if a else ""))
g = lambda k: RES["g50"].get(k) or {}
for k, e in (("B2 chunk", ("6.9", "9.48", "7.13", "0.43")), ("InfV 1.2M", ("15.2", "35.86", "20.29", "0.21")),
             ("pi3 10 none", ("9.9", "5.29", "4.53", "0.61")), ("pi3 10 K", ("9.9", "4.64", "3.53", "0.68")),
             ("pi3 10 KQ", ("9.3", "4.52", "3.35", "0.70")), ("pi3 10 KMQ", ("9.8", "4.94", "3.51", "0.69"))):
    for m, ev in zip(("peak", "ate", "acc", "f5"), e):
        check(f"6.3 {k} {m}", g(k).get(m), ev)
RES["paired50"] = []
for a, b in (("pi3 10 none", "pi3 10 K"), ("pi3 10 none", "pi3 10 KQ"), ("pi3 10 K", "pi3 10 KQ"), ("pi3 10 KQ", "pi3 10 KMQ"),
             ("B2 chunk", "B2 chunk+M"), ("B2 chunk", "B2 MQ"), ("B2 chunk", "B2 KM"), ("B2 chunk", "B2 KMQ"),
             ("B2 chunk", "B2 KMp"), ("B2 KM", "B2 KMp"), ("B2 KMQ", "B2 KMQp")):
    for m in ("ate", "acc", "f5", "adrift"):
        r = paired(rows50[a], rows50[b], COH[500], m)
        RES["paired50"].append({"a": a, "b": b, "metric": m, **(r or {})})
        P(f"  {a:12s} -> {b:12s} {m:6s} {pfmt(r, m)}")
p50 = {(x["a"], x["b"], x["metric"]): x for x in RES["paired50"]}
check("6.3 paired none->K ATE", p50[("pi3 10 none", "pi3 10 K", "ate")].get("mean"), "-0.65")
check("6.3 paired none->K better", p50[("pi3 10 none", "pi3 10 K", "ate")].get("better"), "40")
check("6.3 paired none->KQ ATE", p50[("pi3 10 none", "pi3 10 KQ", "ate")].get("mean"), "-0.77")
check("6.3 paired none->KQ better", p50[("pi3 10 none", "pi3 10 KQ", "ate")].get("better"), "45")
check("6.3 paired K->KQ ATE", p50[("pi3 10 K", "pi3 10 KQ", "ate")].get("mean"), "-0.12")
check("6.3 paired K->KQ Acc", p50[("pi3 10 K", "pi3 10 KQ", "acc")].get("mean"), "-0.18")
check("6.3 paired KQ->KMQ ATE", p50[("pi3 10 KQ", "pi3 10 KMQ", "ate")].get("mean"), "0.42")

# ---- FULL GRID on 50 scenes (Sat Nov 28 submit_fullgrid.sh; all rtx6000). pi3 runs cover all 50 scenes each.
P("\nG50 FULL GRID (50 scenes, N=500, RTX 6000): every config + paired vs plain chunking / K+Q")
G50 = {}
for b, vs in ((6, ("Q", "KQ", "MQ", "KMQ")), (10, ("none", "K", "Q", "KQ", "M", "KM", "MQ", "KMQ")),
              (16, ("none", "K", "Q", "KQ", "M", "KM", "MQ", "KMQ"))):
    for v in vs:
        G50[f"pi3 {b} {v}"] = load(J("rtx6000", f"jake_v04_g50_b1_b{b}_{v}") + J("rtx6000", f"jake_v04_g50_b1_b{b}_{v}_p*"),
                                   500, "pi3_chunk")
G50["pi3 10 KMQp"] = load(J("rtx6000", "jake_v04_r5_pi3_b10_KMQp_N500*") + J("rtx6000", "jake_v04_g50_r5_pi3_b10_KMQp_p*"),
                          500, "pi3_chunk")
G50["B2 chunk"], G50["B2 M"] = rows50["B2 chunk"], rows50["B2 chunk+M"]
for v in ("K", "Q", "KQ"):
    G50[f"B2 {v}"] = load(Z(f"zhy_v03_grid_chunk{v}_N500*") + J("rtx6000", f"jake_v04_g50_b2_{v}_N500_p*"), 500, "vggt_chunk")
for v in ("MQ", "KM", "KMQ", "KMp", "KMQp"):
    G50[f"B2 {v}"] = rows50[f"B2 {v}"]
RES["g50full"] = {}
for k, r in G50.items():
    a = agg(r, COH[500])
    RES["g50full"][k] = a
    P(f"  {k:14s} {fmt(a, ('n', 'peak', 'ate', 'acc', 'f5', 'f10', 'adrift', 'adrift_med', 'adrift_max', 'drift_gt5'))}" +
      (f"  missing={len(a['missing'])}" if a else "  MISSING"))
Path(OUT / "g50_per_scene.json").write_text(json.dumps(
    {k: {s: {m: r[s][m] for m in ("ate", "acc", "f5", "drift", "peak", "dir", "gpu")} for s in COH[500] if s in r}
     for k, r in G50.items()}, indent=0, default=str))
PAIRS50 = [(f"pi3 {b} {x}", f"pi3 {b} {y}") for b in (10, 16) for x, y in
           (("none", "K"), ("none", "Q"), ("none", "M"), ("none", "KQ"), ("none", "KM"), ("none", "MQ"), ("none", "KMQ"),
            ("M", "KM"), ("KQ", "KMQ"))]
PAIRS50 += [("pi3 6 Q", "pi3 6 KQ"), ("pi3 6 KQ", "pi3 6 KMQ"), ("pi3 6 MQ", "pi3 6 KMQ"), ("pi3 10 KMQ", "pi3 10 KMQp")]
PAIRS50 += [("B2 chunk", f"B2 {v}") for v in ("K", "Q", "KQ", "M", "MQ", "KM", "KMQ", "KMp", "KMQp")]
PAIRS50 += [("B2 KM", "B2 KMp"), ("B2 KMQ", "B2 KMQp"), ("B2 KQ", "pi3 6 KQ"), ("B2 chunk", "pi3 6 KQ")]
RES["paired_g50full"] = []
for a, b in PAIRS50:
    for m in ("ate", "acc", "f5", "adrift"):
        r = paired(G50.get(a, {}), G50.get(b, {}), COH[500], m) if G50.get(a) and G50.get(b) else None
        RES["paired_g50full"].append({"a": a, "b": b, "metric": m, **(r or {})})
        P(f"  {a:12s} -> {b:12s} {m:6s} {pfmt(r, m)}")
# cross-tier check: the 10 grid scenes, V100 (grid) vs RTX 6000 (g50), same config
P("  cross-tier (grid10 V100 vs RTX 6000, mean |dATE| cm):")
for k in [x for x in G50 if x.startswith("pi3") and not x.endswith("p")]:
    v100 = grid.get(k) or {}
    d = [abs(v100[s]["ate"] - G50[k][s]["ate"]) for s in v100 if s in G50[k]]
    P(f"    {k:14s} n={len(d)} mean|d|={sum(d) / len(d):.3f}" if d else f"    {k:14s} no overlap")

P("\n6.5/6.6/6.8 COHORT CHECKS")
for b, e in ((6, ("5.18", "4.80 .687", "4.84 .665", "6.05 .680", "6.25 .684")),
             (10, ("9.34", "4.48 .728", "4.52 .695", "4.50 .717", "4.35 .764")),
             (16, ("14.28", "4.39 .743", "4.46 .709", "4.28 .729", "4.26 .780"))):
    check(f"6.5 pi3 {b} KQ peak (max over N)", max(co(n, f"pi3 {b} KQ").get("peak", 0) for n in COH), e[0])
    for n, ev in zip((300, 500, 1000, 2000), e[1:]):
        check(f"6.5 pi3 {b} KQ N={n} ATE", co(n, f"pi3 {b} KQ").get("ate"), ev.split()[0])
        check(f"6.5 pi3 {b} KQ N={n} F5", co(n, f"pi3 {b} KQ").get("f5"), ev.split()[1])
for k, e in (("kf15", ("17.6 .488", "16.7 .501", "16.3 .484", "26.2 .424")),
             ("kf110", ("4.76 .744", "4.66 .734", "4.32 .754", "4.77 .811")),
             ("kf260", ("4.44 .743", "4.33 .731", "3.99 .752", "3.99 .809"))):
    for n, ev in zip((300, 500, 1000, 2000), e):
        check(f"6.6 {k} N={n} ATE", co(n, k).get("ate"), ev.split()[0])
        check(f"6.6 {k} N={n} F5", co(n, k).get("f5"), ev.split()[1])
if co(2000, "kf15"):
    P(f"  f7_controls check: kf15 N=2000 ATE = {co(2000, 'kf15')['ate']:.4f} cm (n={co(2000, 'kf15')['n']})")
for k, tn, e in (("kf15", "jake_v04_ctrl_kfinterp15_N2000_timing", "0.0013"),
                 ("kf110", "jake_v04_ctrl_kfinterp110_N2000_timing", "0.018"),
                 ("kf260", "jake_v04_ctrl_kfinterp260_N2000_timing", "0.091")):
    check(f"6.6 speed @2000 {k}", tsp(tn), e)
for k, e in (("pi3 10 KQ", ("2.39", "2.08", "1.74", "1.48")), ("pi3 16 KQ", ("2.09", "2.24", "1.74", "1.85")),
             ("pi3 6 KQ", ("2.50", "2.32", "3.53", "3.58")), ("kf15", ("6.41", "5.37", "6.10", "10.64"))):
    for n, ev in zip((300, 500, 1000, 2000), e):
        check(f"6.8 |drift| {k} N={n}", co(n, k).get("adrift"), ev)
for k, e in (("pi3 full", "2.09"), ("VGGT* full", "3.80"), ("FastVGGT full", "4.02")):
    check(f"6.8 |drift| {k} @300", co(300, k).get("adrift"), e)
for b in (10, 16, 6):
    for n in (300, 500, 1000, 2000):
        a = co(n, f"pi3 {b} KQ")
        if a.get("adrift_med") is not None:
            P(f"  pi3 {b} KQ N={n}: |drift| mean {a['adrift']:.2f} median {a['adrift_med']:.2f} max {a['adrift_max']:.2f} "
              f"(n={a['drift_n']})")
for b, e in ((6, ("0.32", "0.128")), (10, ("0.60", "0.186")), (16, ("0.88", "0.239"))):
    check(f"6.4 speed pi3 {b} KQ", tsp(f"jake_v04_b1_b{b}_KQ_N500_timing"), e[0])
    check(f"6.4 speed pi3 {b} KMQ", tsp(f"jake_v04_b1_b{b}_KMQ_N500_timing"), e[1])
    kq, kmq = tsp(f"jake_v04_b1_b{b}_KQ_N500_timing"), tsp(f"jake_v04_b1_b{b}_KMQ_N500_timing")
    check(f"6.4 speed-up K+Q->K+M+Q {b}", kq / kmq if kq and kmq else None, {6: "2.5", 10: "3.2", 16: "3.7"}[b])
check("6.4 speed pi3 10 none", tsp("jake_v04_b1_b10_none_N500_timing"), "0.41")
check("6.4 speed pi3 16 none", tsp("jake_v04_b1_b16_none_N500_timing"), "0.73")
for b in (6, 10, 16):
    for n in (2000,):
        check(f"6.5 speed @2000 pi3 {b} KQ", tsp(f"jake_v04_b1_b{b}_KQ_N2000_timing"), {6: "0.33", 10: "0.65", 16: "1.01"}[b])

# ---------------------------------------------------------------- R1a: B2 9.2 cm / 49 scenes
P("\nR1a B2 VGGT* chunk @500: per run dir, and cohort variants")
for d in sorted(glob.glob(f"{ZR}/rtx6000/zhy_v03_chunk_N500*")):
    r = load([d], 500)
    if r:
        P(f"  {Path(d).name:28s} n={len(r):2d} mean ATE {np.mean([x['ate'] for x in r.values()]):.3f}  model {cfg(d).get('model')} "
          f"proto {cfg(d).get('protocol')} @{cfg(d).get('git_commit')}")
b2 = coh[500]["B2 chunk"]
for lab, sc in (("cohort 50", COH[500]), ("cohort minus scene0010_00", [s for s in COH[500] if s != "scene0010_00"]),
                ("cohort minus 0010 plus 0150 if present", [s for s in COH[500] if s != "scene0010_00"] + ["scene0150_00"])):
    a = agg(b2, sc)
    P(f"  {lab:40s} {fmt(a, ('n', 'ate', 'acc', 'f5', 'adrift', 'peak'))}")
all_b2 = load(Z("zhy_v03_chunk_N500*"), 500)
P(f"  all scenes Zilzil ran at 500: n={len(all_b2)} extra={sorted(set(all_b2) - set(COH[500]))} "
  f"mean ATE {np.mean([x['ate'] for x in all_b2.values()]):.3f}")
for tbl in (f"{ZR}/TABLE_rtx6000.md",):
    if Path(tbl).exists():
        P("  Zilzil TABLE_rtx6000.md lines with chunk @500:")
        for line in Path(tbl).read_text().splitlines():
            if "chunk" in line and "500" in line:
                P("   ", line[:200])

# ---------------------------------------------------------------- R1d CUT3R memory
P("\nR1d CUT3R/TTT3R: protocol offload runs vs Zilzil's cut3r runs")
for pat in Z("zhy_v03_cut3r_N500*", "cut3r", "ttt3r_offload") + J("rtx6000", "cut3r*") + J("rtx6000", "ttt3r*"):
    for d in sorted(glob.glob(pat)):
        c = cfg(d)
        for n in (300, 500, 1000, 2000):
            r = load([d], n)
            if r:
                a = agg(r, list(r))
                P(f"  {Path(d).name:40s} N={n:<5d} {fmt(a, ('n', 'peak', 'ate', 'acc', 'f5', 'adrift'))} spf(run) {a['spf_run']:.3f} "
                  f"model {c.get('model')} cpu_inputs {c.get('CAP_CPU_INPUTS')} proto {c.get('protocol')} @{c.get('git_commit')} "
                  f"{a['gpus']}")

# ---------------------------------------------------------------- audit + figure CSVs
with open(OUT / "audit.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["item", "brief", "json", "status"])
    w.writerows(AUDIT)
P("\nAUDIT vs PAPER_BRIEF.md: %d checks, %d mismatches, %d missing" % (
    len(AUDIT), sum(a[3] == "MISMATCH" for a in AUDIT), sum(a[3] == "MISSING" for a in AUDIT)))
for a in AUDIT:
    if a[3] != "ok":
        P(f"  {a[3]:8s} {a[0]:58s} brief {a[1]:>8s}  json {a[2]}")

# F-len: matched scenes per N across all plotted methods
LEN_M = ["CUT3R", "TTT3R", "InfV 1.2M", "B2 chunk", "pi3 6 KQ", "pi3 10 KQ", "kf15", "kf110"]
with open(OUT / "fig_len.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "N", "n_scenes_matched", "ate_cm", "acc_cm", "f5", "abs_drift_mean_cm", "abs_drift_median_cm",
                "n_cohort", "ate_cohort_cm"])
    for n in (300, 500, 1000, 2000):
        have = [k for k in LEN_M if coh[n].get(k)]
        matched = [s for s in COH[n] if all(s in coh[n][k] for k in have)]
        P(f"  F-len N={n}: matched {len(matched)} of {len(COH[n])} across {have}")
        for k in have + (["pi3 full", "VGGT* full"] if n == 300 else []):
            a, ac = agg(coh[n][k], matched), agg(coh[n][k], COH[n])
            if a:
                w.writerow([k, n, a["n"], f"{a['ate']:.4f}", f"{a['acc']:.4f}", f"{a['f5']:.4f}",
                            "" if a["adrift"] is None else f"{a['adrift']:.4f}",
                            "" if a["adrift_med"] is None else f"{a['adrift_med']:.4f}", ac["n"], f"{ac['ate']:.4f}"])
DRIFT_M = ["pi3 6 KQ", "pi3 10 KQ", "pi3 16 KQ", "kf15", "kf110", "kf260", "B2 chunk", "CUT3R", "TTT3R", "InfV 1.2M"]
with open(OUT / "fig_drift.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "N", "n_scenes", "abs_drift_mean_cm", "abs_drift_median_cm", "abs_drift_max_cm", "note"])
    for n in (300, 500, 1000, 2000):
        for k in DRIFT_M:
            a = agg(coh[n].get(k, {}), COH[n])
            if a and a["adrift"] is not None:
                note = ("mean inflated by scene0477_00; use median" if k == "pi3 6 KQ" and n >= 1000 else "")
                w.writerow([k, n, a["drift_n"], f"{a['adrift']:.4f}", f"{a['adrift_med']:.4f}", f"{a['adrift_max']:.4f}", note])
SPEED = {"pi3 6 Q": "b6_Q", "pi3 6 KQ": "b6_KQ", "pi3 6 MQ": "b6_MQ", "pi3 6 KMQ": "b6_KMQ"}
for b in (10, 16):
    for v in ("none", "K", "Q", "KQ", "M", "KM", "MQ", "KMQ"):
        SPEED[f"pi3 {b} {v}"] = f"b{b}_{v}"
with open(OUT / "fig_speed.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "budget_gib", "variant", "s_per_frame_rtx6000", "timing_run", "ate_cm_grid10", "acc_cm", "f5",
                "peak_gib_grid", "note", "ate_cm_g50", "n_g50"])
    for k, tag in SPEED.items():
        tn = f"jake_v04_b1_{tag}_N500_timing"
        a = gr(k)
        if a and tn in T:
            g = RES["g50full"].get(k) or {}
            w.writerow([k, k.split()[1], k.split()[2], f"{T[tn]['spf']:.4f}", tn, f"{a['ate']:.4f}", f"{a['acc']:.4f}",
                        f"{a['f5']:.4f}", f"{a['peak']:.3f}", "", f"{g['ate']:.4f}" if g else "", g.get("n", "")])
        else:
            P(f"  F-speed: no RTX timing or grid run for {k} ({tn})")
    for k, tn, note in (("B2 chunk", "zhy_v03_chunk_N500_timing", ""),
                        ("B2 KQ", "jake_v04_b2_KQ_N500_timing", ""),
                        ("B2 MQ", "jake_v04_b2_MQ_N500_timing", ""),
                        ("B2 KM", "jake_v04_b2_KM_N500_timing", ""),
                        ("pi3 10 KMQp", "jake_v04_r5_pi3_b10_KMQp_N500_timing", "R5 protected merging"),
                        ("B2 KMp", "jake_v04_r5_b2_KMp_N500_timing", "R5 protected merging"),
                        ("kf110", "jake_v04_ctrl_kfinterp110_N500_timing", ""),
                        ("kf260", "jake_v04_ctrl_kfinterp260_N500_timing", "")):
        a = gr(k) or {}
        g = RES["g50full"].get(k) or (co(500, k) if k.startswith("kf") else None) or {}
        if (a or g) and tn in T:
            w.writerow([k, "", k, f"{T[tn]['spf']:.4f}", tn, f"{a['ate']:.4f}" if a else "",
                        f"{a['acc']:.4f}" if a else "", f"{a['f5']:.4f}" if a else "", f"{a['peak']:.3f}" if a else "",
                        note, f"{g['ate']:.4f}" if g else "", g.get("n", "")])
        else:
            P(f"  F-speed: missing {k} ({tn})")
Path(OUT / "numbers.json").write_text(json.dumps(RES, indent=1, default=float))
P(f"\nwrote {OUT}/paper_numbers.txt numbers.json audit.csv fig_len.csv fig_drift.csv fig_speed.csv")
