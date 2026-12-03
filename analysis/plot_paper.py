"""Figuras del paper y resumen numérico (results/propuesta).

Uso: python3 analysis/plot_paper.py
"""
import csv
import json
import pathlib
import re
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
    "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "pdf.fonttype": 42, "font.family": "serif",
})

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "propuesta"
OUT = ROOT / "paper" / "figs"
OUT.mkdir(parents=True, exist_ok=True)
ROUNDS = sorted(p.name for p in RES.glob("r[1-9]") if (p / "C1.json").exists())

CONFIGS = [
    ("C1", "C1: 16 uniforme", "#9e9e9e"),
    ("C2", "C2: 8 solo P", "#5b8db8"),
    ("C3m", "C3: ponderado, calib. memoria", "#e8a33d"),
    ("C3c", "C3': ponderado, calib. cómputo", "#c0392b"),
    ("C4", "C4: ponderado, calib. individual", "#7f6aa8"),
]
BENCHES = [("Stream_Triad", "Stream\nTriad"), ("DotProduct", "Dot\nProduct"),
           ("Reduce", "Reduce"), ("Inclusive_Scan", "Inclusive\nScan"),
           ("BlackScholes", "Black\nScholes"), ("Compute", "Cómputo\n(64 FMA)")]
KERNELS = [("triad", "triad\n(memoria)"), ("reduce", "reduce\n(memoria)"), ("compute", "cómputo")]


def load(rnd, name):
    out = {}
    p = RES / rnd / f"{name}.json"
    if p.exists():
        for b in json.loads(p.read_text())["benchmarks"]:
            if b.get("aggregate_name") == "median":
                out[b["name"].split("/")[0].removesuffix("_DR")] = b["real_time"]
    return out


T = {r: {c: load(r, c) for c in ["base", "C1", "C2", "C3m", "C3c", "C4", "H4orig", "H4eq"]}
     for r in ROUNDS}


def agg(vals):
    vals = [v for v in vals if v is not None]
    return st.median(vals), min(vals), max(vals)


def time_of(cfg, bench):
    return agg([T[r][cfg].get(bench) for r in ROUNDS])


def speedup_of(cfg, bench):
    return agg([T[r]["base"][bench] / T[r][cfg][bench] for r in ROUNDS
                if bench in T[r][cfg] and bench in T[r]["base"]])


def style(ax):
    ax.grid(axis="y", alpha=0.3, linewidth=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


w = 0.8 / len(CONFIGS)

# ---------------- speedup
fig, ax = plt.subplots(figsize=(7.0, 2.05))
for ci, (ck, label, color) in enumerate(CONFIGS):
    xs, ys, lo, hi = [], [], [], []
    for bi, (bk, _) in enumerate(BENCHES):
        m, a, b = speedup_of(ck, bk)
        xs.append(bi + (ci - (len(CONFIGS) - 1) / 2) * w)
        ys.append(m), lo.append(m - a), hi.append(b - m)
    ax.bar(xs, ys, w, color=color, label=label, linewidth=0,
           yerr=[lo, hi], error_kw=dict(lw=0.6, capsize=1.2, ecolor="#333"))
ax.set_xticks(range(len(BENCHES)), [b[1] for b in BENCHES])
ax.set_ylabel("Speedup vs. 1 proceso")
ax.set_xlim(-0.55, len(BENCHES) - 0.45)
style(ax)
ax.legend(ncol=3, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=6)
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "speedup.pdf")

# ---------------- desbalance
lam = {}  # (cfg, kernel) -> [lambda por ronda]
tot = {}
for r in ROUNDS:
    for row in csv.reader((RES / r / "desbalance.csv").open()):
        _, label, _, kernel, lam_pct, total, *_ = row
        lam.setdefault((label, kernel), []).append(float(lam_pct))
        tot.setdefault((label, kernel), []).append(float(total))
fig, ax = plt.subplots(figsize=(3.33, 1.75))
for ci, (ck, label, color) in enumerate(CONFIGS):
    xs, ys, lo, hi = [], [], [], []
    for ki, (k, _) in enumerate(KERNELS):
        m, a, b = agg(lam[(ck, k)])
        xs.append(ki + (ci - (len(CONFIGS) - 1) / 2) * w)
        ys.append(m), lo.append(m - a), hi.append(b - m)
    ax.bar(xs, ys, w, color=color, label=label, linewidth=0,
           yerr=[lo, hi], error_kw=dict(lw=0.6, capsize=1.2, ecolor="#333"))
ax.set_xticks(range(len(KERNELS)), [k[1] for k in KERNELS])
ax.set_ylabel("Desbalance $\\lambda$ (%)")
style(ax)
ax.legend(fontsize=5.5, frameon=False, loc="upper left")
fig.tight_layout(pad=0.3)
fig.savefig(OUT / "desbalance.pdf")

# ---------------- tiempo local por proceso (ronda mediana por proceso)
rt = {}  # (cfg, kernel, rank) -> [ms]
for r in ROUNDS:
    p = RES / r / "rank_times.csv"
    for row in csv.reader(p.open()):
        _, label, kernel, rank, seg, ms = row
        rt.setdefault((label, kernel, int(rank)), []).append(float(ms))
panels = [("compute", [("C1", "C1: uniforme"), ("C3c", "C3': ponderado (cómputo)")], "Cómputo"),
          ("triad", [("C1", "C1: uniforme"), ("C4", "C4: ponderado (individual)")], "Triad (memoria)")]
fig, axes = plt.subplots(1, 2, figsize=(3.33, 1.55), sharey=False)
for ax, (kernel, cfgs, title) in zip(axes, panels):
    ranks = range(16)
    for j, (ck, lab) in enumerate(cfgs):
        vals = [st.median(rt[(ck, kernel, r)]) for r in ranks]
        ax.plot(list(ranks), vals, "o-" if j else "s--", ms=2.2, lw=0.8,
                color="#9e9e9e" if ck == "C1" else ("#c0392b" if ck == "C3c" else "#7f6aa8"),
                label=lab)
    ax.axvspan(7.5, 15.5, color="#5b8db8", alpha=0.08, lw=0)
    ax.text(3.5, 0.02, "núcleos P", transform=ax.get_xaxis_transform(), ha="center", fontsize=5.5)
    ax.text(11.5, 0.02, "núcleos E", transform=ax.get_xaxis_transform(), ha="center", fontsize=5.5)
    ax.set_title(title, pad=2)
    ax.set_xlabel("Proceso (rank)")
    ax.set_xticks([0, 4, 8, 12, 15])
    ax.set_ylim(bottom=0)
    style(ax)
    if kernel == "compute":  # zona libre: arriba a la izquierda
        ax.legend(fontsize=5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.97))
    else:                    # zona libre: abajo
        ax.legend(fontsize=5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.08))
axes[0].set_ylabel("Tiempo local $L_i$ (ms)")
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(OUT / "por_proceso.pdf")

# ---------------- resumen numérico
md = [f"# Resumen de {len(ROUNDS)} rondas ({', '.join(ROUNDS)}): mediana [mín, máx]\n"]
md.append("## Tiempo (ms)\n")
md.append("| Benchmark | base | " + " | ".join(c[0] for c in CONFIGS) + " |")
md.append("|---" * (len(CONFIGS) + 2) + "|")
for bk, bl in BENCHES:
    cells = []
    for ck in ["base"] + [c[0] for c in CONFIGS]:
        m, a, b = time_of(ck, bk)
        cells.append(f"{m:.1f} [{a:.1f}, {b:.1f}]")
    md.append(f"| {bl.replace(chr(10), ' ')} | " + " | ".join(cells) + " |")

md.append("\n## Mejora (mediana de las razones por ronda)\n")
md.append("| Benchmark | C3 vs C1 | C3' vs C1 | C4 vs C1 | C3' vs C2 | C4 vs C2 | C3 vs C2 |")
md.append("|---|---|---|---|---|---|---|")
for bk, bl in BENCHES:
    def rel(a, b):
        vals = [T[r][b][bk] / T[r][a][bk] - 1 for r in ROUNDS]
        m, lo, hi = agg(vals)
        return f"{100*m:+.0f} % [{100*lo:+.0f}, {100*hi:+.0f}]"
    md.append(f"| {bl.replace(chr(10), ' ')} | {rel('C3m','C1')} | {rel('C3c','C1')} | {rel('C4','C1')} | {rel('C3c','C2')} | {rel('C4','C2')} | {rel('C3m','C2')} |")

md.append("\n## Speedup frente a 1 proceso\n")
for bk, bl in BENCHES:
    md.append(f"- {bl.replace(chr(10), ' ')}: " + ", ".join(
        f"{ck} {speedup_of(ck, bk)[0]:.2f}" for ck, *_ in CONFIGS))

md.append("\n## Desbalance lambda (%)\n")
md.append("| Config | " + " | ".join(k for k, _ in KERNELS) + " |")
md.append("|---|---|---|---|")
for ck, *_ in CONFIGS:
    md.append(f"| {ck} | " + " | ".join(
        "{:.1f} [{:.1f}, {:.1f}]".format(*agg(lam[(ck, k)])) for k, _ in KERNELS) + " |")

# variabilidad dentro de una ronda (CV de google-benchmark)
cvs = []
for r in ROUNDS:
    for ck in [c[0] for c in CONFIGS]:
        p = RES / r / f"{ck}.json"
        for b in json.loads(p.read_text())["benchmarks"]:
            if b.get("aggregate_name") == "cv":
                cvs.append(b["real_time"])
md.append(f"\nCV de las 5 repeticiones dentro de cada corrida: mediana {100*st.median(cvs):.1f} %, máximo {100*max(cvs):.1f} %\n")

# pesos y tiempo de calibración (de los logs de mp-bench)
md.append("## Calibración (de logs/fase5_rN.txt)\n")
calib, shares = {}, {}
for r in ROUNDS:
    log = ROOT / "logs" / f"fase5_{r}.txt"
    cur = None
    for line in log.read_text(errors="ignore").splitlines():
        m = re.match(r"== (\w+):", line)
        if m:
            cur = m.group(1)
        m = re.search(r"calibración ([\d.]+) ms, parte de cada proceso: (.*)", line)
        if m and cur in ("C3m", "C3c", "C4"):
            calib.setdefault(cur, []).append(float(m.group(1)))
            parts = [float(x) for x in m.group(2).split()]
            shares.setdefault(cur, []).append(
                (st.mean(parts[:8]), st.mean(parts[8:]), st.mean(parts[:8]) / st.mean(parts[8:])))
for ck in ("C3m", "C3c", "C4"):
    if ck in calib:
        p_share = st.median(s[0] for s in shares[ck])
        e_share = st.median(s[1] for s in shares[ck])
        ratio = agg([s[2] for s in shares[ck]])
        md.append(f"- {ck}: calibración {st.median(calib[ck]):.0f} ms "
                  f"[{min(calib[ck]):.0f}, {max(calib[ck]):.0f}]; parte P {100*p_share:.1f} %, "
                  f"parte E {100*e_share:.1f} %, razón P/E {ratio[0]:.2f} [{ratio[1]:.2f}, {ratio[2]:.2f}]")

md.append("\n## H4: original vs nuevo con pesos iguales (16 procesos)\n")
for bk, bl in BENCHES:
    vals = [T[r]["H4eq"][bk] / T[r]["H4orig"][bk] - 1 for r in ROUNDS
            if bk in T[r]["H4orig"] and bk in T[r]["H4eq"]]
    if vals:
        m, lo, hi = agg(vals)
        md.append(f"- {bl.replace(chr(10), ' ')}: {100*m:+.2f} % [{100*lo:+.2f}, {100*hi:+.2f}]")

(RES / "resumen_rondas.md").write_text("\n".join(md) + "\n")
print("\n".join(md))

# ---------------- escalado 1..16 procesos (uniforme vs ponderado)
ESC = RES / "escalado"
if (ESC / "uniform_np1.json").exists():
    def esc_load(w, np_):
        out = {}
        p = ESC / f"{w}_np{np_}.json"
        if p.exists():
            for b in json.loads(p.read_text())["benchmarks"]:
                if b.get("aggregate_name") == "median":
                    out[b["name"].split("/")[0].removesuffix("_DR")] = b["real_time"]
        return out
    nps = [1, 2, 4, 6, 8, 10, 12, 14, 16]
    E = {(w, n): esc_load(w, n) for w in ("uniform", "calibrate") for n in nps}
    fig, axes = plt.subplots(1, 3, figsize=(3.33, 1.45))
    esc_md = ["\n## Escalado 1..16 (speedup vs 1 proceso; uniforme / ponderado)\n"]
    for ax, (bk, title) in zip(axes, [("Stream_Triad", "Stream Triad"),
                                      ("DotProduct", "Dot Product"),
                                      ("Compute", "Cómputo")]):
        t1 = E[("uniform", 1)][bk]
        for w, lab, sty, col in [("uniform", "uniforme", "s--", "#9e9e9e"),
                                 ("calibrate", "ponderado", "o-", "#c0392b")]:
            xs = [n for n in nps if bk in E[(w, n)]]
            ys = [t1 / E[(w, n)][bk] for n in xs]
            ax.plot(xs, ys, sty, ms=2, lw=0.8, color=col, label=lab)
            esc_md.append(f"- {title} {lab}: " + ", ".join(f"{n}:{y:.2f}" for n, y in zip(xs, ys)))
        ax.axvspan(8.5, 16.5, color="#5b8db8", alpha=0.08, lw=0)
        ax.set_title(title, pad=2)
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_xlim(0.5, 16.5)
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Procesos")
        style(ax)
    axes[0].set_ylabel("Speedup")
    axes[0].legend(fontsize=5, frameon=False, loc="lower right")
    fig.tight_layout(pad=0.25, w_pad=0.4)
    fig.savefig(OUT / "escalado.pdf")
    with (RES / "resumen_rondas.md").open("a") as f:
        f.write("\n".join(esc_md) + "\n")
    print("\n".join(esc_md))
