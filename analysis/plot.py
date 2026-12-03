"""Figuras y tablas de la réplica (results/mp-cpu, results/mp-gpu)."""
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

BENCHES = [  # (nombre en gbench, título como en el paper)
    ("DotProduct", "Dot Product"),
    ("Reduce", "Reduce"),
    ("Inclusive_Scan", "Inclusive Scan"),
    ("BlackScholes", "Black Scholes"),
    ("Stream_Triad", "Stream Triad"),
]


def load(path):
    """{nombre_base: {'ms': mediana real_time, 'gbs': mediana GB/s}}"""
    out = {}
    if not path.exists():
        return out
    for b in json.loads(path.read_text())["benchmarks"]:
        if b.get("aggregate_name") != "median":
            continue
        name = b["name"].split("/")[0]
        out[name] = {"ms": b["real_time"], "gbs": b.get("bytes_per_second", 0) / 1e9}
    return out


# --------------------------------------------------------------------------
# Fig. 2 (análogo): strong scaling de mp en CPU
# --------------------------------------------------------------------------
cpu_dir = RES / "mp-cpu"
ranks = sorted(int(p.stem[2:]) for p in cpu_dir.glob("np*.json"))
cpu = {np_: load(cpu_dir / f"np{np_}.json") for np_ in ranks}
onedpl_cpu = load(cpu_dir / "onedpl.json")

md = ["# Resultados de la replicación escalada\n"]
if ranks:
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    axes = axes.ravel()
    md.append("## mp (mhp) en CPU: strong scaling, 2^27 elementos\n")
    md.append("Speedup = t(1 rank) / t(n ranks). `oneDPL` = oneDPL SYCL sobre toda la CPU (24 hilos).\n")
    md.append("| Benchmark | " + " | ".join(f"{r} rk" for r in ranks) + " | oneDPL CPU |")
    md.append("|---" * (len(ranks) + 2) + "|")
    for ax, (key, title) in zip(axes, BENCHES):
        name = f"{key}_DR"
        rs = [r for r in ranks if name in cpu[r]]
        if not rs or 1 not in rs:
            ax.set_visible(False)
            continue
        t1 = cpu[1][name]["ms"]
        if key == "Stream_Triad":  # el paper grafica ancho de banda para Stream
            ys = [cpu[r][name]["gbs"] for r in rs]
            ax.plot(rs, ys, "o-", color="tab:orange", label="mp (DR)")
            ax.plot(rs, [ys[0] * r for r in rs], "--", color="gray", label="escalado perfecto")
            ax.set_ylabel("Ancho de banda (GB/s)")
            md.append(f"| {title} (GB/s) | " + " | ".join(f"{y:.1f}" for y in ys) + " | – |")
        else:
            sp = [t1 / cpu[r][name]["ms"] for r in rs]
            ax.plot(rs, sp, "o-", color="tab:orange", label="mp (DR)")
            ax.plot(rs, rs, "--", color="gray", label="escalado perfecto")
            ref = onedpl_cpu.get(f"{key}_Reference")
            dpl = t1 / ref["ms"] if ref else None
            if dpl:
                ax.axhline(dpl, color="tab:green", ls=":", label="oneDPL CPU (24 hilos)")
            ax.set_ylabel("Speedup vs 1 rank")
            md.append(f"| {title} | " + " | ".join(f"{s:.2f}" for s in sp)
                      + (f" | {dpl:.2f} |" if dpl else " | – |"))
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(rs, [str(r) for r in rs])
        ax.set_xlabel("Ranks MPI (núcleos de CPU)")
        ax.set_title(f"{title} (2^27 elementos)")
        ax.axvline(8.5, color="lightgray", lw=0.8)  # 1-8: núcleos P, 9-16: núcleos E
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    # Panel 6: tiempos absolutos (para ver la saturación de ancho de banda)
    ax = axes[5]
    for key, title in BENCHES[:4]:
        name = f"{key}_DR"
        rs = [r for r in ranks if name in cpu[r]]
        if rs:
            ax.plot(rs, [cpu[r][name]["gbs"] for r in rs], "o-", label=title)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ranks, [str(r) for r in ranks])
    ax.set_xlabel("Ranks MPI (núcleos de CPU)")
    ax.set_ylabel("Ancho de banda efectivo (GB/s)")
    ax.set_title("Saturación del bus de memoria")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle("Distributed ranges (mp/mhp) — strong scaling en i7-13700F "
                 "(línea vertical: núcleos P | núcleos E)")
    fig.tight_layout()
    fig.savefig(FIG / "fig2_mp_cpu_scaling.png", dpi=150)
    md.append("")

# --------------------------------------------------------------------------
# Tabla 2 (análogo): DR vs oneDPL en una sola GPU (RTX 4070 Ti)
# --------------------------------------------------------------------------
gpu = load(RES / "mp-gpu" / "np1.json")
gpu2 = load(RES / "mp-gpu" / "np2.json")
if gpu:
    stream = gpu.get("Stream_Copy_DR", {}).get("gbs")
    rows = []
    md.append("## mp (mhp) en una RTX 4070 Ti, 2^27 elementos\n")
    md.append(f"STREAM Copy (DR) = **{stream:.0f} GB/s** (pico teórico de la 4070 Ti: 504 GB/s).\n")
    md.append("| Benchmark | DR (GB/s) | oneDPL (GB/s) | DR/oneDPL | DR % STREAM | oneDPL % STREAM | DR 2 ranks (GB/s) |")
    md.append("|---|---|---|---|---|---|---|")
    for key, title in BENCHES[:3]:  # Black Scholes no compila con CUDA (std::log)
        dr, ref = gpu.get(f"{key}_DR"), gpu.get(f"{key}_Reference")
        if not dr or not ref:
            continue
        two = gpu2.get(f"{key}_DR", {}).get("gbs")
        rows.append((title, dr["gbs"], ref["gbs"]))
        md.append(f"| {title} | {dr['gbs']:.0f} | {ref['gbs']:.0f} | {dr['gbs'] / ref['gbs']:.2f} | "
                  f"{100 * dr['gbs'] / stream:.0f}% | {100 * ref['gbs'] / stream:.0f}% | "
                  + (f"{two:.0f} |" if two else "– |"))
    fig, ax = plt.subplots(figsize=(7, 4))
    xs = range(len(rows))
    ax.bar([x - 0.2 for x in xs], [r[1] for r in rows], 0.4, label="distributed ranges (mp)", color="tab:orange")
    ax.bar([x + 0.2 for x in xs], [r[2] for r in rows], 0.4, label="oneDPL (1 GPU)", color="tab:green")
    ax.axhline(stream, color="gray", ls="--", label=f"STREAM Copy ({stream:.0f} GB/s)")
    ax.set_xticks(list(xs), [r[0] for r in rows])
    ax.set_ylabel("Ancho de banda (GB/s)")
    ax.set_title("RTX 4070 Ti, 2^27 elementos — DR vs oneDPL")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "tabla2_mp_gpu.png", dpi=150)

(FIG / "resumen.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
