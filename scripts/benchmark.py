#!/usr/bin/env python3

import subprocess
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
DATA_DIR   = SCRIPT_DIR / "data"
PLOT_DIR   = SCRIPT_DIR / "plots"
DATA_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)

BENCH = SCRIPT_DIR.parent / "build" / "bench"

T_FIXED = 400

METHODS = ["seq", "static", "dynamic", "omp"]

# ---------- helper ----------
def run_cmd(args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Error running {' '.join(args)}:", result.stderr.strip())
        return None
    return float(result.stdout.strip())


def seq(LAT, LON, T):
    return run_cmd([BENCH, "seq", str(LAT), str(LON), str(T)])


def static(LAT, LON, T, threads, ct, clat, clon):
    return run_cmd([BENCH, "static", str(LAT), str(LON), str(T),
                    str(threads), str(ct), str(clat), str(clon)])


def dynamic(LAT, LON, T, threads, ct, clat, clon, gran):
    return run_cmd([BENCH, "dynamic", str(LAT), str(LON), str(T),
                    str(threads), str(ct), str(clat), str(clon), str(gran)])


def omp(LAT, LON, T):
    return run_cmd([BENCH, "omp", str(LAT), str(LON), str(T)])


# ---------- Experiment 1: Time vs Size ----------
def exp_size():
    sizes = [100, 250, 500, 750, 1000]
    T = T_FIXED
    threads, ct, clat, clon, gran = 16, 2, 10, 10, 4

    rows = []
    for N in sizes:
        LAT, LON = N, N
        print(f"[Exp1] {LAT}x{LON}  T={T}")
        rows.append({
            "size": f"{LAT}x{LON}",
            "seq":     seq(LAT, LON, T),
            "static":  static(LAT, LON, T, threads, ct, clat, clon),
            "dynamic": dynamic(LAT, LON, T, threads, ct, clat, clon, gran),
            "omp":     omp(LAT, LON, T),
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp1_size.csv", index=False)

    fixed = f"T={T}  threads={threads}  ct={ct}  clat={clat}  clon={clon}  gran={gran}"
    plot_all(df, "size", "Grid Size (LAT x LON)", "Exp1: Time vs Size", fixed, "exp1.png")


# ---------- Experiment 2: Time vs Threads ----------
def exp_threads():
    # threads_list = [2, 4, 8, 16, 32]
    threads_list = [x for x in range(2,40,4)]
    LAT, LON, T = 1000, 1000, T_FIXED
    ct, clat, clon, gran = 2, 10, 10, 4

    # baseline (single measurement for flat lines)
    seq_val  = seq(LAT, LON, T)
    omp_val  = omp(LAT, LON, T)

    rows = []
    for th in threads_list:
        print(f"[Exp2] threads={th}")
        rows.append({
            "threads": th,
            "seq":     seq_val,
            "static":  static(LAT, LON, T, th, ct, clat, clon),
            "dynamic": dynamic(LAT, LON, T, th, ct, clat, clon, gran),
            "omp":     omp_val,
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp2_threads.csv", index=False)

    fixed = f"LAT={LAT}  LON={LON}  T={T}  ct={ct}  clat={clat}  clon={clon}  gran={gran}"
    plot_all(df, "threads", "Threads", "Exp2: Time vs Threads", fixed, "exp2.png")


# ---------- Experiment 3: Time vs Chunk Size (as % of data) ----------
def exp_chunk():
    # Chunk size expressed as a percentage of the data dimension.
    # T=400, LAT=1000, LON=1000
    #   1% → ct=4,  clat=10, clon=10  → 100×100×100 = 1 000 000 chunks
    #   5% → ct=20, clat=50, clon=50  →  20×20×20   =     8 000 chunks
    #  10% → ct=40, clat=100,clon=100 →  10×10×10   =     1 000 chunks
    #  15% → ct=60, clat=150,clon=150 →   7×7×7     ≈       343 chunks
    #  25% → ct=100,clat=250,clon=250 →   4×4×4     ≈        64 chunks
    # percentages = [1, 5, 10, 15, 25]
    percentages = [x for x in range(5,100,5)]
    LAT, LON, T = 1000, 1000, T_FIXED
    threads, gran = 16, 4

    seq_val = seq(LAT, LON, T)
    omp_val = omp(LAT, LON, T)

    rows = []
    for pct in percentages:
        ct   = max(1, int(round(T   * pct / 100)))
        clat = max(1, int(round(LAT * pct / 100)))
        clon = max(1, int(round(LON * pct / 100)))
        print(f"[Exp3] chunk={pct}%  →  ct={ct}, clat={clat}, clon={clon}")
        rows.append({
            "chunk_pct": pct,
            "seq":       seq_val,
            "static":    static(LAT, LON, T, threads, ct, clat, clon),
            "dynamic":   dynamic(LAT, LON, T, threads, ct, clat, clon, gran),
            "omp":       omp_val,
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp3_chunk.csv", index=False)

    fixed = f"LAT={LAT}  LON={LON}  T={T}  threads={threads}  gran={gran}"
    plot_all(df, "chunk_pct", "Chunk Size (% of data dimension)",
             "Exp3: Time vs Chunk Size", fixed, "exp3.png")


# ---------- Experiment 4: Time vs Granularity (as % of chunks/thread) ----------
def exp_granularity():
    # Chunk = 10% of data → ct=40, clat=100, clon=100 → 10×10×10 = 1 000 chunks
    # 16 threads → ~62 chunks/thread.
    # Granularity expressed as % of chunks/thread — how many chunks fetched per trip:
    #    1% → ~1  (very fine-grained, high queue contention)
    #    5% → ~3
    #   10% → ~6
    #   25% → ~15
    #   50% → ~31
    #  100% → ~62 (grab all at once ≈ static)
    gran_pcts = [x for x in range(5,100,5)]
    LAT, LON, T = 1000, 1000, T_FIXED
    threads, ct, clat, clon = 16, 40, 100, 100

    total_chunks = ((T + ct - 1) // ct) * ((LAT + clat - 1) // clat) * ((LON + clon - 1) // clon)
    chunks_per_thread = total_chunks / threads

    seq_val    = seq(LAT, LON, T)
    omp_val    = omp(LAT, LON, T)
    static_val = static(LAT, LON, T, threads, ct, clat, clon)

    rows = []
    for g_pct in gran_pcts:
        g = max(1, int(round(chunks_per_thread * g_pct / 100)))
        print(f"[Exp4] gran={g_pct}% → {g} chunks/fetch  (total={total_chunks}, cpt={chunks_per_thread:.1f})")
        rows.append({
            "gran_pct": g_pct,
            "seq":       seq_val,
            "static":    static_val,
            "dynamic":   dynamic(LAT, LON, T, threads, ct, clat, clon, g),
            "omp":       omp_val,
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp4_granularity.csv", index=False)

    fixed = f"LAT={LAT}  LON={LON}  T={T}  threads={threads}  ct={ct}  clat={clat}  clon={clon}"
    plot_all(df, "gran_pct", "Granularity (% of chunks/thread)",
             "Exp4: Time vs Granularity", fixed, "exp4.png")


# ---------- plot ----------
def plot_all(df, x_col, xlabel, title, fixed_info, filename):
    plt.figure(figsize=(9, 5))

    for method in METHODS:
        plt.plot(df[x_col], df[method], marker='o', linewidth=2, label=method)

    plt.xlabel(xlabel)
    plt.ylabel("Time (s)")
    plt.title(title, pad=20)
    plt.suptitle(fixed_info, fontsize=8, color='gray', y=0.97)
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(PLOT_DIR / filename, dpi=150)
    plt.close()


# ---------- main ----------
if __name__ == "__main__":
    exp_size()
    exp_threads()
    exp_chunk()
    exp_granularity()
    print("Done. Check plots/")
