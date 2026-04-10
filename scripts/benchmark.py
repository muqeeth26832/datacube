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
    threads_list = [2, 4, 8, 16, 32]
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


# ---------- Experiment 3: Time vs Chunk Volume ----------
def exp_chunk():
    sizes = [10, 20, 30, 40, 50]
    LAT, LON, T = 1000, 1000, T_FIXED
    threads, ct, gran = 16, 2, 4

    seq_val = seq(LAT, LON, T)
    omp_val = omp(LAT, LON, T)

    rows = []
    for s in sizes:
        print(f"[Exp3] chunk={s}")
        rows.append({
            "chunk_size": s,
            "seq":     seq_val,
            "static":  static(LAT, LON, T, threads, ct, s, s),
            "dynamic": dynamic(LAT, LON, T, threads, ct, s, s, gran),
            "omp":     omp_val,
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp3_chunk.csv", index=False)

    fixed = f"LAT={LAT}  LON={LON}  T={T}  threads={threads}  ct={ct}  gran={gran}"
    plot_all(df, "chunk_size", "Chunk Size", "Exp3: Time vs Chunk", fixed, "exp3.png")


# ---------- Experiment 4: Time vs Granularity ----------
def exp_granularity():
    grans = [1, 2, 4, 6, 8, 10]
    LAT, LON, T = 1000, 1000, T_FIXED
    threads, ct, clat, clon = 16, 2, 10, 10

    seq_val   = seq(LAT, LON, T)
    omp_val   = omp(LAT, LON, T)
    static_val = static(LAT, LON, T, threads, ct, clat, clon)

    rows = []
    for g in grans:
        print(f"[Exp4] gran={g}")
        rows.append({
            "granularity": g,
            "seq":     seq_val,
            "static":  static_val,
            "dynamic": dynamic(LAT, LON, T, threads, ct, clat, clon, g),
            "omp":     omp_val,
        })

    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR / "exp4_granularity.csv", index=False)

    fixed = f"LAT={LAT}  LON={LON}  T={T}  threads={threads}  ct={ct}  clat={clat}  clon={clon}"
    plot_all(df, "granularity", "Granularity", "Exp4: Time vs Granularity", fixed, "exp4.png")


# ---------- plot ----------
def plot_all(df, x_col, xlabel, title, fixed_info, filename):
    plt.figure(figsize=(9, 5))

    for method in METHODS:
        plt.plot(df[x_col], df[method], marker='o', linewidth=2, label=method)

    plt.xlabel(xlabel)
    plt.ylabel("Time (s)")
    plt.title(title)
    plt.suptitle(fixed_info, fontsize=8, color='gray', y=0.90)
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
