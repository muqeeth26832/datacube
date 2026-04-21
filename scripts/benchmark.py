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

BENCH = SCRIPT_DIR / "bench"   # your binary


# ---------- helper ----------
def run_cmd(args):
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        print("Error:", result.stderr)
        return None
    return float(result.stdout.strip())


# ---------- Experiment 1: Time vs Size ----------
def exp_size():
    LAT_vals = [1000, 2000, 3000, 4000, 5000]
    LON = 1000
    T = 4

    rows = []

    for LAT in LAT_vals:
        print(f"[Exp1] LAT={LAT}")

        seq = run_cmd([BENCH, "seq", str(LAT), str(LON), str(T)])
        static = run_cmd([BENCH, "static", str(LAT), str(LON), str(T),
                          "16", "2", "10", "10"])
        dynamic = run_cmd([BENCH, "dynamic", str(LAT), str(LON), str(T),
                           "16", "2", "10", "10", "4"])
        omp = run_cmd([BENCH, "omp", str(LAT), str(LON), str(T)])

        rows.append({
            "size": LAT,
            "seq": seq,
            "static": static,
            "dynamic": dynamic,
            "omp": omp
        })

    df = pd.DataFrame(rows)
    csv_path = DATA_DIR / "exp1_size.csv"
    df.to_csv(csv_path, index=False)
    plot(df, "size", "Grid Size", "Exp1: Time vs Size", "exp1.png")


# ---------- Experiment 2: Threads ----------
def exp_threads():
    threads_list = [2, 4, 8, 16, 32]

    LAT = 1000
    LON = 1000
    T = 4

    rows = []

    for th in threads_list:
        print(f"[Exp2] threads={th}")

        static = run_cmd([BENCH, "static", str(LAT), str(LON), str(T),
                          str(th), "2", "10", "10"])
        dynamic = run_cmd([BENCH, "dynamic", str(LAT), str(LON), str(T),
                           str(th), "2", "10", "10", "4"])

        rows.append({
            "threads": th,
            "static": static,
            "dynamic": dynamic
        })

    df = pd.DataFrame(rows)
    csv_path = DATA_DIR / "exp2_threads.csv"
    df.to_csv(csv_path, index=False)
    plot(df, "threads", "Threads", "Exp2: Time vs Threads", "exp2.png")


# ---------- Experiment 3: Chunk Volume ----------
def exp_chunk():
    sizes = [10, 20, 30, 40, 50]

    LAT = 1000
    LON = 1000
    T = 4

    rows = []

    for s in sizes:
        print(f"[Exp3] chunk={s}")

        static = run_cmd([BENCH, "static", str(LAT), str(LON), str(T),
                          "16", "2", str(s), str(s)])
        dynamic = run_cmd([BENCH, "dynamic", str(LAT), str(LON), str(T),
                           "16", "2", str(s), str(s), "4"])

        rows.append({
            "chunk_size": s,
            "static": static,
            "dynamic": dynamic
        })

    df = pd.DataFrame(rows)
    csv_path = DATA_DIR / "exp3_chunk.csv"
    df.to_csv(csv_path, index=False)
    plot(df, "chunk_size", "Chunk Size", "Exp3: Time vs Chunk", "exp3.png")


# ---------- Experiment 4: Granularity ----------
def exp_granularity():
    grans = [1, 2, 4, 6, 8, 10]

    LAT = 1000
    LON = 1000
    T = 4

    rows = []

    for g in grans:
        print(f"[Exp4] gran={g}")

        dynamic = run_cmd([BENCH, "dynamic", str(LAT), str(LON), str(T),
                           "16", "2", "10", "10", str(g)])

        rows.append({
            "counter": g,
            "dynamic": dynamic
        })

    df = pd.DataFrame(rows)
    csv_path = DATA_DIR / "exp4_counter.csv"
    df.to_csv(csv_path, index=False)
    plot(df, "counter", "Granularity", "Exp4: Time vs Counter", "exp4.png")


# ---------- plot ----------
def plot(df, x_col, xlabel, title, filename):
    plt.figure()

    for col in df.columns:
        if col != x_col:
            plt.plot(df[x_col], df[col], marker='o', label=col)

    plt.xlabel(xlabel)
    plt.ylabel("Time (s)")
    plt.title(title)
    plt.legend()
    plt.grid()

    plt.savefig(PLOT_DIR / filename)
    plt.close()


# ---------- main ----------
if __name__ == "__main__":
    exp_size()
    exp_threads()
    exp_chunk()
    exp_granularity()

    print("Done. Check plots/")
