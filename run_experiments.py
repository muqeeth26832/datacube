#!/usr/bin/env python3
"""
Comprehensive experiment runner for datacube performance analysis.
Compares performance of different algorithms on normal vs skewed data distributions.
"""

import subprocess
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json
from dataclasses import dataclass
from typing import List, Dict, Tuple
import time
import sys

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
BUILD_DIR = PROJECT_ROOT / "build"
DATA_DIR = SCRIPT_DIR / "data"
PLOT_DIR = SCRIPT_DIR / "plots"

# Ensure directories exist
DATA_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)

BENCH_BINARY = BUILD_DIR / "bench_exp"

@dataclass
class ExperimentResult:
    """Store a single experiment result"""
    time_sec: float
    result_val: float
    mode: str
    dist_type: str
    size: int = None
    threads: int = None
    chunk_size: int = None
    granularity: int = None

class ExperimentRunner:
    """Manages experiment execution and data collection"""
    
    def __init__(self, bench_binary_path):
        if not bench_binary_path.exists():
            raise FileNotFoundError(f"Binary not found: {bench_binary_path}")
        self.binary = str(bench_binary_path)
    
    def run_experiment(self, mode: str, lat: int, lon: int, t: int, 
                      dist_type: str, threads: int = None,
                      chunk_t: int = None, chunk_lat: int = None,
                      chunk_lon: int = None, granularity: int = None,
                      seed: int = 42) -> ExperimentResult:
        """
        Run a single experiment with the C++ binary
        
        Args:
            mode: seq, static, dynamic, omp
            lat, lon, t: datacube dimensions
            dist_type: uniform, gaussian, skewed, clustered, linear, sinusoidal
            threads: number of threads (for static/dynamic)
            chunk_t, chunk_lat, chunk_lon: chunk sizes
            granularity: granularity parameter for dynamic scheduling
            seed: random seed
        """
        
        # Build command
        cmd = [self.binary, mode, str(lat), str(lon), str(t), dist_type, str(seed)]
        
        if mode == "static":
            if any(x is None for x in [threads, chunk_t, chunk_lat, chunk_lon]):
                raise ValueError(f"static mode requires threads and chunk sizes")
            cmd.extend([str(threads), str(chunk_t), str(chunk_lat), str(chunk_lon)])
        
        elif mode == "dynamic":
            if any(x is None for x in [threads, chunk_t, chunk_lat, chunk_lon, granularity]):
                raise ValueError(f"dynamic mode requires threads, chunk sizes, and granularity")
            cmd.extend([str(threads), str(chunk_t), str(chunk_lat), str(chunk_lon), str(granularity)])
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode != 0:
                print(f"Error running experiment: {' '.join(cmd)}")
                print(f"stderr: {result.stderr}")
                return None
            
            # Parse output: time,result,mode,dist_type
            parts = result.stdout.strip().split(',')
            if len(parts) < 4:
                print(f"Unexpected output format: {result.stdout}")
                return None
            
            return ExperimentResult(
                time_sec=float(parts[0]),
                result_val=float(parts[1]),
                mode=parts[2],
                dist_type=parts[3],
                size=lat,
                threads=threads,
                chunk_size=chunk_lat,  # Use lat chunk as representative size
                granularity=granularity
            )
        
        except subprocess.TimeoutExpired:
            print(f"Timeout: {' '.join(cmd)}")
            return None
        except Exception as e:
            print(f"Exception: {e}")
            return None

def exp1_size_vs_performance():
    """Experiment 1: Compare performance vs datacube size for different distributions"""
    print("\n" + "="*70)
    print("EXPERIMENT 1: Size vs Performance (Normal vs Skewed)")
    print("="*70)
    
    runner = ExperimentRunner(BENCH_BINARY)
    
    sizes = [100, 200, 400, 600, 800, 1000]
    lon = 100
    t = 4
    modes = ["seq", "omp"]
    dist_types = ["gaussian", "skewed"]
    
    results = []
    
    for size in sizes:
        print(f"\n[Exp1] Processing size LAT={size}")
        for dist in dist_types:
            for mode in modes:
                result = runner.run_experiment(
                    mode=mode, lat=size, lon=lon, t=t,
                    dist_type=dist
                )
                if result:
                    results.append({
                        'size': size,
                        'mode': mode,
                        'dist_type': dist,
                        'time': result.time_sec,
                        'result': result.result_val
                    })
                    print(f"  {mode:6} {dist:10} - {result.time_sec:.6f}s")
    
    df = pd.DataFrame(results)
    csv_path = DATA_DIR / "exp1_size.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    return df

def exp2_threads_comparison():
    """Experiment 2: Compare different thread counts"""
    print("\n" + "="*70)
    print("EXPERIMENT 2: Threads Comparison (Normal vs Skewed)")
    print("="*70)
    
    runner = ExperimentRunner(BENCH_BINARY)
    
    thread_counts = [2, 4, 8, 16]
    lat, lon, t = 500, 500, 4
    chunk_t, chunk_lat, chunk_lon = 2, 50, 50
    granularity = 4
    dist_types = ["gaussian", "skewed"]
    
    results = []
    
    for threads in thread_counts:
        print(f"\n[Exp2] Processing threads={threads}")
        for dist in dist_types:
            # Static
            result = runner.run_experiment(
                mode="static", lat=lat, lon=lon, t=t,
                dist_type=dist, threads=threads,
                chunk_t=chunk_t, chunk_lat=chunk_lat, chunk_lon=chunk_lon
            )
            if result:
                results.append({
                    'threads': threads,
                    'mode': 'static',
                    'dist_type': dist,
                    'time': result.time_sec
                })
                print(f"  static {dist:10} - {result.time_sec:.6f}s")
            
            # Dynamic
            result = runner.run_experiment(
                mode="dynamic", lat=lat, lon=lon, t=t,
                dist_type=dist, threads=threads,
                chunk_t=chunk_t, chunk_lat=chunk_lat, chunk_lon=chunk_lon,
                granularity=granularity
            )
            if result:
                results.append({
                    'threads': threads,
                    'mode': 'dynamic',
                    'dist_type': dist,
                    'time': result.time_sec
                })
                print(f"  dynamic {dist:10} - {result.time_sec:.6f}s")
    
    df = pd.DataFrame(results)
    csv_path = DATA_DIR / "exp2_threads.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    return df

def exp3_chunk_size():
    """Experiment 3: Chunk size sensitivity"""
    print("\n" + "="*70)
    print("EXPERIMENT 3: Chunk Size (Normal vs Skewed)")
    print("="*70)
    
    runner = ExperimentRunner(BENCH_BINARY)
    
    chunk_sizes = [10, 25, 50, 75, 100]
    lat, lon, t = 400, 400, 4
    threads = 8
    granularity = 4
    dist_types = ["gaussian", "skewed"]
    
    results = []
    
    for chunk_size in chunk_sizes:
        print(f"\n[Exp3] Processing chunk_size={chunk_size}")
        for dist in dist_types:
            # Static
            result = runner.run_experiment(
                mode="static", lat=lat, lon=lon, t=t,
                dist_type=dist, threads=threads,
                chunk_t=2, chunk_lat=chunk_size, chunk_lon=chunk_size
            )
            if result:
                results.append({
                    'chunk_size': chunk_size,
                    'mode': 'static',
                    'dist_type': dist,
                    'time': result.time_sec
                })
                print(f"  static {dist:10} - {result.time_sec:.6f}s")
            
            # Dynamic
            result = runner.run_experiment(
                mode="dynamic", lat=lat, lon=lon, t=t,
                dist_type=dist, threads=threads,
                chunk_t=2, chunk_lat=chunk_size, chunk_lon=chunk_size,
                granularity=granularity
            )
            if result:
                results.append({
                    'chunk_size': chunk_size,
                    'mode': 'dynamic',
                    'dist_type': dist,
                    'time': result.time_sec
                })
                print(f"  dynamic {dist:10} - {result.time_sec:.6f}s")
    
    df = pd.DataFrame(results)
    csv_path = DATA_DIR / "exp3_chunk.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    return df

def exp4_granularity():
    """Experiment 4: Granularity (chunk stealing) sensitivity"""
    print("\n" + "="*70)
    print("EXPERIMENT 4: Granularity (Normal vs Skewed)")
    print("="*70)
    
    runner = ExperimentRunner(BENCH_BINARY)
    
    granularities = [1, 2, 4, 6, 8]
    lat, lon, t = 400, 400, 4
    threads = 8
    chunk_t, chunk_lat, chunk_lon = 2, 50, 50
    dist_types = ["gaussian", "skewed"]
    
    results = []
    
    for gran in granularities:
        print(f"\n[Exp4] Processing granularity={gran}")
        for dist in dist_types:
            result = runner.run_experiment(
                mode="dynamic", lat=lat, lon=lon, t=t,
                dist_type=dist, threads=threads,
                chunk_t=chunk_t, chunk_lat=chunk_lat, chunk_lon=chunk_lon,
                granularity=gran
            )
            if result:
                results.append({
                    'granularity': gran,
                    'dist_type': dist,
                    'time': result.time_sec
                })
                print(f"  {dist:10} - {result.time_sec:.6f}s")
    
    df = pd.DataFrame(results)
    csv_path = DATA_DIR / "exp4_granularity.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    return df

def exp5_distribution_comparison():
    """Experiment 5: Compare all data distributions"""
    print("\n" + "="*70)
    print("EXPERIMENT 5: All Distributions Comparison")
    print("="*70)
    
    runner = ExperimentRunner(BENCH_BINARY)
    
    distributions = ["uniform", "gaussian", "skewed", "clustered", "linear", "sinusoidal"]
    lat, lon, t = 300, 300, 4
    modes = ["seq", "omp"]
    
    results = []
    
    for dist in distributions:
        print(f"\n[Exp5] Processing distribution={dist}")
        for mode in modes:
            result = runner.run_experiment(
                mode=mode, lat=lat, lon=lon, t=t,
                dist_type=dist
            )
            if result:
                results.append({
                    'distribution': dist,
                    'mode': mode,
                    'time': result.time_sec
                })
                print(f"  {mode:6} - {result.time_sec:.6f}s")
    
    df = pd.DataFrame(results)
    csv_path = DATA_DIR / "exp5_distributions.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nResults saved to {csv_path}")
    
    return df

# ============================================================================
# PLOTTING FUNCTIONS
# ============================================================================

def plot_exp1(df):
    """Plot Experiment 1 results"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for dist in df['dist_type'].unique():
        data = df[df['dist_type'] == dist]
        
        for mode in data['mode'].unique():
            subset = data[data['mode'] == mode]
            axes[0].plot(subset['size'], subset['time'], marker='o', 
                        label=f"{mode}-{dist}", linewidth=2)
    
    axes[0].set_xlabel("Grid Size (LAT)", fontsize=12)
    axes[0].set_ylabel("Time (s)", fontsize=12)
    axes[0].set_title("Exp1: Time vs Size", fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Speedup comparison: gaussian vs skewed
    gaussian = df[df['dist_type'] == 'gaussian'].set_index(['size', 'mode'])
    skewed = df[df['dist_type'] == 'skewed'].set_index(['size', 'mode'])
    
    speedup = gaussian['time'] / skewed['time']
    speedup_df = speedup.reset_index()
    speedup_df.columns = ['size', 'mode', 'speedup']
    
    for mode in speedup_df['mode'].unique():
        subset = speedup_df[speedup_df['mode'] == mode]
        axes[1].plot(subset['size'], subset['speedup'], marker='s',
                    label=f"{mode}", linewidth=2)
    
    axes[1].axhline(y=1.0, color='red', linestyle='--', label='baseline')
    axes[1].set_xlabel("Grid Size (LAT)", fontsize=12)
    axes[1].set_ylabel("Speedup (Gaussian/Skewed)", fontsize=12)
    axes[1].set_title("Exp1: Relative Performance", fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "exp1_size.png", dpi=150, bbox_inches='tight')
    print(f"Plot saved: exp1_size.png")
    plt.close()

def plot_exp2(df):
    """Plot Experiment 2 results"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    for dist in df['dist_type'].unique():
        data = df[df['dist_type'] == dist]
        
        for mode in data['mode'].unique():
            subset = data[data['mode'] == mode].sort_values('threads')
            axes[0].plot(subset['threads'], subset['time'], marker='o',
                        label=f"{mode}-{dist}", linewidth=2)
    
    axes[0].set_xlabel("Number of Threads", fontsize=12)
    axes[0].set_ylabel("Time (s)", fontsize=12)
    axes[0].set_title("Exp2: Time vs Threads", fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Speedup
    for mode in df['mode'].unique():
        for dist in df['dist_type'].unique():
            subset = df[(df['mode'] == mode) & (df['dist_type'] == dist)].sort_values('threads')
            if len(subset) > 0:
                baseline = subset['time'].iloc[0]
                speedup = baseline / subset['time']
                axes[1].plot(subset['threads'], speedup, marker='s',
                            label=f"{mode}-{dist}", linewidth=2)
    
    axes[1].axhline(y=1.0, color='red', linestyle='--', alpha=0.5)
    axes[1].set_xlabel("Number of Threads", fontsize=12)
    axes[1].set_ylabel("Speedup", fontsize=12)
    axes[1].set_title("Exp2: Scaling Efficiency", fontsize=14, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "exp2_threads.png", dpi=150, bbox_inches='tight')
    print(f"Plot saved: exp2_threads.png")
    plt.close()

def plot_exp3(df):
    """Plot Experiment 3 results"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for dist in df['dist_type'].unique():
        for mode in df['mode'].unique():
            subset = df[(df['dist_type'] == dist) & (df['mode'] == mode)].sort_values('chunk_size')
            ax.plot(subset['chunk_size'], subset['time'], marker='o',
                   label=f"{mode}-{dist}", linewidth=2)
    
    ax.set_xlabel("Chunk Size", fontsize=12)
    ax.set_ylabel("Time (s)", fontsize=12)
    ax.set_title("Exp3: Time vs Chunk Size", fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "exp3_chunk.png", dpi=150, bbox_inches='tight')
    print(f"Plot saved: exp3_chunk.png")
    plt.close()

def plot_exp4(df):
    """Plot Experiment 4 results"""
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for dist in df['dist_type'].unique():
        subset = df[df['dist_type'] == dist].sort_values('granularity')
        ax.plot(subset['granularity'], subset['time'], marker='s',
               label=dist, linewidth=2, markersize=8)
    
    ax.set_xlabel("Granularity", fontsize=12)
    ax.set_ylabel("Time (s)", fontsize=12)
    ax.set_title("Exp4: Time vs Granularity (Dynamic Scheduling)", 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "exp4_granularity.png", dpi=150, bbox_inches='tight')
    print(f"Plot saved: exp4_granularity.png")
    plt.close()

def plot_exp5(df):
    """Plot Experiment 5 results"""
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for mode in df['mode'].unique():
        subset = df[df['mode'] == mode].set_index('distribution').loc[
            ['uniform', 'gaussian', 'skewed', 'clustered', 'linear', 'sinusoidal']
        ].reset_index()
        ax.bar(subset.index + (0.35 if mode == 'omp' else 0), subset['time'],
               width=0.35, label=mode, alpha=0.8)
    
    ax.set_xlabel("Data Distribution", fontsize=12)
    ax.set_ylabel("Time (s)", fontsize=12)
    ax.set_title("Exp5: Performance Across All Distributions", 
                fontsize=14, fontweight='bold')
    ax.set_xticks(np.arange(len(['uniform', 'gaussian', 'skewed', 'clustered', 'linear', 'sinusoidal'])))
    ax.set_xticklabels(['uniform', 'gaussian', 'skewed', 'clustered', 'linear', 'sinusoidal'],
                      rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(PLOT_DIR / "exp5_distributions.png", dpi=150, bbox_inches='tight')
    print(f"Plot saved: exp5_distributions.png")
    plt.close()

def main():
    print("\n" + "="*70)
    print("COMPREHENSIVE DATACUBE EXPERIMENT SUITE")
    print("="*70)
    print(f"Binary: {BENCH_BINARY}")
    print(f"Data dir: {DATA_DIR}")
    print(f"Plot dir: {PLOT_DIR}")
    
    if not BENCH_BINARY.exists():
        print(f"ERROR: Binary not found at {BENCH_BINARY}")
        print("Please build the project first: cd build && cmake .. && make")
        sys.exit(1)
    
    try:
        # Run experiments
        start_time = time.time()
        
        df1 = exp1_size_vs_performance()
        df2 = exp2_threads_comparison()
        df3 = exp3_chunk_size()
        df4 = exp4_granularity()
        df5 = exp5_distribution_comparison()
        
        # Generate plots
        print("\n" + "="*70)
        print("GENERATING PLOTS")
        print("="*70)
        
        plot_exp1(df1)
        plot_exp2(df2)
        plot_exp3(df3)
        plot_exp4(df4)
        plot_exp5(df5)
        
        elapsed = time.time() - start_time
        
        print("\n" + "="*70)
        print("EXPERIMENTS COMPLETED SUCCESSFULLY")
        print("="*70)
        print(f"Total time: {elapsed:.2f}s")
        print(f"Check plots in: {PLOT_DIR}")
        print(f"Data saved in: {DATA_DIR}")
        
    except Exception as e:
        print(f"\nError during experiments: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
