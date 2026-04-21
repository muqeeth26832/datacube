#!/usr/bin/env python3
"""
Climate DataCube OLAP - Professional Frontend
Benchmarking parallel aggregation strategies on spatiotemporal data
"""

import os
import time
import tempfile
import subprocess
import pathlib
import datetime
from typing import Tuple, Dict, List

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import zarr

# ============================================================================
# CONFIGURATION
# ============================================================================

ZARR_PATH = "/media/muqeeth26832/KALI LINUX/GPM_DPR_India_2024.zarr/2D"
LAT_MIN, LAT_MAX = 5.0, 40.0
LON_MIN, LON_MAX = 65.0, 100.0
RESOLUTION = 0.25

APP_DIR = pathlib.Path(__file__).parent
BENCHMARK = APP_DIR / "build" / "benchmark"

st.set_page_config(
    page_title="Climate DataCube OLAP",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# DATA LOADING
# ============================================================================

def load_datacube():
    """Load GPM DPR precipitation datacube."""
    z = zarr.open(ZARR_PATH, mode='r')
    lat, lon, nsr, timestamps = z['lat'][:], z['lon'][:], z['nsr'][:], z['timestamps'][:]
    
    lat_bins = int(np.ceil((LAT_MAX - LAT_MIN) / RESOLUTION))
    lon_bins = int(np.ceil((LON_MAX - LON_MIN) / RESOLUTION))
    
    # Parse unique hourly timestamps
    unique_hours = []
    hour_set = set()
    for ts in timestamps:
        if isinstance(ts, bytes): ts = ts.decode('utf-8')
        hour = ts[:13] if len(ts) >= 13 else ts
        if hour not in hour_set:
            hour_set.add(hour)
            unique_hours.append(hour)
    unique_hours.sort()
    hour_to_t = {h: i for i, h in enumerate(unique_hours)}
    
    # Build 3D datacube
    cube = np.zeros((len(unique_hours), lat_bins, lon_bins), dtype=np.float32)
    count = np.zeros((len(unique_hours), lat_bins, lon_bins), dtype=np.int32)
    
    inv_res = 1.0 / RESOLUTION
    for i in range(len(lat)):
        lat_val, lon_val, nsr_val = lat[i], lon[i], nsr[i]
        if not (LAT_MIN <= lat_val <= LAT_MAX and LON_MIN <= lon_val <= LON_MAX): continue
        if nsr_val < -9000: continue
        
        ts = timestamps[i]
        if isinstance(ts, bytes): ts = ts.decode('utf-8')
        hour = ts[:13]
        if hour not in hour_to_t: continue
        
        t = hour_to_t[hour]
        lat_idx, lon_idx = int((lat_val - LAT_MIN) * inv_res), int((lon_val - LON_MIN) * inv_res)
        if lat_idx < lat_bins and lon_idx < lon_bins:
            cube[t, lat_idx, lon_idx] += nsr_val
            count[t, lat_idx, lon_idx] += 1
    
    mask = count > 0
    cube[mask] = cube[mask] / count[mask]
    cube[~mask] = -9999.0
    
    return {
        'cube': cube,
        'lat_bins': lat_bins,
        'lon_bins': lon_bins,
        'time_steps': len(unique_hours),
        'hours': unique_hours
    }

# Load datacube on startup
if 'datacube' not in st.session_state:
    try:
        with st.spinner("Loading GPM DPR India dataset (15.6M points)..."):
            st.session_state.datacube = load_datacube()
            hours = st.session_state.datacube['hours']
            first = datetime.datetime.strptime(hours[0], "%Y-%m-%dT%H")
            last = datetime.datetime.strptime(hours[-1], "%Y-%m-%dT%H")
            st.session_state.start_datetime = first
            st.session_state.end_datetime = last
        st.rerun()
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        st.stop()

dc = st.session_state.datacube

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def run_benchmark(operation: str, mode: str, lat: int, lon: int, t: int,
                  threads: int = 4, chunk_t: int = 2, chunk_lat: int = 10,
                  chunk_lon: int = 10, granularity: int = 4,
                  data_array: np.ndarray = None) -> Tuple[float, float]:
    """Run C++ benchmark and return (time_ms, result)."""
    if not BENCHMARK.exists():
        return None, "Benchmark binary not found"
    
    args = [str(BENCHMARK), operation, mode, str(lat), str(lon), str(t)]
    temp_file = None
    
    if data_array is not None:
        temp_file = APP_DIR / "temp_benchmark.bin"
        with open(temp_file, 'wb') as f:
            f.write(data_array.tobytes())
        args.extend(["--data-file", str(temp_file)])
    
    if mode in ["static", "dynamic", "omp"]:
        args.extend([str(threads), str(chunk_t), str(chunk_lat), str(chunk_lon)])
        if mode == "dynamic":
            args.append(str(granularity))
    
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=300)
        if temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)
        
        if result.returncode != 0:
            return None, f"Error: {result.stderr}"
        
        parts = result.stdout.strip().split(',')
        return float(parts[0]), float(parts[1]) if len(parts) > 1 else 0
    except subprocess.TimeoutExpired:
        if temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)
        return None, "Timeout (>300s)"
    except Exception as e:
        return None, str(e)

def generate_synthetic_cube(lat: int, lon: int, t: int) -> np.ndarray:
    """Generate random synthetic datacube."""
    return np.random.randint(0, 100, size=lat*lon*t, dtype=np.int32).astype(np.float32)

def plot_results_table(results: List[Tuple[str, float, float]]) -> pd.DataFrame:
    """Create results DataFrame with speedup."""
    df = pd.DataFrame(results, columns=["Method", "Time (ms)", "Result"])
    seq_time = df[df["Method"].str.contains("Seq", case=False)]["Time (ms)"].values
    if len(seq_time) > 0 and seq_time[0] > 0:
        df["Speedup"] = seq_time[0] / df["Time (ms)"]
        df["Efficiency (%)"] = (df["Speedup"] / df.index.size * 100).round(1)
    return df.round(3)

# ============================================================================
# UI: SIDEBAR & THEME
# ============================================================================

st.sidebar.title("🔬 Climate DataCube OLAP")
st.sidebar.markdown("---")

theme = st.sidebar.radio("Theme", ["🌙 Dark", "☀️ Light"], horizontal=True)
theme_value = "dark" if "🌙" in theme else "light"

# ============================================================================
# UI: TAB SELECTION
# ============================================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🗺️ Real Data",
    "🧪 Synthetic Benchmark",
    "📈 Analysis",
    "📖 Documentation"
])

# ============================================================================
# TAB 1: OVERVIEW
# ============================================================================

with tab1:
    st.header("Climate DataCube OLAP Benchmark")
    
    st.markdown("""
    ### Mission
    Evaluate parallel aggregation strategies on 3D spatiotemporal datacubes using real climate data (GPM DPR) and synthetic benchmarks.
    
    ### Dataset
    - **Source**: NASA GPM Dual-Frequency Precipitation Radar (DPR)
    - **Region**: India (5°-40°N, 65°-100°E)
    - **Resolution**: 0.25° × 0.25°
    - **Coverage**: 586 hourly timesteps
    - **Total Points**: 15,643,524 (586 × 140 × 140)
    
    ### Aggregation Operation
    **Mean Aggregation**: Compute spatial-temporal average over user-selected region and time range.
    
    ### Parallelization Strategies
    """)
    
    strategies = pd.DataFrame({
        'Strategy': ['Sequential', 'Static', 'Dynamic', 'OpenMP'],
        'Work Distribution': ['None', 'Pre-assigned chunks', 'Atomic counter', 'Runtime scheduler'],
        'Load Balancing': ['N/A', 'Fixed', 'Adaptive', 'Runtime'],
        'Best For': ['Baseline', 'Uniform work', 'Skewed work', 'Simple cases']
    })
    st.dataframe(strategies, use_container_width=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Datacube Points", "15.6M", "140 × 140 × 586")
    with col2:
        st.metric("Grid Resolution", "0.25°", "~28 km")
    with col3:
        st.metric("Time Steps", "586 hrs", "24+ days")

# ============================================================================
# TAB 2: REAL DATA EXPLORER
# ============================================================================

with tab2:
    st.header("Real Data Explorer - GPM DPR India")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Selection")
        start_dt = st.session_state.start_datetime
        end_dt = st.session_state.end_datetime
        st.info(f"**Valid Range**: {start_dt.date()} → {end_dt.date()}")
        
        date_range = st.date_input("Date Range", [start_dt.date(), end_dt.date()])
        lat_range = st.slider("Latitude Index", 0, dc['lat_bins']-1, [0, dc['lat_bins']-1])
        lon_range = st.slider("Longitude Index", 0, dc['lon_bins']-1, [0, dc['lon_bins']-1])
    
    with col2:
        st.subheader("Region Stats")
        
        # Parse date range
        t_start, t_end = 0, dc['time_steps']-1
        if len(date_range) == 2:
            ds, de = date_range
            for i, h in enumerate(dc['hours']):
                dt = datetime.datetime.strptime(h, "%Y-%m-%dT%H")
                if dt.date() >= ds:
                    t_start = i
                    break
            for i in range(dc['time_steps']-1, -1, -1):
                dt = datetime.datetime.strptime(dc['hours'][i], "%Y-%m-%dT%H")
                if dt.date() <= de:
                    t_end = i
                    break
        
        time_steps = t_end - t_start + 1
        lat_steps = lat_range[1] - lat_range[0] + 1
        lon_steps = lon_range[1] - lon_range[0] + 1
        total_points = time_steps * lat_steps * lon_steps
        
        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        metrics_col1.metric("Time Steps", time_steps)
        metrics_col2.metric("Lat × Lon", f"{lat_steps} × {lon_steps}")
        metrics_col3.metric("Total Points", f"{total_points:,}")
    
    st.subheader("Benchmarks")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Sequential Methods** (baseline)")
        st.checkbox("Seq", value=True, key="real_seq")
    with col2:
        st.write("**Parallel Methods**")
        st.checkbox("Static", value=True, key="real_static")
        st.checkbox("Dynamic", value=True, key="real_dynamic")
        st.checkbox("OpenMP", value=True, key="real_omp")
    
    if st.button("▶ Run Benchmarks"):
        with st.spinner("Running benchmarks..."):
            results = []
            data_subset = dc['cube'][t_start:t_end+1, lat_range[0]:lat_range[1]+1, lon_range[0]:lon_range[1]+1].astype(np.float32)
            
            if st.session_state.real_seq:
                time_ms, res = run_benchmark("full", "seq", lat_steps, lon_steps, time_steps, data_array=data_subset)
                if time_ms is not None:
                    results.append(("Sequential", time_ms, res))
                else:
                    st.error(f"Seq failed: {res}")
            
            if st.session_state.real_static:
                time_ms, res = run_benchmark("full", "static", lat_steps, lon_steps, time_steps,
                                           threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10,
                                           data_array=data_subset)
                if time_ms is not None:
                    results.append(("Static", time_ms, res))
                else:
                    st.error(f"Static failed: {res}")
            
            if st.session_state.real_dynamic:
                time_ms, res = run_benchmark("full", "dynamic", lat_steps, lon_steps, time_steps,
                                           threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10, granularity=4,
                                           data_array=data_subset)
                if time_ms is not None:
                    results.append(("Dynamic", time_ms, res))
                else:
                    st.error(f"Dynamic failed: {res}")
            
            if st.session_state.real_omp:
                time_ms, res = run_benchmark("full", "omp", lat_steps, lon_steps, time_steps,
                                           threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10,
                                           data_array=data_subset)
                if time_ms is not None:
                    results.append(("OpenMP", time_ms, res))
                else:
                    st.error(f"OpenMP failed: {res}")
        
        if results:
            df = plot_results_table(results)
            st.dataframe(df, use_container_width=True)
            
            # Speedup chart
            if "Speedup" in df.columns:
                fig = go.Figure()
                fig.add_bar(x=df["Method"], y=df["Speedup"], name="Speedup")
                fig.add_hline(y=1, line_dash="dash", annotation_text="Linear", annotation_position="right")
                fig.update_layout(title="Speedup vs Sequential", xaxis_title="Method", yaxis_title="Speedup")
                st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# TAB 3: SYNTHETIC BENCHMARK
# ============================================================================

with tab3:
    st.header("Synthetic Benchmark Suite")
    st.markdown("Test with generated datacubes of arbitrary size (no file I/O)")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        synth_lat = st.number_input("Latitude bins", 10, 500, 50)
    with col2:
        synth_lon = st.number_input("Longitude bins", 10, 500, 50)
    with col3:
        synth_time = st.number_input("Time steps", 10, 1000, 50)
    
    size_mb = (synth_lat * synth_lon * synth_time * 4) / (1024 ** 2)
    st.info(f"Synthetic size: {synth_lat}×{synth_lon}×{synth_time} = {synth_lat*synth_lon*synth_time:,} points (~{size_mb:.1f}MB)")
    
    st.subheader("Configurations")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Sequential**")
        use_synth_seq = st.checkbox("Seq", value=True, key="synth_seq")
    with col2:
        st.write("**Parallel (4 threads)**")
        use_synth_static = st.checkbox("Static", value=True, key="synth_static")
        use_synth_dynamic = st.checkbox("Dynamic", value=True, key="synth_dynamic")
        use_synth_omp = st.checkbox("OpenMP", value=True, key="synth_omp")
    
    if st.button("▶ Run Synthetic Benchmarks"):
        with st.spinner("Generating data and running benchmarks..."):
            data = generate_synthetic_cube(synth_lat, synth_lon, synth_time)
            results = []
            
            if use_synth_seq:
                time_ms, res = run_benchmark("full", "seq", synth_lat, synth_lon, synth_time, data_array=data)
                if time_ms is not None:
                    results.append(("Sequential", time_ms, res))
            
            if use_synth_static:
                time_ms, res = run_benchmark("full", "static", synth_lat, synth_lon, synth_time,
                                           threads=4, chunk_t=5, chunk_lat=10, chunk_lon=10, data_array=data)
                if time_ms is not None:
                    results.append(("Static", time_ms, res))
            
            if use_synth_dynamic:
                time_ms, res = run_benchmark("full", "dynamic", synth_lat, synth_lon, synth_time,
                                           threads=4, chunk_t=5, chunk_lat=10, chunk_lon=10, granularity=4, data_array=data)
                if time_ms is not None:
                    results.append(("Dynamic", time_ms, res))
            
            if use_synth_omp:
                time_ms, res = run_benchmark("full", "omp", synth_lat, synth_lon, synth_time,
                                           threads=4, chunk_t=5, chunk_lat=10, chunk_lon=10, data_array=data)
                if time_ms is not None:
                    results.append(("OpenMP", time_ms, res))
        
        if results:
            df = plot_results_table(results)
            st.dataframe(df, use_container_width=True)
            
            if "Speedup" in df.columns:
                fig = go.Figure()
                fig.add_bar(x=df["Method"], y=df["Speedup"], name="Speedup")
                fig.add_hline(y=1, line_dash="dash")
                fig.add_hline(y=4, line_dash="dot", annotation_text="Ideal (4 cores)")
                fig.update_layout(title="Speedup vs Sequential", xaxis_title="Method", yaxis_title="Speedup")
                st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# TAB 4: ANALYSIS
# ============================================================================

with tab4:
    st.header("Results Analysis")
    st.markdown("Interpret benchmark results and compare strategies")
    
    st.subheader("Key Metrics")
    st.markdown("""
    - **Speedup**: `Sequential Time / Method Time` - how much faster with parallelization
    - **Efficiency**: `Speedup / Number of Threads` - how well threads are utilized (100% = perfect scaling)
    - **Baseline**: Sequential execution is the reference point
    """)
    
    st.subheader("Expected Results")
    expected = pd.DataFrame({
        'Method': ['Sequential', 'Static', 'Dynamic', 'OpenMP'],
        'Best Case Speedup': ['1.0', '~3.5-4.0', '~3.5-4.0', '~3.5-4.0'],
        'Typical Efficiency': ['100%', '85-95%', '85-95%', '80-90%'],
        'When to Use': [
            'Baseline',
            'Uniform work distribution',
            'Skewed workloads',
            'Simple parallelism'
        ]
    })
    st.dataframe(expected, use_container_width=True)

# ============================================================================
# TAB 5: DOCUMENTATION
# ============================================================================

with tab5:
    st.header("Documentation")
    
    st.subheader("Algorithm Overview")
    st.markdown("""
    ### Mean Aggregation Formula
    Compute average value over region [lat₀, lat₁) × [lon₀, lon₁) × [t₀, t₁):
    
    ```
    mean = Σ(valid values) / count(valid values)
    ```
    
    Invalid values (marked -9999) are excluded from both numerator and denominator.
    
    ### Sequential (Baseline)
    - Simple triple-nested loop
    - No parallelization
    - Reference for speedup calculation
    
    ### Static Partitioning
    - Divide cube into fixed-size chunks before execution
    - Pre-assign chunks to threads
    - Each thread maintains local aggregation
    - Merge results at end (no locks needed)
    - **Pro**: Simple, predictable
    - **Con**: Load imbalance if work is skewed
    
    ### Dynamic Partitioning
    - Threads grab chunks on-demand via atomic counter
    - Better load balancing
    - Granularity parameter controls batch size
    - **Pro**: Adapts to varying chunk costs
    - **Con**: Atomic counter overhead
    
    ### OpenMP
    - Uses `#pragma omp parallel for collapse(3)`
    - Runtime automatically handles scheduling
    - Custom reduction for aggregation
    - **Pro**: Easy to code
    - **Con**: Less control than manual threading
    """)
    
    st.subheader("Data Source: GPM DPR")
    st.markdown("""
    **NASA Global Precipitation Measurement (GPM) - Dual-Frequency Precipitation Radar**
    - Satellites: GPM Core Observatory (polar orbit)
    - Coverage: ±65° latitude
    - Resolution: 5 km × 5 km pixels
    - Bands: Ku-band (13.6 GHz) + Ka-band (35.5 GHz)
    - Product: Near-Surface Rainfall (NSR) in mm/hr
    - Temporal: Hourly measurements when satellite passes overhead
    
    **Why is data sparse?**
    - Satellite only observes along orbital swath (~245 km wide)
    - Orbital period ~93 minutes creates gaps between passes
    - Radar signal weakens in heavy precipitation
    - Invalid measurements (-9999) marked in dataset
    """)
    
    st.subheader("References")
    st.markdown("""
    - Gray et al., "Data Cube: A Relational Aggregation Operator" (1997)
    - Stoop et al., "Optimizing Aggregations in Data Cubes" (2024)
    - NASA GPM Mission: https://gpm.nasa.gov/
    - PostMan: "Productive Spatio-Temporal Data Management" (2025)
    """)
