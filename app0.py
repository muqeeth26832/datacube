#!/usr/bin/env python3
"""
Climate DataCube OLAP - Professional Frontend
Benchmarking parallel aggregation strategies on spatiotemporal data
"""

import os
import sys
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

# Add aaaa module to path
sys.path.insert(0, str(pathlib.Path(__file__).parent))
from aaaa.xarray_ops import compute_mean_xarray, compute_rollup_xarray

# ============================================================================
# CONFIGURATION
# ============================================================================

ZARR_PATH = "/media/muqeeth26832/KALI LINUX/GPM_DPR_India_2024.zarr/2D"
LAT_MIN, LAT_MAX = 5.0, 40.0
LON_MIN, LON_MAX = 65.0, 100.0
RESOLUTION = 0.25

APP_DIR = pathlib.Path(__file__).parent
BENCHMARK = APP_DIR / "benchmark"

st.set_page_config(
    page_title="Climate DataCube OLAP",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# DATA LOADING
# ============================================================================

@st.cache_data(show_spinner=False)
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
# BENCHMARK HELPER FUNCTIONS
# ============================================================================

def run_benchmark_cpp(operation: str, mode: str, lat: int, lon: int, t: int,
                      threads: int = 4, chunk_t: int = 2, chunk_lat: int = 10,
                      chunk_lon: int = 10, granularity: int = 4,
                      data_array: np.ndarray = None) -> Tuple[float, float]:
    """Run C++ benchmark and return (time_ms, result).
    For rollup, also returns the 2D matrix in st.session_state.
    """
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
        
        lines = result.stdout.strip().split('\n')
        if len(lines) < 1:
            return None, "No output from benchmark"
        
        parts = lines[0].split(',')
        time_ms = float(parts[0])
        
        # For rollup operations, parse the 2D matrix
        if operation == "rollup" and len(parts) == 3:
            lat_dim = int(parts[1])
            lon_dim = int(parts[2])
            matrix = []
            for i in range(1, len(lines)):
                row = [float(x) for x in lines[i].split()]
                if len(row) == lon_dim:
                    matrix.append(row)

            if len(matrix) == lat_dim:
                # Store in session state for later retrieval
                method_key = f"rollup_matrix_cpp_{mode}"
                st.session_state[method_key] = np.array(matrix, dtype=np.float32)
                # Return mean as representative value
                valid = np.array(matrix)[np.array(matrix) >= 0]
                rep_value = np.mean(valid) if len(valid) > 0 else -1.0
                return time_ms, rep_value
        
        # For full operations
        return time_ms, float(parts[1]) if len(parts) > 1 else 0
    except subprocess.TimeoutExpired:
        if temp_file and os.path.exists(temp_file):
            os.unlink(temp_file)
        return None, "Timeout (>300s)"
    except Exception as e:
        return None, str(e)

def run_benchmark_full_xarray(lat_range: Tuple[int, int], lon_range: Tuple[int, int], 
                               t_range: Tuple[int, int]) -> Tuple[float, float]:
    """Run Full aggregation via xarray, return (time_ms, result)."""
    try:
        result, exec_time = compute_mean_xarray(t_range, lat_range, lon_range)
        return exec_time, result
    except Exception as e:
        return None, str(e)

def run_benchmark_rollup_xarray(lat_range: Tuple[int, int], lon_range: Tuple[int, int], 
                                 t_range: Tuple[int, int]) -> Tuple[float, float]:
    """Run Rollup aggregation via xarray, return (time_ms, representative_value).
    Also stores the full 2D matrix in session state for visualization.
    """
    try:
        result, exec_time = compute_rollup_xarray(t_range, lat_range, lon_range)
        # Store matrix in session state
        st.session_state['rollup_matrix_xarray'] = result
        # Return mean as representative value
        valid = result[result >= 0]
        rep_value = np.mean(valid) if len(valid) > 0 else -1.0
        return exec_time, rep_value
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
        df["Efficiency (%)"] = (df["Speedup"] / 4.0 * 100).round(1)  # Assume 4 threads
    return df.round(3)

def plot_speedup_chart(df: pd.DataFrame, title: str = "Speedup vs Sequential"):
    """Create speedup bar chart."""
    if "Speedup" not in df.columns:
        return None
    
    fig = go.Figure()
    fig.add_bar(x=df["Method"], y=df["Speedup"], name="Speedup", marker_color="lightblue")
    fig.add_hline(y=1, line_dash="dash", annotation_text="Linear", annotation_position="right")
    fig.add_hline(y=4, line_dash="dot", annotation_text="Ideal (4 cores)", annotation_position="right")
    fig.update_layout(title=title, xaxis_title="Method", yaxis_title="Speedup", height=400)
    return fig

def plot_rollup_heatmap(rollup_matrix: np.ndarray, title: str = "Rollup Aggregation Heatmap",
                          lat_min: float = LAT_MIN, lat_max: float = LAT_MAX,
                          lon_min: float = LON_MIN, lon_max: float = LON_MAX):
    """Create interactive geographic heatmap for rollup results with world map context and improved styling."""
    lat_coords = np.linspace(lat_min, lat_max, rollup_matrix.shape[0])
    lon_coords = np.linspace(lon_min, lon_max, rollup_matrix.shape[1])
    
    # Create figure with geo projection for world map context
    fig = go.Figure()
    
    # Add heatmap as an image layer on the map
    fig.add_trace(go.Heatmap(
        z=np.flipud(rollup_matrix),
        x=lon_coords,
        y=lat_coords[::-1],
        colorscale="Turbo",
        hovertemplate="<b>Location</b><br>Lon: %{x:.2f}°E<br>Lat: %{y:.2f}°N<br>Precip: %{z:.2f} mm/hr<extra></extra>",
        colorbar=dict(
            title="Precipitation<br>(mm/hr)",
            thickness=15,
            len=0.7,
            x=1.02
        ),
        name="Precip",
        showscale=True
    ))
    
    # Overlay region boundary (India) for reference
    india_lat_bounds = [lat_min, lat_max, lat_max, lat_min, lat_min]
    india_lon_bounds = [lon_min, lon_min, lon_max, lon_max, lon_min]
    fig.add_trace(go.Scattergeo(
        lon=india_lon_bounds,
        lat=india_lat_bounds,
        mode='lines',
        line=dict(color='red', width=2),
        name='Region Boundary',
        hoverinfo='skip'
    ))
    
    # Statistics for valid data
    valid_vals = rollup_matrix[rollup_matrix >= 0]
    if len(valid_vals) > 0:
        stats_min = np.min(valid_vals)
        stats_max = np.max(valid_vals)
        stats_mean = np.mean(valid_vals)
        stats_std = np.std(valid_vals)
        stats_text = (f"Min: {stats_min:.2f} | Max: {stats_max:.2f} | "
                     f"Mean: {stats_mean:.2f} | Std: {stats_std:.2f} mm/hr")
    else:
        stats_text = "No valid data"
    
    fig.update_layout(
        title=dict(text=f"{title}<br><sub>{stats_text}</sub>", x=0.5, xanchor='center'),
        geo=dict(
            scope='world',
            projection=dict(type='natural earth'),
            showland=True,
            landcolor='rgb(230,230,230)',
            showcountries=True,
            countrycolor='rgb(180,180,180)',
            lataxis=dict(range=[lat_min, lat_max]),
            lonaxis=dict(range=[lon_min, lon_max]),
        ),
        height=650,
        margin=dict(l=20, r=150, t=80, b=20),
        font=dict(size=12)
    )
    
    return fig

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

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview",
    "🗺️ Real Data Explorer",
    "🧪 Synthetic Benchmark",
    "📈 Analysis",
    "📖 Documentation",
    "🧪 Experiments"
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
    
    ### Aggregation Operations
    - **Full**: Compute spatial-temporal average → scalar result
    - **Rollup**: Compute spatial mean (collapse time) → LAT×LON 2D matrix
    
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
# TAB 2: REAL DATA EXPLORER (NEW DESIGN)
# ============================================================================

with tab2:
    st.header("🗺️ Real Data Explorer - GPM DPR India")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("Selection Controls")
        start_dt = st.session_state.start_datetime
        end_dt = st.session_state.end_datetime
        st.info(f"**Valid Range**: {start_dt.date()} → {end_dt.date()}")
        
        date_range = st.date_input("Date Range", [start_dt.date(), end_dt.date()])
        lat_range = st.slider("Latitude Index", 0, dc['lat_bins']-1, [0, dc['lat_bins']-1])
        lon_range = st.slider("Longitude Index", 0, dc['lon_bins']-1, [0, dc['lon_bins']-1])
    
    with col2:
        st.subheader("Region Statistics")
        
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
    
    # Operation selector
    operation_type = st.radio("Select Operation", ["Full Aggregation", "Rollup (2D)"], horizontal=True)
    
    if operation_type == "Full Aggregation":
        st.subheader("Full Aggregation - Scalar Result")
        st.markdown("**Computes**: Spatial-temporal mean over selected region → single value")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**C++ Methods**")
            use_cpp_seq = st.checkbox("Sequential (baseline)", value=True, key="full_cpp_seq")
            use_cpp_static = st.checkbox("Static (parallel)", value=True, key="full_cpp_static")
            use_cpp_dynamic = st.checkbox("Dynamic (parallel)", value=True, key="full_cpp_dynamic")
            use_cpp_omp = st.checkbox("OpenMP", value=True, key="full_cpp_omp")
        with col2:
            st.write("**Reference Implementation**")
            use_xarray = st.checkbox("xarray (NumPy)", value=True, key="full_xarray")
        
        if st.button("▶ Run Full Benchmark", key="full_run"):
            with st.spinner("Running Full aggregation benchmarks..."):
                results = []
                data_subset = dc['cube'][t_start:t_end+1, lat_range[0]:lat_range[1]+1, lon_range[0]:lon_range[1]+1].astype(np.float32)
                
                if use_cpp_seq:
                    time_ms, res = run_benchmark_cpp("full", "seq", lat_steps, lon_steps, time_steps, data_array=data_subset)
                    if time_ms is not None:
                        results.append(("C++ Seq", time_ms, res))
                    else:
                        st.error(f"C++ Seq failed: {res}")
                
                if use_cpp_static:
                    time_ms, res = run_benchmark_cpp("full", "static", lat_steps, lon_steps, time_steps,
                                               threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10, data_array=data_subset)
                    if time_ms is not None:
                        results.append(("C++ Static", time_ms, res))
                    else:
                        st.error(f"C++ Static failed: {res}")
                
                if use_cpp_dynamic:
                    time_ms, res = run_benchmark_cpp("full", "dynamic", lat_steps, lon_steps, time_steps,
                                               threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10, granularity=4, data_array=data_subset)
                    if time_ms is not None:
                        results.append(("C++ Dynamic", time_ms, res))
                    else:
                        st.error(f"C++ Dynamic failed: {res}")
                
                if use_cpp_omp:
                    time_ms, res = run_benchmark_cpp("full", "omp", lat_steps, lon_steps, time_steps,
                                               threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10, data_array=data_subset)
                    if time_ms is not None:
                        results.append(("C++ OMP", time_ms, res))
                    else:
                        st.error(f"C++ OMP failed: {res}")
                
                if use_xarray:
                    time_ms, res = run_benchmark_full_xarray((lat_range[0], lat_range[1]+1), 
                                                              (lon_range[0], lon_range[1]+1),
                                                              (t_start, t_end+1))
                    if time_ms is not None:
                        results.append(("xarray", time_ms, res))
                    else:
                        st.error(f"xarray failed: {res}")
            
            if results:
                df = plot_results_table(results)
                st.dataframe(df, use_container_width=True)
                
                if "Speedup" in df.columns:
                    fig = plot_speedup_chart(df, "Full Aggregation: Speedup vs Sequential")
                    st.plotly_chart(fig, use_container_width=True)
    
    else:  # Rollup
        st.subheader("Rollup Aggregation - 2D Heatmap")
        st.markdown("**Computes**: Spatial mean (collapse time dimension) → LAT×LON matrix")
        
        col1, col2 = st.columns(2)
        with col1:
            st.write("**C++ Methods**")
            use_rollup_cpp_seq = st.checkbox("Sequential (baseline)", value=True, key="rollup_cpp_seq")
            use_rollup_cpp_static = st.checkbox("Static (parallel)", value=True, key="rollup_cpp_static")
            use_rollup_cpp_dynamic = st.checkbox("Dynamic (parallel)", value=True, key="rollup_cpp_dynamic")
            use_rollup_cpp_omp = st.checkbox("OpenMP", value=True, key="rollup_cpp_omp")
        with col2:
            st.write("**Reference Implementation**")
            use_rollup_xarray = st.checkbox("xarray (NumPy)", value=True, key="rollup_xarray")
        
        if st.button("▶ Run Rollup Benchmark", key="rollup_run"):
            with st.spinner("Running Rollup aggregation benchmarks..."):
                results = []
                data_subset = dc['cube'][t_start:t_end+1, lat_range[0]:lat_range[1]+1, lon_range[0]:lon_range[1]+1].astype(np.float32)
                
                if use_rollup_cpp_seq:
                    time_ms, res = run_benchmark_cpp("rollup", "seq", lat_steps, lon_steps, time_steps, data_array=data_subset)
                    if time_ms is not None:
                        results.append(("C++ Seq", time_ms, res))
                    else:
                        st.error(f"C++ Seq failed: {res}")
                
                if use_rollup_cpp_static:
                    time_ms, res = run_benchmark_cpp("rollup", "static", lat_steps, lon_steps, time_steps,
                                                threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10, data_array=data_subset)
                    if time_ms is not None:
                        results.append(("C++ Static", time_ms, res))
                    else:
                        st.error(f"C++ Static failed: {res}")
                
                if use_rollup_cpp_dynamic:
                    time_ms, res = run_benchmark_cpp("rollup", "dynamic", lat_steps, lon_steps, time_steps,
                                                threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10, granularity=4, data_array=data_subset)
                    if time_ms is not None:
                        results.append(("C++ Dynamic", time_ms, res))
                    else:
                        st.error(f"C++ Dynamic failed: {res}")
                
                if use_rollup_cpp_omp:
                    time_ms, res = run_benchmark_cpp("rollup", "omp", lat_steps, lon_steps, time_steps,
                                                threads=4, chunk_t=2, chunk_lat=10, chunk_lon=10, data_array=data_subset)
                    if time_ms is not None:
                        results.append(("C++ OMP", time_ms, res))
                    else:
                        st.error(f"C++ OMP failed: {res}")
                
                if use_rollup_xarray:
                    time_ms, res = run_benchmark_rollup_xarray((lat_range[0], lat_range[1]+1),
                                                                (lon_range[0], lon_range[1]+1),
                                                                (t_start, t_end+1))
                    if time_ms is not None:
                        results.append(("xarray", time_ms, res))
                    else:
                        st.error(f"xarray failed: {res}")
            
            if results:
                df = plot_results_table(results)
                st.dataframe(df, use_container_width=True)
                
                if "Speedup" in df.columns:
                    fig = plot_speedup_chart(df, "Rollup Aggregation: Speedup vs Sequential")
                    st.plotly_chart(fig, use_container_width=True)
                
                # Show heatmap for each method
                st.subheader("🗺️ Rollup Output Visualization")

                method_labels = {
                    "C++ Seq": "rollup_matrix_cpp_seq",
                    "C++ Static": "rollup_matrix_cpp_static",
                    "C++ Dynamic": "rollup_matrix_cpp_dynamic",
                    "C++ OMP": "rollup_matrix_cpp_omp",
                    "xarray": "rollup_matrix_xarray",
                }

                available_methods = [
                    (label, key) for label, key in method_labels.items()
                    if key in st.session_state
                ]

                if available_methods:
                    selected_method = st.selectbox(
                        "Select method to visualize (stored from last run):",
                        [m[0] for m in available_methods],
                        key="rollup_heatmap_select"
                    )

                    session_key = method_labels.get(selected_method)
                    if session_key in st.session_state:
                        matrix = st.session_state[session_key]
                        fig = plot_rollup_heatmap(
                            matrix,
                            title=f"Precipitation Map - {selected_method} Method",
                            lat_min=LAT_MIN + (lat_range[0] * RESOLUTION),
                            lat_max=LAT_MIN + ((lat_range[1] + 1) * RESOLUTION),
                            lon_min=LON_MIN + (lon_range[0] * RESOLUTION),
                            lon_max=LON_MIN + ((lon_range[1] + 1) * RESOLUTION)
                        )
                        st.plotly_chart(fig, use_container_width=True)

                        if "rollup_matrix_xarray" in st.session_state and selected_method != "xarray":
                            st.subheader("✅ Result Validation")
                            with st.expander("Compare C++ vs xarray results"):
                                xarray_matrix = st.session_state["rollup_matrix_xarray"]
                                diff = matrix - xarray_matrix
                                mask = (matrix >= 0) & (xarray_matrix >= 0)
                                if np.any(mask):
                                    max_diff = float(np.max(np.abs(diff[mask])))
                                    mean_diff = float(np.mean(np.abs(diff[mask])))
                                else:
                                    max_diff = 0.0
                                    mean_diff = 0.0

                                col1, col2, col3 = st.columns(3)
                                col1.metric("Max Difference", f"{max_diff:.6f} mm/hr")
                                col2.metric("Mean Difference", f"{mean_diff:.6f} mm/hr")
                                col3.metric("Match Status", "✅ Verified" if max_diff < 0.01 else "⚠️ Check values")

                                if max_diff < 0.01:
                                    st.success("✅ C++ result matches xarray reference implementation!")
                                else:
                                    st.warning(f"⚠️ Results differ by {max_diff:.4f} mm/hr")
                else:
                    st.info("💡 Heatmaps will appear here after running benchmarks. The matrices are stored in session memory.")

# ============================================================================
# TAB 3: SYNTHETIC BENCHMARK
# ============================================================================

with tab3:
    st.header("🧪 Synthetic Benchmark Suite")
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
    
    synth_operation = st.radio("Operation", ["Full", "Rollup"], horizontal=True, key="synth_op")
    
    st.subheader("Implementations")
    col1, col2 = st.columns(2)
    with col1:
        st.write("**C++ Methods**")
        use_synth_cpp_seq = st.checkbox("Sequential", value=True, key="synth_cpp_seq")
        use_synth_cpp_static = st.checkbox("Static", value=True, key="synth_cpp_static")
    with col2:
        st.write("**Parallel**")
        use_synth_cpp_dynamic = st.checkbox("Dynamic", value=True, key="synth_cpp_dynamic")
        use_synth_cpp_omp = st.checkbox("OpenMP", value=True, key="synth_cpp_omp")
    
    if st.button("▶ Run Synthetic Benchmarks", key="synth_run"):
        with st.spinner("Generating data and running benchmarks..."):
            data = generate_synthetic_cube(synth_lat, synth_lon, synth_time)
            results = []
            
            if use_synth_cpp_seq:
                time_ms, res = run_benchmark_cpp(synth_operation.lower(), "seq", synth_lat, synth_lon, synth_time, data_array=data)
                if time_ms is not None:
                    results.append(("Sequential", time_ms, res))
            
            if use_synth_cpp_static:
                time_ms, res = run_benchmark_cpp(synth_operation.lower(), "static", synth_lat, synth_lon, synth_time,
                                            threads=4, chunk_t=5, chunk_lat=10, chunk_lon=10, data_array=data)
                if time_ms is not None:
                    results.append(("Static", time_ms, res))
            
            if use_synth_cpp_dynamic:
                time_ms, res = run_benchmark_cpp(synth_operation.lower(), "dynamic", synth_lat, synth_lon, synth_time,
                                            threads=4, chunk_t=5, chunk_lat=10, chunk_lon=10, granularity=4, data_array=data)
                if time_ms is not None:
                    results.append(("Dynamic", time_ms, res))
            
            if use_synth_cpp_omp:
                time_ms, res = run_benchmark_cpp(synth_operation.lower(), "omp", synth_lat, synth_lon, synth_time,
                                            threads=4, chunk_t=5, chunk_lat=10, chunk_lon=10, data_array=data)
                if time_ms is not None:
                    results.append(("OpenMP", time_ms, res))
        
        if results:
            df = plot_results_table(results)
            st.dataframe(df, use_container_width=True)
            
            if "Speedup" in df.columns:
                fig = plot_speedup_chart(df, f"Synthetic {synth_operation}: Speedup vs Sequential")
                st.plotly_chart(fig, use_container_width=True)

# ============================================================================
# TAB 4: ANALYSIS
# ============================================================================

with tab4:
    st.header("📈 Results Analysis")
    st.markdown("Interpret benchmark results and compare strategies")
    
    st.subheader("Key Metrics")
    st.markdown("""
    - **Speedup**: `Sequential Time / Method Time` - how much faster with parallelization
    - **Efficiency**: `Speedup / Number of Threads (4)` - how well threads are utilized (100% = perfect scaling)
    - **Baseline**: Sequential execution is the reference point (speedup = 1.0)
    """)
    
    st.subheader("Expected Performance")
    expected = pd.DataFrame({
        'Method': ['Sequential', 'Static', 'Dynamic', 'OpenMP', 'xarray'],
        'Best Case Speedup': ['1.0', '~3.5-4.0', '~3.5-4.0', '~3.5-4.0', '~0.8-1.2'],
        'Typical Efficiency': ['100%', '85-95%', '85-95%', '80-90%', 'N/A'],
        'When to Use': [
            'Baseline reference',
            'Uniform work distribution',
            'Skewed/varying workloads',
            'Simple parallelism',
            'Reference implementation'
        ]
    })
    st.dataframe(expected, use_container_width=True)
    
    st.subheader("Full vs Rollup Operations")
    st.markdown("""
    | Aspect | Full | Rollup |
    |--------|------|--------|
    | **Output** | Scalar (1 value) | Matrix (LAT×LON) |
    | **Time Complexity** | O(T×LAT×LON) | O(T×LAT×LON) |
    | **Output Size** | Small (8 bytes) | Large (LAT×LON×4 bytes) |
    | **Use Case** | Global statistics | Spatial heatmap |
    | **Memory** | Minimal | Moderate (for output) |
    """)

# ============================================================================
# TAB 5: DOCUMENTATION
# ============================================================================

with tab5:
    st.header("📖 Documentation")
    
    st.subheader("Algorithm Overview")
    st.markdown("""
    ### Full Aggregation (Scalar)
    Compute average value over region [lat₀, lat₁) × [lon₀, lon₁) × [t₀, t₁):
    
    ```
    mean = Σ(valid values in region) / count(valid values)
    ```
    
    Invalid values (marked -9999) are excluded from both numerator and denominator.
    Result is a single floating-point number.
    
    ### Rollup Aggregation (2D Matrix)
    Compute spatial mean for each (lat, lon) cell, collapsing time dimension:
    
    ```
    result[i,j] = Σ_t(values[t,i,j] where valid) / count(valid values along t)
    ```
    
    Output is a LAT×LON matrix where each cell contains the mean precipitation over the time range.
    """)
    
    st.subheader("Parallelization Strategies")
    st.markdown("""
    ### Sequential (Baseline)
    - Simple triple-nested loop: `for t in range(T): for lat in range(LAT): for lon in range(LON)`
    - No parallelization overhead
    - Reference for speedup calculation
    
    ### Static Partitioning
    - Divide cube into fixed-size chunks before execution
    - Pre-assign chunks to threads (no synchronization)
    - Each thread maintains local aggregation variables
    - Merge results at end (single reduction pass)
    - **Pro**: Simple, predictable, no runtime overhead
    - **Con**: Load imbalance if work is skewed (e.g., sparse data)
    
    ### Dynamic Partitioning
    - Threads grab chunks on-demand via atomic counter
    - Each thread processes chunk, updates local state
    - Better load balancing than static
    - Granularity parameter controls batch size
    - **Pro**: Adapts to varying chunk costs
    - **Con**: Atomic counter overhead on shared memory
    
    ### OpenMP (`#pragma omp parallel for`)
    - Uses OpenMP directives with `collapse(3)` for nested loops
    - Runtime automatically handles scheduling & load balancing
    - Custom reduction clause for aggregation
    - **Pro**: Easy to code, mature implementation
    - **Con**: Less control than manual threading, harder to tune
    """)
    
    st.subheader("Data Source: GPM DPR")
    st.markdown("""
    **NASA Global Precipitation Measurement (GPM) - Dual-Frequency Precipitation Radar**
    - **Satellites**: GPM Core Observatory (polar orbit)
    - **Coverage**: ±65° latitude
    - **Resolution**: 5 km × 5 km pixels (aggregated to 0.25° grid here)
    - **Bands**: Ku-band (13.6 GHz) + Ka-band (35.5 GHz)
    - **Product**: Near-Surface Rainfall (NSR) in mm/hr
    - **Temporal**: Hourly measurements when satellite passes overhead
    
    **Why is data sparse?**
    - Satellite only observes along orbital swath (~245 km wide)
    - Orbital period ~93 minutes creates gaps between passes
    - Radar signal weakens in heavy precipitation → missing values
    - Invalid measurements (-9999) marked in dataset
    - Only ~8.8% of grid cells have data in typical time window
    """)
    
    st.subheader("Implementation Details")
    st.markdown("""
    - **Language**: C++ (with C++17 features, OpenMP)
    - **Parallelism**: Manual threading + OpenMP pragmas
    - **Data Structures**: SimpleCube template for 3D arrays
    - **Compilation**: g++ with -O3 optimization + -fopenmp
    - **Reference**: Python/xarray for correctness validation
    """)
    
    st.subheader("References")
    st.markdown("""
    - Gray et al., "Data Cube: A Relational Aggregation Operator" (1997)
    - NASA GPM Mission: https://gpm.nasa.gov/
    - OpenMP 5.0 Specification
    """)
# New Experiments tab
with tab6:
    st.header("🧪 Experiments")
    st.markdown("### Benchmark Results and Plots")
    
    # Paths
    data_dir = pathlib.Path(__file__).parent / "scripts" / "data"
    plot_dir = pathlib.Path(__file__).parent / "scripts" / "plots"
    
    # List of experiment CSV files and corresponding plot images
    experiments = [
        ("exp1_size.csv", "exp1.png", "Experiment 1: Time vs Size"),
        ("exp2_threads.csv", "exp2.png", "Experiment 2: Time vs Threads"),
        ("exp3_chunk.csv", "exp3.png", "Experiment 3: Time vs Chunk Size"),
        ("exp4_counter.csv", "exp4.png", "Experiment 4: Time vs Counter (Granularity)")
    ]
    
    for csv_file, img_file, title in experiments:
        csv_path = data_dir / csv_file
        img_path = plot_dir / img_file
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                st.subheader(title)
                st.dataframe(df, use_container_width=True)
            except Exception as e:
                st.error(f"Failed to load {csv_file}: {e}")
        if img_path.exists():
            st.image(str(img_path), caption=title, use_column_width=True)

    
