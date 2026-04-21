#!/usr/bin/env python3
"""
Climate DataCube OLAP - Streamlit App
"""

import os
import time
import tempfile
import subprocess
import pathlib
import datetime

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import zarr

ZARR_PATH = "/media/muqeeth26832/KALI LINUX/GPM_DPR_India_2024.zarr/2D"

LAT_MIN, LAT_MAX = 5.0, 40.0
LON_MIN, LON_MAX = 65.0, 100.0
RESOLUTION = 0.25

APP_DIR = pathlib.Path(__file__).parent
BENCHMARK = APP_DIR / "benchmark"

st.set_page_config(page_title="Climate DataCube OLAP", layout="wide")

def load_datacube():
    """Load full datacube into memory."""
    z = zarr.open(ZARR_PATH, mode='r')
    lat = z['lat'][:]
    lon = z['lon'][:]
    nsr = z['nsr'][:]
    timestamps = z['timestamps'][:]
    
    lat_bins = int(np.ceil((LAT_MAX - LAT_MIN) / RESOLUTION))
    lon_bins = int(np.ceil((LON_MAX - LON_MIN) / RESOLUTION))
    
    # Parse timestamps
    unique_hours = []
    hour_set = set()
    for ts in timestamps:
        if isinstance(ts, bytes): ts = ts.decode('utf-8')
        hour = ts[:13] if len(ts) >= 13 else ts
        if hour not in hour_set:
            hour_set.add(hour)
            unique_hours.append(hour)
    unique_hours.sort()
    time_steps = len(unique_hours)
    hour_to_t = {h: i for i, h in enumerate(unique_hours)}
    
    # Build 3D cube
    cube = np.zeros((time_steps, lat_bins, lon_bins), dtype=np.float32)
    count = np.zeros((time_steps, lat_bins, lon_bins), dtype=np.int32)
    
    inv_res = 1.0 / RESOLUTION
    for i in range(len(lat)):
        lat_val, lon_val, nsr_val = lat[i], lon[i], nsr[i]
        if lat_val < LAT_MIN or lat_val > LAT_MAX: continue
        if lon_val < LON_MIN or lon_val > LON_MAX: continue
        if nsr_val < -9000: continue
        
        ts = timestamps[i]
        if isinstance(ts, bytes): ts = ts.decode('utf-8')
        hour = ts[:13] if len(ts) >= 13 else ts
        if hour not in hour_to_t: continue
        
        t = hour_to_t[hour]
        lat_idx = int((lat_val - LAT_MIN) * inv_res)
        lon_idx = int((lon_val - LON_MIN) * inv_res)
        
        if lat_idx < lat_bins and lon_idx < lon_bins:
            cube[t, lat_idx, lon_idx] += nsr_val
            count[t, lat_idx, lon_idx] += 1
    
    mask = count > 0
    cube[mask] = cube[mask] / count[mask]
    cube[~mask] = -9999.0
    
    return {'cube': cube, 'lat_bins': lat_bins, 'lon_bins': lon_bins, 'time_steps': time_steps, 'hours': unique_hours}

# Load on startup
if 'datacube' not in st.session_state:
    with st.spinner("Loading 15M points into memory..."):
        st.session_state.datacube = load_datacube()
        hours = st.session_state.datacube['hours']
        first = datetime.datetime.strptime(hours[0], "%Y-%m-%dT%H")
        last = datetime.datetime.strptime(hours[-1], "%Y-%m-%dT%H")
        st.session_state.start_datetime = first
        st.session_state.end_datetime = last
    st.rerun()

dc = st.session_state.datacube
if 'theme' not in st.session_state:
    st.session_state.theme = "dark"

def set_theme(theme):
    st.session_state.theme = theme
    pio.templates.default = "plotly_dark" if theme == "dark" else "plotly_white"

def run_cpp(mode, lat, lon, t, threads=16, chunk_t=2, chunk_lat=10, chunk_lon=10, chunks_per_thread=4, data_array=None):
    if not BENCHMARK.exists():
        return None, "Binary not found"
    args = [str(BENCHMARK), mode, str(lat), str(lon), str(t)]
    temp_file = None
    if data_array is not None:
        temp_file = APP_DIR / "temp.bin"
        with open(temp_file, 'wb') as f:
            f.write(data_array.tobytes())
        args.extend(["--data-file", str(temp_file)])
    if mode == "static":
        args.extend([str(threads), str(chunk_t), str(chunk_lat), str(chunk_lon)])
    elif mode == "dynamic":
        args.extend([str(threads), str(chunk_t), str(chunk_lat), str(chunk_lon), str(chunks_per_thread)])
    result = subprocess.run(args, capture_output=True, text=True, timeout=300)
    if temp_file and os.path.exists(temp_file):
        os.unlink(temp_file)
    if result.returncode != 0:
        return None, result.stderr
    if ',' in result.stdout:
        time_ms, res = result.stdout.strip().split(',')
        return float(time_ms), float(res)
    return None, result.stdout

def run_xarray(cube, t_range, lat_range, lon_range):
    start = time.perf_counter()
    subset = cube[t_range[0]:t_range[1], lat_range[0]:lat_range[1], lon_range[0]:lon_range[1]]
    valid = subset[subset >= 0]
    result = float(np.mean(valid)) if len(valid) > 0 else -1.0
    return (time.perf_counter() - start) * 1000.0, result

def plot_datamap(cube, time_idx, title=None):
    """Simple heatmap showing data coverage."""
    lat_bins, lon_bins = cube.shape[1], cube.shape[2]
    lat_coords = np.array([LAT_MIN + i * RESOLUTION for i in range(lat_bins)])
    lon_coords = np.array([LON_MIN + i * RESOLUTION for i in range(lon_bins)])
    
    data = cube[time_idx]
    data = np.where(data < -9000, np.nan, data)
    
    fig = go.Figure(go.Heatmap(
        z=data, x=lon_coords, y=lat_coords,
        colorscale='Blues',
        colorbar=dict(title="NSR (mm/hr)"),
        zmin=0, zmax=10
    ))
    
    fig.update_layout(
        title=title or f"Data at {dc['hours'][time_idx]}",
        xaxis_title="Longitude (65-100°)",
        yaxis_title="Latitude (5-40°)",
        template="plotly_dark" if st.session_state.theme == "dark" else "plotly_white",
        width=700, height=500
    )
    return fig

# MAIN UI
st.title("Climate DataCube OLAP")

st.sidebar.title("Settings")
theme = st.sidebar.radio("Theme", ["dark", "light"], horizontal=True)
set_theme(theme)
section = st.sidebar.radio("Section", ["Map Explorer", "Data", "Run Benchmarks"])

# ==================== MAP EXPLORER ====================
if section == "Map Explorer":
    st.header("Map Explorer - Select Data Region")
    
    # Just show region info without map
    st.info(f"Data covers: India region (Lat {LAT_MIN}°-{LAT_MAX}°, Lon {LON_MIN}°-{LON_MAX}°)")
    st.info(f"Grid: {dc['lat_bins']} x {dc['lon_bins']} = {dc['lat_bins']*dc['lon_bins']} points")
    st.info(f"Time steps: {dc['time_steps']} hourly frames")
    
    # Date selection
    st.subheader("Select Date Range")
    start_dt = st.session_state.start_datetime
    end_dt = st.session_state.end_datetime
    st.info(f"Valid Range: {start_dt.date()} to {end_dt.date()}")
    date_range = st.date_input("Date Range", [start_dt.date(), end_dt.date()])
    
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
        st.info(f"Time Index: {t_start} to {t_end}")
    
    # Region
    st.subheader("Select Region (Lat/Lon)")
    st.info(f"Valid Lat: 0 to {dc['lat_bins']-1} ({LAT_MIN}°-{LAT_MAX}°)")
    st.info(f"Valid Lon: 0 to {dc['lon_bins']-1} ({LON_MIN}°-{LON_MAX}°)")
    col1, col2 = st.columns(2)
    with col1:
        lat_range = st.slider("Latitude", 0, dc['lat_bins']-1, [0, dc['lat_bins']-1])
    with col2:
        lon_range = st.slider("Longitude", 0, dc['lon_bins']-1, [0, dc['lon_bins']-1])
    
    lat_size = lat_range[1] - lat_range[0] + 1
    lon_size = lon_range[1] - lon_range[0] + 1
    time_size = t_end - t_start + 1
    st.info(f"Data Size: {lat_size} x {lon_size} x {time_size} = {lat_size*lon_size*time_size:,} points")
    
    # Run operations
    st.subheader("Run Benchmarks")
    col1, col2, col3, col4, col5 = st.columns(5)
    use_seq = col1.checkbox("Sequential", True)
    use_static = col2.checkbox("Static", True)
    use_dynamic = col3.checkbox("Dynamic", True)
    use_omp = col4.checkbox("OpenMP", True)
    use_xarray = col5.checkbox("xarray", True)
    
    if st.button("Run Operation"):
        results = []
        data_subset = dc['cube'][t_start:t_end+1, lat_range[0]:lat_range[1]+1, lon_range[0]:lon_range[1]+1].astype(np.float32)
        
        if use_seq:
            t, r = run_cpp("seq", lat_size, lon_size, time_size, data_array=data_subset)
            results.append(("Sequential", t, r))
        if use_static:
            t, r = run_cpp("static", lat_size, lon_size, time_size, data_array=data_subset)
            results.append(("Pthread Static", t, r))
        if use_dynamic:
            t, r = run_cpp("dynamic", lat_size, lon_size, time_size, data_array=data_subset)
            results.append(("Pthread Dynamic", t, r))
        if use_omp:
            t, r = run_cpp("omp", lat_size, lon_size, time_size, data_array=data_subset)
            results.append(("OpenMP", t, r))
        if use_xarray:
            t, r = run_xarray(dc['cube'], (t_start, t_end+1), (lat_range[0], lat_range[1]+1), (lon_range[0], lon_range[1]+1))
            results.append(("xarray", t, r))
        
        df = pd.DataFrame(results, columns=["Implementation", "Time (ms)", "Result"])
        base = df[df["Implementation"]=="Sequential"]["Time (ms)"].values[0] if use_seq else None
        if base and base > 0:
            df["Speedup"] = base / df["Time (ms)"]
        st.table(df)

# ==================== DATA TAB ====================
elif section == "Data":
    st.header("Data Description")
    
    st.markdown("""
    ### GPM DPR India Precipitation Data
    
    - **Source**: `/media/muqeeth26832/KALI LINUX/GPM_DPR_India_2024.zarr/2D`
    - **Variables**: lat, lon, nsr (near surface rainfall), timestamps
    - **Total Points**: 15,643,524
    
    ### Datacube Structure
    - **Grid**: India (lat 5°-40°, lon 65°-100°)
    - **Resolution**: 0.25° 
    - **Dimensions**: [time][lat][lon] = [{}][{}][{}]
    - **Time**: Hourly {} to {}
    
    ### Parameters
    - **Latitude**: Geographic latitude (degrees North)
    - **Longitude**: Geographic longitude (degrees East)  
    - **NSR**: Near Surface Rainfall (mm/hr)
    - **Timestamps**: DateTime format: YYYY-MM-DDTHH:MM:SS
    
    ### Why is Data Sparse?
    
    The GPM DPR (Dual-Frequency Precipitation Radar) data appears sparse because:
    
    1. **Swath-based Scanning**: Unlike ground-based radars, DPR is a space-borne radar that scans in "swaths" (~245km wide). The satellite doesn't continuously cover the entire area - it only records data along its orbital path.
    
    2. **Orbital Gaps**: The GPM satellite orbits Earth every ~93 minutes. Between orbits, there are gaps with no data. Over India, this means many grid cells are never observed.
    
    3. **Radar Limitations**: DPR uses Ku-band (13.6 GHz) and Ka-band (35.5 GHz) frequencies. These can be attenuated by heavy rain, blocked by terrain, or have reduced sensitivity over certain surfaces.
    
    4. **Data Quality Flags**: Values marked as -9999 indicate: missing scans, failed measurements, ocean-only coverage areas, or failed quality checks. The algorithm only records precipitation when rain is detected.
    
    5. **Temporal Resolution**: Our hourly aggregation groups all observations within each hour. Even then, many grid cells have no satellite overpass during a given hour.
    
    This is normal for satellite radar data - the sparse coverage is a physical limitation, not an error. The animation above shows how data arrives as discrete satellite passes.
    """.format(dc['time_steps'], dc['lat_bins'], dc['lon_bins'], 
             dc['hours'][0][:10], dc['hours'][-1][:10]))
    
    st.subheader("Sample (Time 0, first 5x5 lat/lon)")
    sample = dc['cube'][0, :5, :5]
    st.write("Shape: 5x5 matrix of NSR values (mm/hr)")
    st.dataframe(pd.DataFrame(sample, 
        columns=[f"Lon {i}" for i in range(5)],
        index=[f"Lat {i}" for i in range(5)]))
    
    st.subheader("Statistics")
    valid_data = dc['cube'][dc['cube'] >= 0]
    st.write(f"Valid points: {valid_data.size:,}")
    st.write(f"Mean NSR: {np.mean(valid_data):.4f} mm/hr")
    st.write(f"Max NSR: {np.max(valid_data):.4f} mm/hr")
    st.write(f"Min NSR: {np.min(valid_data):.4f} mm/hr")
    
    # Show heatmap animation of data over time
    st.subheader("Data Animation - How Data Was Taken")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col1:
        st.write("Use slider or play button")
    with col2:
        auto_play = st.checkbox("Auto Play", value=False)
    with col3:
        speed = st.select_slider("Speed", ["Slow", "Normal", "Fast"])
    
    if auto_play:
        speed_map = {"Slow": 1000, "Normal": 500, "Fast": 200}
        interval = speed_map.get(speed, 500)
        
        # Create animation frames
        frames = []
        for t in range(0, dc['time_steps'], max(1, dc['time_steps']//20)):
            data = dc['cube'][t]
            data = np.where(data < -9000, np.nan, data)
            frames.append(go.Frame(
                data=[go.Heatmap(z=data)],
                name=str(t)
            ))
        
        fig = go.Figure(
            data=[go.Heatmap(z=dc['cube'][0])],
            frames=frames
        )
        
        fig.update_layout(
            title="Rainfall Over Time",
            xaxis_title="Longitude",
            yaxis_title="Latitude",
            template="plotly_dark" if st.session_state.theme == "dark" else "plotly_white",
            width=700, height=500,
            updatemenus=[dict(
                type="buttons",
                showactive=False,
                x=0.5, y=0,
                xanchor="center",
                buttons=[dict(
                    label="▶ Play",
                    method="animate",
                    args=[None, dict(frame=dict(duration=interval, redraw=True), fromcurr=True)]
                ), dict(
                    label="⏸ Pause",
                    method="animate",
                    args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate")]
                )]
            )]
        )
        
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Animation shows rainfall data being collected over time. Each frame = 1 hour.")
    else:
        time_idx_data = st.slider("Select Time", 0, dc['time_steps']-1, 0, key="time_data")
        fig_map = plot_datamap(dc['cube'], time_idx_data)
        st.plotly_chart(fig_map, use_container_width=True)
        st.caption(f"Time: {dc['hours'][time_idx_data]} - Shows NSR (mm/hr) at this hour.")

# ==================== BENCHMARKS TAB ====================
elif section == "Run Benchmarks":
    st.header("Run Benchmarks")
    st.write("Benchmark on synthetic data (fast)")
    
    size = st.select_slider("Grid Size", [100, 500, 1000, 2000, 5000])
    if st.button("Run Benchmark"):
        with st.spinner("Running..."):
            res_seq = run_cpp("seq", size, size, 4)
            res_omp = run_cpp("omp", size, size, 4)
            res_static = run_cpp("static", size, size, 4, threads=8)
            res_dynamic = run_cpp("dynamic", size, size, 4, threads=8)
        
        st.success("Done!")
        st.table(pd.DataFrame([
            ("Sequential", res_seq[0]),
            ("Static (8T)", res_static[0]),
            ("Dynamic (8T)", res_dynamic[0]),
            ("OpenMP", res_omp[0]),
        ], columns=["Mode", "Time (s)"]))

# Compile button
st.sidebar.title("Compile")
if st.sidebar.button("Compile"):
    result = subprocess.run(["bash", str(APP_DIR/"compile.sh")], capture_output=True, text=True)
    if result.returncode == 0:
        st.sidebar.success("Compiled OK")
    else:
        st.sidebar.error(f"Error: {result.stderr}")