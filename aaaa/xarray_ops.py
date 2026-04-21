"""
Python/xarray reference - loads REAL zarr data fresh every time.
Uses zarr library directly (no C++).
"""

import time
import numpy as np
import zarr

ZARR_PATH = "/media/muqeeth26832/KALI LINUX/GPM_DPR_India_2024.zarr/2D"

LAT_MIN = 5.0
LAT_MAX = 40.0
LON_MIN = 65.0
LON_MAX = 100.0
RESOLUTION = 0.25


def build_datacube(zarr_path=ZARR_PATH):
    """Build 3D datacube from real zarr data."""
    z = zarr.open(zarr_path, mode='r')
    
    lat = z['lat'][:]
    lon = z['lon'][:]
    nsr = z['nsr'][:]
    timestamps = z['timestamps'][:]
    
    lat_bins = int(np.ceil((LAT_MAX - LAT_MIN) / RESOLUTION))
    lon_bins = int(np.ceil((LON_MAX - LON_MIN) / RESOLUTION))
    
    unique_hours = []
    hour_set = set()
    for ts in timestamps:
        if isinstance(ts, bytes):
            ts = ts.decode('utf-8')
        hour = ts[:13] if len(ts) >= 13 else ts
        if hour not in hour_set:
            hour_set.add(hour)
            unique_hours.append(hour)
    unique_hours.sort()
    time_steps = len(unique_hours)
    
    cube = np.zeros((time_steps, lat_bins, lon_bins), dtype=np.float32)
    count = np.zeros((time_steps, lat_bins, lon_bins), dtype=np.int32)
    
    hour_to_t = {h: i for i, h in enumerate(unique_hours)}
    inv_res = 1.0 / RESOLUTION
    
    for i in range(len(lat)):
        lat_val = lat[i]
        lon_val = lon[i]
        nsr_val = nsr[i]
        
        if lat_val < LAT_MIN or lat_val > LAT_MAX: continue
        if lon_val < LON_MIN or lon_val > LON_MAX: continue
        if nsr_val < -9000: continue
        
        ts = timestamps[i]
        if isinstance(ts, bytes):
            ts = ts.decode('utf-8')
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
    
    return cube


def get_bounds():
    """Get data bounds."""
    lat_bins = int(np.ceil((LAT_MAX - LAT_MIN) / RESOLUTION))
    lon_bins = int(np.ceil((LON_MAX - LON_MIN) / RESOLUTION))
    dc = build_datacube()
    return {
        'lat_min': LAT_MIN,
        'lat_max': LAT_MIN + (lat_bins - 1) * RESOLUTION,
        'lon_min': LON_MIN,
        'lon_max': LON_MIN + (lon_bins - 1) * RESOLUTION,
        'time_min': 0,
        'time_max': dc.shape[0],
    }


def compute_mean_xarray(t_range=None, lat_range=None, lon_range=None):
    """Compute FULL aggregation on real zarr data (scalar result).
    
    Returns:
        (result: float, exec_time: float in ms)
    """
    dc = build_datacube()
    cube = dc
    
    if t_range is None:
        t_range = (0, cube.shape[0])
    if lat_range is None:
        lat_range = (0, cube.shape[1])
    if lon_range is None:
        lon_range = (0, cube.shape[2])
    
    start_time = time.perf_counter()
    
    subset = cube[t_range[0]:t_range[1], lat_range[0]:lat_range[1], lon_range[0]:lon_range[1]]
    valid = subset[subset >= 0]
    
    if len(valid) > 0:
        result = float(np.mean(valid))
    else:
        result = -1.0
    
    end_time = time.perf_counter()
    exec_time = (end_time - start_time) * 1000.0
    
    return result, exec_time


def compute_rollup_xarray(t_range=None, lat_range=None, lon_range=None):
    """Compute ROLLUP aggregation on real zarr data (2D matrix result).
    
    Collapses time dimension, returns LAT×LON matrix of means.
    
    Returns:
        (result: np.ndarray of shape (lat_len, lon_len), exec_time: float in ms)
    """
    dc = build_datacube()
    cube = dc
    
    if t_range is None:
        t_range = (0, cube.shape[0])
    if lat_range is None:
        lat_range = (0, cube.shape[1])
    if lon_range is None:
        lon_range = (0, cube.shape[2])
    
    start_time = time.perf_counter()
    
    subset = cube[t_range[0]:t_range[1], lat_range[0]:lat_range[1], lon_range[0]:lon_range[1]]
    
    # For each lat, lon cell, compute mean across time
    lat_len = lat_range[1] - lat_range[0]
    lon_len = lon_range[1] - lon_range[0]
    result = np.zeros((lat_len, lon_len), dtype=np.float32)
    
    for i in range(lat_len):
        for j in range(lon_len):
            time_series = subset[:, i, j]
            valid = time_series[time_series >= 0]
            if len(valid) > 0:
                result[i, j] = float(np.mean(valid))
            else:
                result[i, j] = -1.0
    
    end_time = time.perf_counter()
    exec_time = (end_time - start_time) * 1000.0
    
    return result, exec_time


if __name__ == "__main__":
    print("Loading real datacube...")
    dc = build_datacube()
    print(f"Shape: {dc.shape}")
    
    bounds = get_bounds()
    print(f"Bounds: {bounds}")
    
    print("\n--- FULL Aggregation ---")
    result, exec_time = compute_mean_xarray()
    print(f"Full Mean (scalar): {result:.4f}, Time: {exec_time:.2f}ms")
    
    print("\n--- ROLLUP Aggregation ---")
    rollup_result, rollup_time = compute_rollup_xarray()
    print(f"Rollup shape: {rollup_result.shape}, Time: {rollup_time:.2f}ms")
    print(f"Rollup min: {np.min(rollup_result[rollup_result >= 0]):.4f}")
    print(f"Rollup max: {np.max(rollup_result[rollup_result >= 0]):.4f}")
    print(f"Rollup mean: {np.mean(rollup_result[rollup_result >= 0]):.4f}")