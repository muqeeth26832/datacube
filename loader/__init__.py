"""
Data loader - loads zarr data for Python and exports for C++.
"""
import zarr
import numpy as np

ZARR_PATH = "/media/muqeeth26832/KALI LINUX/GPM_DPR_India_2024.zarr/2D"
MAX_ELEMENTS = 10**9

_cached_cube = None
_cached_bounds = None
_cached_grid = None


def load_datacube():
    """
    Load zarr data.
    Returns dict with cube data and bounds.
    """
    global _cached_cube, _cached_bounds, _cached_grid

    if _cached_cube is not None:
        return _cached_cube

    print(f"Loading zarr from {ZARR_PATH}...")
    z = zarr.open(ZARR_PATH, mode='r')

    lat = z['lat'][:]
    lon = z['lon'][:]
    nsr = z['nsr'][:]
    timestamps = z['timestamps'][:]

    n_points = len(lat)
    print(f"Loaded {n_points:,} points")

    if n_points > MAX_ELEMENTS:
        print(f"Truncating to {MAX_ELEMENTS:,}")
        lat = lat[:MAX_ELEMENTS]
        lon = lon[:MAX_ELEMENTS]
        nsr = nsr[:MAX_ELEMENTS]
        timestamps = timestamps[:MAX_ELEMENTS]
        n_points = MAX_ELEMENTS

    _cached_bounds = {
        'lat_min': float(np.min(lat)),
        'lat_max': float(np.max(lat)),
        'lon_min': float(np.min(lon)),
        'lon_max': float(np.max(lon)),
        'time_min': 0,
        'time_max': len(timestamps),
        'n_points': n_points,
    }

    memory_gb = (lat.nbytes + lon.nbytes + nsr.nbytes + timestamps.nbytes) / 1024**3
    print(f"Memory: {memory_gb:.2f} GB")

    _cached_cube = {
        'lat': lat,
        'lon': lon,
        'nsr': nsr,
        'timestamps': timestamps,
        'bounds': _cached_bounds,
    }

    _cached_grid = None

    return _cached_cube


def get_bounds():
    """Get data bounds."""
    global _cached_bounds
    if _cached_bounds is None:
        load_datacube()
    return _cached_bounds


def get_cube():
    """Get cached datacube."""
    global _cached_cube
    if _cached_cube is None:
        load_datacube()
    return _cached_cube


def get_data_subset(lat_min, lat_max, lon_min, lon_max):
    """
    Get nsr data subset filtered by lat/lon bounds.

    Returns:
        numpy array of nsr values (float64)
    """
    cube = get_cube()
    nsr = cube['nsr']
    lat_arr = cube['lat']
    lon_arr = cube['lon']

    mask = (lat_arr >= lat_min) & (lat_arr <= lat_max) & (lon_arr >= lon_min) & (lon_arr <= lon_max)
    return nsr[mask].astype(np.float64)


def clear_cache():
    """Clear cached data."""
    global _cached_cube, _cached_bounds, _cached_grid
    _cached_cube = None
    _cached_bounds = None
    _cached_grid = None