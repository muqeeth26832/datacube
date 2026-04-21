# Climate DataCube OLAP - Commands & Usage

## Overview

A Streamlit web app for performing OLAP experiments on GPM DPR India precipitation data. Compares C++ parallel implementations (Sequential, Pthread Static, Pthread Dynamic, OpenMP) against Python/xarray reference for correctness and speed.

---

## Quick Start

```bash
cd /home/muqeeth26832/Desktop/sem6/PCP/mp/datacube

# Install dependencies
pip install -r requirements.txt

# Compile C++ binary
./compile.sh

# Run Streamlit app
streamlit run app.py
```

---

## Files

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit web app |
| `benchmark.cpp` | C++ benchmark binary source |
| `compile.sh` | Compile script (Linux/Mac) |
| `requirements.txt` | Python dependencies |
| `src/loader/zarr_loader.py` | Zarr data loader → builds 3D datacube |
| `aaaa/xarray_ops.py` | Python/xarray reference implementations |
| `src/olap/full.h` | C++ OLAP operations (Seq/Static/Dynamic/OMP) |
| `src/cube/simple_cube.h` | 3D cube data structure |
| `work.md` | Software Functional Description |

---

## C++ Binary Usage

```bash
# Sequential
./benchmark seq LAT LON TIME

# Static threading
./benchmark static LAT LON TIME THREADS CHUNK_T CHUNK_LAT CHUNK_LON

# Dynamic threading
./benchmark dynamic LAT LON TIME THREADS CHUNK_T CHUNK_LAT CHUNK_LON CHUNKS_PER_THREAD

# OpenMP
./benchmark omp LAT LON TIME
```

**Output**: `execution_time_ms,result_value`

---

## Data

- **Source**: `/media/muqeeth26832/KALI LINUX/GPM_DPR_India_2024.zarr/2D`
- **Variables**: lat, lon, nsr (near surface rainfall), timestamps
- **Points**: 15,643,524 (flattened)
- **Grid**: India (lat 5°-40°, lon 65°-100°, 0.25° resolution)
- **Datacube**: [time][lat][lon] = [T × 140 × 140]

---

## Plot Colors

| Implementation | Color |
|---------------|-------|
| Sequential | #00CC96 (green) |
| Pthread Static | #636EFA (blue) |
| Pthread Dynamic | #EF553B (red) |
| OpenMP | #FECB52 (yellow) |
| xarray | #AB63EA (purple) |

---

## Experiments

| Exp | Description | X Values |
|-----|-------------|---------|
| 1 | Time vs Area Size | 1000-5000 |
| 2 | Time vs Threads | 2,4,8,16,32 |
| 3 | Time vs Chunk | 10-50 |
| 4 | Time vs Granularity | 1-10 |

CSV cache: `experiments/results/*.csv`

---

## Streamlit App Sections

1. **Map Explorer** - Load datacube, view lat/lon/time ranges, run operations
2. **Experiments** - Run 4 benchmark experiments, view charts

**Features:**
- Dark/Light theme toggle (sidebar)
- Colored plots
- Correctness verification
- CSV caching
- Download buttons