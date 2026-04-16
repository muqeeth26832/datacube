# Recommendation: GPM/DPR Precipitation Data Loader & Visualizer

## Project Vision

Build a fast C++ backend for aggregating GPM/DPR precipitation radar data with a Python (Streamlit) frontend for interactive visualization:

```
[User Input: lat/lon range, time range, custom aggregation] 
    → C++ Core (parallel aggregation) 
    → JSON/Arrow result 
    → Streamlit Visualization (heatmap, time-series, 3D)
```

---

## Step 1: Data Loader for GPM/DPR

### Understanding Your Data

GPM/DPR data is in **HDF5** format with:
- **2A-DPR** products: Single-orbit, ~90 min coverage
- Variables: `latitude`, `longitude`, `scanTime`, `precipRate` (mm/hr), `reflectivity`
- Swath dimensions: 49 rays × ~100 scans per orbit
- Temporal: timestamp per scan

### Implementation Plan

| Task | Description |
|------|-------------|
| **1.1 HDF5 Reader** | Use `h5cpp` or `HighFive` to read GPM HDF5 files |
| **1.2 Point Cloud Storage** | Convert to flat array: `[(lat, lon, timestamp, value), ...]` |
| **1.3 Spatial Index** | Build grid index: `grid[lat_idx][lon_idx] → vector<timestamp, value>` |
| **1.4 Metadata** | Store min/max lat, lon, time for query bounds |

### Data Structure Design

```cpp
struct PrecipPoint {
    float lat;
    float lon;
    int64_t timestamp;  // Unix epoch seconds
    float precipRate;   // mm/hr
    float quality;     // quality flag
};

// Spatial grid for fast range queries
// Grid cells: 0.25° × 0.25° (GPM G2 resolution)
class PrecipCube {
    std::vector<PrecipPoint> points;
    std::vector<std::vector<size_t>> spatialIndex;  // lat_bin × lon_bin → point indices
    GridParams bounds;
};
```

### Recommended Libraries

- **h5cpp** or **HighFive** — C++ HDF5 wrapper
- **Zarr** — for chunked storage if data grows beyond memory
- **nlohmann/json** — for output to Python

---

## Step 2: Query Engine with Custom Aggregations

### Query Interface

```cpp
struct Query {
    float lat_min, lat_max;
    float lon_min, lon_max;
    int64_t time_min, time_max;
    AggregationType agg;  // MEAN, SUM, MAX, MIN, COUNT, STD, PERCENTILE
    float percentile;     // for PERCENTILE agg
};

struct QueryResult {
    float value;
    size_t count;
    float execution_time_ms;
};
```

### Aggregation Functions to Support

| Aggregation | Formula | Use Case |
|-------------|---------|----------|
| **MEAN** | $\frac{1}{N}\sum x_i$ | Average precipitation |
| **SUM** | $\sum x_i$ | Total rainfall |
| **MAX** | $\max(x_i)$ | Peak intensity |
| **MIN** | $\min(x_i)$ | Minimum detected |
| **COUNT** | $N$ where $x_i \geq 0$ | Coverage |
| **STD** | $\sqrt{\frac{1}{N}\sum(x_i-\bar{x})^2}$ | Variability |
| **PERCENTILE(p)** | $p^{th}$ value in sorted | Extreme events |

### Parallelization Strategy

Extend your existing `FullStatic` / `FullDynamic`:
- Partition by spatial grid cells
- Use your existing thread pool
- Add reduction for custom aggregations

---

## Step 3: Python Bridge (C++ → Python)

### Options

| Method | Pros | Cons |
|--------|------|------|
| **PyBind11** | Direct function calls, fast | Must compile Python extension |
| **JSON/Arrow IPC** | Language-agnostic, works with many clients | Slight serialization overhead |
| **gRPC** | Distributed, streaming support | More complex setup |

### Recommended: Arrow IPC + PyBind11

1. C++ outputs **Apache Arrow** IPC format
2. Python reads directly into `pandas` / `polars` with zero-copy
3. Streamlit visualizes from DataFrame

```cpp
// C++ outputs Arrow record batch
arrow::Status WriteResult(const QueryResult& result, arrow::MemoryPool* pool);
```

---

## Step 4: Visualization (Streamlit)

### Visualizations to Build

| Visual | Component | Purpose |
|--------|-----------|---------|
| **Heatmap** | `pydeck` or `folium` | Spatial rainfall distribution |
| **Time Series** | `altair` / `plotly` | Temporal trends |
| **Histogram** | `matplotlib` | Distribution analysis |
| **3D Surface** | `plotly` | 3D precipitation field |
| **Animated Map** | `deck.gl` | Time animation |

### Streamlit App Layout

```python
# app.py
st.title("GPM/DPR Precipitation Analyzer")

# Sidebar: Query Controls
lat_range = st.slider("Latitude", -90, 90, (-30, 30))
lon_range = st.slider("Longitude", -180, 180, (60, 100))
time_range = st.date_input("Time Range", ...)
agg_fn = st.selectbox("Aggregation", ["mean", "max", "sum", "std"])

# Query C++ backend
result = query_engine.query(lat_range, lon_range, time_range, agg_fn)

# Display
st.pydeck_chart(heatmap(result))
st.line_chart(time_series(result))
```

---

## Step 5: Optimization for Scale

### Current Constraints & Solutions

| Issue | Solution |
|-------|----------|
| Data exceeds RAM | Chunk with **Zarr**, mmap |
| Slow aggregation | GPU acceleration (CUDA/ROCm) |
| Many concurrent queries | Thread pool + query scheduler |
| Network latency | Local server, cache results |

### Scaling Roadmap

1. **GB scale** (current): In-memory grid, single machine
2. **10+ GB**: Memory-mapped Zarr, on-demand chunk loading
3. **100+ GB**: Distributed MPI across nodes
4. **Cloud**: Serverless Lambda for individual queries

---

## Recommended Implementation Order

```
Phase 1: Loader (Week 1-2)
├── 1.1 Read sample HDF5 file
├── 1.2 Parse lat/lon/time/precip
└── 1.3 Build spatial index

Phase 2: Query Engine (Week 3-4)
├── 2.1 Range query on grid
├── 2.2 Add aggregation functions
└── 2.3 Parallel execution

Phase 3: Python Bridge (Week 5)
├── 3.1 PyBind11 wrapper
├── 3.2 Arrow IPC output
└── 3.3 Basic Python API

Phase 4: Streamlit UI (Week 6)
├── 4.1 Query controls
├── 4.2 Heatmap visualization
└── 4.3 Time series & charts

Phase 5: Benchmark & Optimize (Week 7-8)
├── 5.1 Profile with real data
├── 5.2 Tune chunk sizes
└── 5.3 Add GPU acceleration (optional)
```

---

## Key Files to Create

```
datacube/
├── src/
│   ├── loader/
│   │   ├── hdf5_reader.h       # Read GPM HDF5
│   │   ├── precip_cube.h       # Main data structure
│   │   └── grid_index.h        # Spatial index
│   ├── query/
│   │   ├── query_engine.h      # Range queries
│   │   └── aggregators.h       # All agg functions
│   ├── io/
│   │   └── arrow_writer.h      # Arrow IPC output
│   └── main.cpp                # CLI + server mode
├── python/
│   ├── app.py                  # Streamlit UI
│   ├── client.py               # Python wrapper
│   └── requirements.txt
├── tests/
│   ├── test_loader.cpp
│   └── test_aggregators.cpp
├── data/
│   └── sample/                 # Small sample for testing
├── CMakeLists.txt
├── README.md
└── VISION.md
```

---

## Key References

- **GPM/DPR Format**: https://gpm.nasa.gov/data-access/downloads/gpm
- **HDF5 C++**: https://github.com/HDF5EU/HighFive
- **Arrow IPC**: https://arrow.apache.org/docs/python/ipc.html
- **Polytope** (ECMWF): Similar feature extraction from datacubes
- **Streamlit**: https://streamlit.io/

---

## Summary

This project extends your OLAP benchmark into a **real-world precipitation analysis system**:

1. **C++ backend** → Fast parallel aggregation on GPM/DPR data
2. **Python frontend** → Interactive Streamlit visualizations
3. **Custom aggregations** → Users define their own analysis
4. **Scale-ready** → Zarr chunking for larger datasets

This is a solid research project that combines systems programming (C++), data engineering (HDF5/Arrow), and visualization—very relevant for climate/precipitation research.