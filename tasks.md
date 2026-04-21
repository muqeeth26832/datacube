# Tasks: GPM/DPR Data Cube Loader & Visualizer

## Overview

Build a C++ data loader that converts flat GPM/DPR observations into a 3D datacube, with parallel aggregation strategies and Python visualization.

---

## app-core (C++ Backend)

### Phase 1: Data Loading & Cube Construction

- [ ] **1.1** Read Zarr format from disk
  - Parse .zarray metadata files
  - Read chunk files (binary with zlib decompression)
  - Load: lat, lon, nsr, timestamps arrays

- [ ] **1.2** Discretize coordinates to grid bins
  - Latitude bin size: 0.25° (GPM G2 resolution)
  - Longitude bin size: 0.25°
  - Time bin: hourly or daily

- [ ] **1.3** Build 3D datacube structure
  - Shape: `(n_time_bins, n_lat_bins, n_lon_bins)`
  - Store: vector of nsr values per cell (sparse)
  - Handle: multiple observations per cell

- [ ] **1.4** Persist cube to disk
  - Binary format for fast reload
  - Or use existing Zarr with 3D layout

### Phase 2: Query Engine & Aggregations

- [ ] **2.1** Range query interface
  - Input: lat_min, lat_max, lon_min, lon_max, time_start, time_end
  - Output: list of values in range

- [ ] **2.2** Implement aggregation functions
  - MEAN, SUM, MAX, MIN, COUNT, STD, PERCENTILE

- [ ] **2.3** Parallel aggregation strategies (from existing benchmark)
  - [ ] Sequential (FullSeq)
  - [ ] Static partitioning (FullStatic)
  - [ ] Dynamic partitioning (FullDynamic)
  - [ ] OpenMP collapse (FullOMPSimple)

- [ ] **2.4** Compare performance across strategies
  - Vary cube dimensions
  - Vary thread counts
  - Measure speedup, efficiency

### Phase 3: Python Bridge

- [ ] **3.1** PyBind11 wrapper
  - Export: DataCube class
  - Export: query() function
  - Export: AggregationType enum

- [ ] **3.2** Arrow IPC output (optional)
  - Faster zero-copy for large results

- [ ] **3.3** CLI interface
  - `./loader --build --input <zarr_path> --output <cube_path>`
  - `./loader --query --cube <path> --lat 20 30 --lon 75 85 --time 2024-06-01 2024-06-30 --agg mean`

---

## app-ui (Python Visualization)

### Phase 4: Streamlit Frontend

- [ ] **4.1** Basic Streamlit setup
  - Title, sidebar layout
  - Requirements: streamlit, pydeck/folium, plotly

- [ ] **4.2** Query controls
  - Lat/Lon range sliders
  - Date range picker
  - Aggregation function dropdown

- [ ] **4.3** Visualizations
  - [ ] Heatmap: spatial rainfall distribution (pydeck/folium)
  - [ ] Time series: daily/weekly aggregations (plotly)
  - [ ] Histogram: nsr distribution
  - [ ] 3D surface: lat × lon × time (plotly)

- [ ] **4.4** Performance dashboard
  - Show execution time per strategy
  - Compare strategies visually

### Phase 5: Integration & Polish

- [ ] **5.1** Connect Streamlit to C++ via PyBind11
- [ ] **5.2** Add caching for repeated queries
- [ ] **5.3** Error handling for out-of-bounds queries
- [ ] **5.4** Responsive layout for different screen sizes

---

## File Structure

```
datacube/
├── src/
│   ├── loader/
│   │   ├── zarr_reader.cpp      # 1.1
│   │   ├── zarr_reader.h
│   │   ├── cube_builder.cpp    # 1.2-1.4
│   │   └── cube_builder.h
│   ├── query/
│   │   ├── query_engine.cpp    # 2.1
│   │   ├── query_engine.h
│   │   ├── aggregators.cpp     # 2.2
│   │   └── aggregators.h
│   ├── parallel/
│   │   └── (reuse from olap/)  # 2.3-2.4
│   ├── io/
│   │   ├── pybind_wrapper.cpp  # 3.1
│   │   └── cli.cpp            # 3.3
│   └── main.cpp
├── python/
│   ├── app.py                  # 4.1-4.4
│   ├── requirements.txt
│   └── visualizations/
│       ├── heatmap.py
│       ├── timeseries.py
│       └── dashboard.py
├── tests/
│   ├── test_zarr_reader.cpp
│   ├── test_cube_builder.cpp
│   └── test_aggregators.cpp
├── data/
│   └── sample/                 # Small sample for testing
├── notes/
│   └── 1.md
├── CMakeLists.txt
├── README.md
├── vision.md
├── recommendation.md
├── tasks.md                    # ← this file
└── main.ipynb
```

---

## Dependencies

### C++
- zlib (for Zarr decompression)
- PyBind11 (optional, for Python binding)
- OpenMP (for parallel strategies)

### Python
- streamlit
- numpy
- xarray
- pydeck / folium
- plotly
- pybind11 (to load C++ module)

---

## Milestones

| Milestone | Deliverable | Target |
|-----------|-------------|--------|
| M1 | Zarr reader + basic cube builder | Week 1-2 |
| M2 | Query engine with all aggregations | Week 3 |
| M3 | Parallel strategies working | Week 4 |
| M4 | PyBind11 + CLI | Week 5 |
| M5 | Streamlit app with heatmap | Week 6 |
| M6 | All visualizations + comparison | Week 7 |
| M7 | Testing + documentation | Week 8 |

---

## Comparison: Flat vs Cube Approach

| Aspect | Flat (Original) | 3D Cube (New) |
|--------|-----------------|---------------|
| Storage | 15.6M observations | Discretized bins |
| Query speed | O(N) scan | O(bins) direct access |
| Memory | Higher (full arrays) | Lower (sparse cells) |
| Build time | None | One-time cost |
| Flexibility | Any coordinate | Fixed grid only |

**Goal**: Compare both approaches with same parallel strategies!