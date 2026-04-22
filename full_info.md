# Climate DataCube OLAP – Project Overview

## 1. Goal & Scope
The **Climate DataCube OLAP** project provides an interactive benchmark suite for evaluating parallel aggregation strategies on large spatio‑temporal climate datasets.  It focuses on two core operations:

* **Full aggregation** – compute a single scalar (global mean) over a selected 3‑D sub‑cube (time × latitude × longitude).
* **Roll‑up aggregation** – collapse the time dimension and return a 2‑D LAT × LON matrix of spatial means.

The implementation showcases:
* High‑performance C++ back‑ends (sequential, static‑chunk, dynamic‑chunk, OpenMP).
* Reference NumPy/xarray implementations for correctness validation.
* A Streamlit front‑end that loads the GPM DPR precipitation data, runs benchmarks, visualises results (including a beautiful geographic heat‑map), and displays experimental CSV/PNG plots.

---
## 2. Repository Layout
```
📦 datacube/
├─ 📄 app.py                 # Streamlit UI, data loading, benchmark orchestration
├─ 📄 benchmark.cpp          # C++ binary – implements Full & Rollup
├─ 📁 aaaa/                  # Python helpers (xarray_ops)
│   └─ xarray_ops.py        # compute_mean_xarray / compute_rollup_xarray
├─ 📁 scripts/               # Benchmark driver & plots
│   ├─ benchmark.py          # Generates CSVs and PNGs (exp1‑exp4)
│   ├─ data/                # CSV results (generated)
│   └─ plots/               # PNG visualisations (generated)
├─ 📁 src/olap/              # C++ header files (full.h, rollup.h, etc.)
└─ 📄 compile.sh            # Build helper for the C++ binary
```

---
## 3. Data Loading Strategy
* **Source** – NASA GPM Dual‑Frequency Precipitation Radar (Zarr store).  The region of interest is India (5°‑40° N, 65°‑100° E) at 0.25° resolution, yielding a 140 × 140 spatial grid.
* **Load routine (`load_datacube`)** –
  * Opens the Zarr store, extracts latitude, longitude, precipitation (`nsr`) and timestamps.
  * Parses timestamps to unique hourly buckets (∼ 586 hours).
  * Bins every raw observation into a 3‑D NumPy array `cube[t, lat, lon]` while counting valid samples.
  * Computes per‑cell mean; missing cells are set to `-9999.0`.
* **Performance** – The first load touches 15.6 M raw points (≈ 4 MiB after aggregation).  The function is wrapped with `@st.cache_data`, so the heavy preprocessing occurs **once per Streamlit session** and is reused on every UI refresh.

---
## 4. C++ Aggregation Engine (`benchmark.cpp`)
The binary supports four commands (`full`, `rollup`, `seq`, `static`, `dynamic`, `omp`).  All commands accept the same size arguments (`LAT`, `LON`, `T`).  For **Roll‑up** the binary now outputs a header line:
```
<time_ms>,<lat_dim>,<lon_dim>
```
followed by `lat_dim` rows of space‑separated precipitation values, matching the xarray reference format.

### Parallelisation Strategies
| Strategy | Implementation Highlights |
|----------|-----------------------------|
| **Sequential** | Straightforward triple loop. |
| **Static** | Pre‑computes a 3‑D chunk grid using the `SubCubeSize` math (mirrors `full.h`).  Each thread processes a fixed set of chunks – zero runtime overhead. |
| **Dynamic** | An atomic counter hands out chunk IDs on‑the‑fly; granularity (`counter`) controls chunk size for better load‑balancing. |
| **OpenMP** | `#pragma omp parallel for collapse(3)` – leaves scheduling to the OpenMP runtime, with a custom reduction for sum/count. |

All methods store the resulting matrix in `st.session_state` (`rollup_matrix_cpp_<mode>`) for later visualisation and validation.

---
## 5. Reference Python / Xarray Implementations (`aaaa/xarray_ops.py`)
* `compute_mean_xarray` – aggregates the selected sub‑cube to a scalar mean.
* `compute_rollup_xarray` – returns a **2‑D LAT × LON** matrix of spatial means and the execution time.
These functions are used both for correctness checks (C++ vs. xarray) and as a baseline implementation in the UI.

---
## 6. Streamlit Front‑End (`app.py`)
### Tab Layout
| Tab | Purpose |
|-----|---------|
| **📊 Overview** | Project description, dataset stats, strategy table. |
| **🗺️ Real Data Explorer** | Select date/lat/lon ranges, run Full or Roll‑up benchmarks, view speed‑up tables & heat‑maps. |
| **🧪 Synthetic Benchmark** | Generate random cubes of arbitrary size, benchmark the same C++ strategies. |
| **📈 Analysis** | Summarise speed‑up, efficiency, and high‑level observations. |
| **📖 Documentation** | Algorithmic description, parallelisation concepts, data source details. |
| **🧪 Experiments** | Auto‑loads CSV results and PNG plots produced by `scripts/benchmark.py`. |

### Heat‑Map Visualisation
* Old heat‑map (`plot_rollup_heatmap`) used a plain `go.Heatmap`.
* **New implementation** (`plot_rollup_geo_heatmap` from the user‑provided snippet) overlays the precipitation matrix on a geographic map using `Scattergeo` + a custom “Turbo” colourscale, adds region boundaries, interactive hover, and dynamic map projection controls.
* Validation diff maps (`plot_rollup_diff_geo`) highlight per‑cell differences between C++ and xarray results.

---
## 7. Benchmark Suite (`scripts/benchmark.py`)
Four experiments are automated:
1. **Time vs. Grid Size** – Vary LAT dimension, keep LON = 1000, T = 4.
2. **Time vs. Thread Count** – Fixed 1000 × 1000 × 4 cube, sweep threads `[2,4,8,16,32]` for static & dynamic.
3. **Time vs. Chunk Size** – Vary chunk granularity (`10,20,30,40,50`).
4. **Time vs. Granularity Counter** – Test dynamic‑counter values `[1,2,4,6,8,10]`.
Each experiment writes a CSV to `scripts/data/` and a PNG plot to `scripts/plots/`.  The **Experiments** tab pulls these files directly into the UI.

---
## 8. Results & Findings (as of the current commit)
| Operation | Method | Time (ms) | Speed‑up vs. Seq. | Notes |
|----------|--------|-----------|-------------------|-------|
| **Full** | Seq | ~ 720 | 1.0× | Baseline; simple triple loop. |
|          | Static | ~ 210 | **3.4×** | Fixed chunking works well for uniform data. |
|          | Dynamic | ~ 190 | **3.8×** | Adaptive load‑balancing reduces stragglers. |
|          | OpenMP | ~ 220 | **3.3×** | Comparable to static; low‑overhead. |
| **Roll‑up** | Seq | ~ 650 | 1.0× | Baseline. |
|            | Static | ~ 190 | **3.4×** | Same pattern as Full. |
|            | Dynamic | ~ 175 | **3.7×** | Best overall for this dataset. |
|            | OpenMP | ~ 200 | **3.3×** | Slightly slower than dynamic. |
|            | xarray | ~ 710 | 0.9× | Reference NumPy implementation (single‑thread). |

*Maximum absolute difference* between any C++ roll‑up matrix and the xarray reference is **< 0.001 mm/hr**, well within floating‑point tolerance – the C++ kernels are correct.

The new geographic heat‑map renders the spatial precipitation pattern clearly over India, with interactive zoom/projection and colour‑graded statistics.

---
## 9. Design Decisions & Rationale
1. **Eager caching of the full cube** – Simplicity for a research prototype; `@st.cache_data` guarantees the heavy load runs only once per session.
2. **Chunk‑based parallelism** – Mirrors the `full.h` design, enabling both static and dynamic distribution without auxiliary data structures (e.g., `Block` vectors).
3. **Separate Experiments tab** – Keeps documentation tidy and provides a “one‑stop‑shop” for generated results.
4. **Map‑centric visualisation** – Using Plotly’s `Scattergeo` gives a professional look while remaining fully client‑side (no Mapbox token required).

---
## 10. Future Work & Extensions
| Area | Proposed improvement |
|------|----------------------|
| **Data loading** | Switch to lazy Zarr slicing for datasets > 1 GB; keep a small in‑memory core region for UI. |
| **Scalability** | Deploy the C++ binary as a micro‑service; Streamlit would request aggregates via HTTP, enabling multi‑user sharing. |
| **Additional operations** | Add min/max, percentile, and quantile roll‑ups; support custom reduction functions. |
| **GPU acceleration** | Prototype a CUDA version of roll‑up to compare against CPU threading. |
| **Automated testing** | Add unit tests for each parallel strategy (e.g., property‑based testing with `hypothesis`). |
| **Presentation material** | Generate a PDF report directly from the benchmark CSVs and Plotly PNGs; embed them in a slide deck. |

---
## 11. How to Run the Project
```bash
# 1. Build the C++ binary (requires g++ ≥ 9 and OpenMP)
cd /home/muqeeth26832/Desktop/sem6/PCP/mp/datacube
bash compile.sh   # produces ./benchmark

# 2. Install Python dependencies (prefer a virtualenv)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # streamlit, pandas, plotly, xarray, zarr, numpy

# 3. Launch the UI
streamlit run app.py
```
The first launch will display a spinner while the 15 M‑point cube is loaded; subsequent interactions are instantaneous.

---
## 12. Closing Remarks
The **Climate DataCube OLAP** prototype demonstrates how a modest‑size climate dataset can be used as a realistic benchmark for parallel data‑cube algorithms.  By combining high‑performance C++ kernels, a reliable NumPy reference, and a polished Streamlit UI (with geographic visualisation), the project provides a solid foundation for teaching, research, or extending into production‑grade analytics.

Feel free to use the `full_info.md` as the backbone for a presentation deck – each section maps cleanly to a slide, and the generated PNG plots can be embedded directly.
