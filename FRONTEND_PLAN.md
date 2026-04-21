# Climate DataCube OLAP - Frontend Design Plan

## Project Overview
**Goal**: Professional frontend for benchmarking parallel OLAP strategies (Full vs Rollup aggregations) on spatiotemporal datacubes.

**Target Audience**: Research professor/evaluator

**Key Features**:
- Real precipitation data (GPM DPR) with interactive map explorer
- Synthetic large-scale datacube testing
- Full aggregation operations (Seq, Static, Dynamic, OpenMP)
- Rollup aggregation operations (same 4 strategies)
- Performance comparison visualizations
- Research documentation

---

## Design Principles

### 1. **Professional & Academic**
- Clean, minimalist UI (avoid clutter)
- Emphasis on scientific correctness
- Show theoretical background
- Compare against literature

### 2. **Two-Mode Operation**
- **Real Mode**: GPM DPR India precipitation (15.6M points)
- **Synthetic Mode**: Generate test datasets up to 10M+ points

### 3. **Clear Comparison Framework**
- Full vs Rollup side-by-side
- Both use same 4 parallelization strategies
- Consistent parameter tuning
- Statistical validation

---

## UI Structure

### Tab 1: **Overview**
- Project title & mission
- Quick stats (data size, operations, parallelization methods)
- Navigation guide
- Key research references

### Tab 2: **Real Data Explorer**
- Interactive lat/lon/date selection
- Data statistics (valid points, coverage, temporal range)
- Run benchmarks on selected region
- Show results table with speedup column

### Tab 3: **Synthetic Benchmark Suite**
- Adjustable datacube dimensions (lat, lon, time)
- Full vs Rollup operation selection
- Parallelization strategies checkboxes
- One-click "Run Comprehensive Benchmark"
- Results with visualizations (speedup, time breakdown)

### Tab 4: **Results Analysis**
- Comparison charts
  - Speedup vs thread count
  - Full vs Rollup performance
  - Sequential baseline
- Efficiency metrics (parallel efficiency = speedup/threads)

### Tab 5: **Documentation**
- Algorithm descriptions
- GPM DPR data format
- Research context
- How to interpret results

---

## Backend Architecture

### C++ Benchmark Program
```
benchmark.cpp:
  - FullSeq, FullStatic, FullDynamic, FullOMP (namespace olap)
  - RollupSeq, RollupStatic, RollupDynamic, RollupOmp (namespace olap_experiments)
  
Usage:
  ./benchmark <full|rollup> <mode> LAT LON T [threads] [chunk_t] [chunk_lat] [chunk_lon] [gran]
```

**Solution**: Wrapper that dispatches to correct namespace

### Python Interface
- `run_benchmark()`: Execute C++ with parameters
- `generate_synthetic_data()`: Create random datacubes
- `parse_results()`: Extract timing & validation
- `calculate_metrics()`: Speedup, efficiency, memory

---

## Implementation Steps

### Phase 1: Clean Code (Remove Useless Bits)
- Remove hardcoded rollup code in app.py
- Remove "Synthetic Map Explorer" placeholder
- Consolidate duplicate functions
- Organize into logical sections

### Phase 2: Namespace Fix for Rollup
In `benchmark.cpp`:
```cpp
// Wrapper layer
if (operation == "full") {
    // Use olap:: namespace
} else if (operation == "rollup") {
    // Use olap_experiments:: namespace
}
```

### Phase 3: Restructured App
```python
# app.py structure:

1. CONFIG & IMPORTS
2. DATA LOADING
3. HELPER FUNCTIONS
   - run_benchmark()
   - generate_synthetic()
   - calculate_metrics()
4. UI COMPONENTS
   - sidebar configuration
   - tab definitions
5. MAIN LOGIC
   - Tab 1: Overview
   - Tab 2: Real Data
   - Tab 3: Synthetic Benchmark
   - Tab 4: Results Analysis
   - Tab 5: Documentation
```

### Phase 4: Visualization Templates
- **Results Table**: Time (ms), Result (mean), Speedup, Efficiency
- **Speedup Chart**: X=Threads, Y=Speedup
- **Heatmap**: Full vs Rollup performance matrix
- **Efficiency Chart**: Parallel efficiency %

---

## Comparison Matrix (Full vs Rollup)

| Aspect | Full | Rollup |
|--------|------|--------|
| **Operation** | Aggregate entire region | Aggregate over time only |
| **Output** | Single scalar | 2D array (lat × lon) |
| **Typical Use** | Global average | Spatial heatmap |
| **Computation** | O(T×LAT×LON) | O(T×LAT×LON) then O(LAT×LON) |
| **Memory** | O(1) local | O(LAT×LON) |

---

## Parameter Defaults

### Real Data (GPM DPR)
- Default region: Full India (140×140)
- Default time: All available (586 steps)
- Threads: 4
- Chunks: t=2, lat=10, lon=10
- Granularity: 4

### Synthetic Data
- Default size: 100×100×100 (~4MB)
- Max size: 200×200×200 (~32MB)
- Threads: 4
- Chunks: t=5, lat=10, lon=10
- Granularity: 4

---

## Validation & Correctness

Every benchmark must verify:
1. All implementations produce same result ✓
2. Result matches Python reference implementation
3. Invalid data (-9999) handled consistently

---

## Professional Touches

1. **Consistent Styling**: Dark theme, professional font
2. **Research References**: Cite papers in documentation
3. **Clear Annotations**: Explain every metric
4. **Error Handling**: Graceful fallback if benchmark fails
5. **Performance Warnings**: Alert if computation > 30s
6. **Export**: Option to download results as CSV

---

## Success Criteria

- [ ] Clean, organized code
- [ ] Full vs Rollup working side-by-side
- [ ] Professional UI with 5 tabs
- [ ] Comprehensive benchmarking
- [ ] Results reproducible
- [ ] Presentation-ready for professor
