# Datacube Performance Experiments

A comprehensive experimentation framework for analyzing OLAP datacube aggregation performance across different data distributions, algorithms, and configurations.

## Overview

This system provides:
1. **C++ Synthetic Datacube Generator** - generates datasets with various distributions
2. **Binary Interface** - exposes experiments via `bench_exp` binary
3. **Python Experiment Runner** - orchestrates experiments and generates plots
4. **Performance Analysis** - compares algorithm performance on normal vs skewed data

## Quick Start

### Build the Project

```bash
cd build
cmake ..
make -j4
```

This creates the `bench_exp` binary.

### Run Quick Experiments (5-10 minutes)

```bash
# Using the inline quick experiment script
cd /path/to/datacube
python3 << 'PYTHON'
# See run_experiments.py for details
PYTHON
```

Or use the full experiment runner:

```bash
python3 run_experiments.py
```

### Output

- **Plots**: `scripts/plots/exp*.png`
- **Data**: `scripts/data/exp*.csv`

## Experiments

### Experiment 1: Size vs Performance
**What**: How does problem size affect runtime?
**Variables**: Grid dimensions (100x100 to 500x500)
**Algorithms**: Sequential, OpenMP
**Distributions**: Gaussian, Skewed

**Key Insight**: Compare throughput and scalability across normal vs skewed distributions.

### Experiment 2: Thread Scaling
**What**: How well do parallel algorithms scale?
**Variables**: Thread count (2, 4, 8 threads)
**Algorithms**: Static scheduling, Dynamic scheduling
**Distributions**: Gaussian, Skewed

**Key Insight**: Measure speedup and identify sweet spots for parallel execution.

### Experiment 3: Chunk Size Sensitivity
**What**: How does chunk size affect performance?
**Variables**: Chunk size (20x20 to 80x80)
**Algorithms**: Static and Dynamic scheduling
**Distributions**: Gaussian, Skewed

**Key Insight**: Find optimal chunk granularity for different data patterns.

### Experiment 4: Granularity (Work-Stealing)
**What**: How does dynamic scheduling granularity affect load balancing?
**Variables**: Granularity parameter (1 to 8)
**Algorithm**: Dynamic scheduling with work-stealing
**Distributions**: Gaussian, Skewed

**Key Insight**: Evaluate how aggressive work-stealing impacts overall performance.

### Experiment 5: All Distributions
**What**: Relative performance across data patterns
**Distributions**: 
- Uniform: Random values [0, 100]
- Gaussian: Normal distribution μ=50, σ=15
- Skewed: Exponential distribution (many small values)
- Clustered: 5 Gaussian clusters
- Linear: Trend with noise
- Sinusoidal: Periodic pattern with noise
**Algorithms**: Sequential, OpenMP

## Binary Usage

```bash
./bench_exp <mode> <LAT> <LON> <T> <dist_type> [seed] [extra_params...]
```

### Modes

- **seq**: Sequential aggregation
  ```bash
  ./bench_exp seq 200 200 4 gaussian 42
  ```

- **omp**: OpenMP parallel aggregation
  ```bash
  ./bench_exp omp 200 200 4 gaussian 42
  ```

- **static**: Static scheduling with chunks
  ```bash
  ./bench_exp static 200 200 4 gaussian 42 8 2 50 50
  # args: threads chunk_t chunk_lat chunk_lon
  ```

- **dynamic**: Dynamic scheduling with work-stealing
  ```bash
  ./bench_exp dynamic 200 200 4 gaussian 42 8 2 50 50 4
  # args: threads chunk_t chunk_lat chunk_lon granularity
  ```

### Distribution Types

- `uniform`: Uniform random [0, 100]
- `gaussian`: Normal distribution
- `skewed`: Exponential (right-skewed)
- `clustered`: Multiple Gaussian clusters
- `linear`: Linear trend with noise
- `sinusoidal`: Periodic sinusoidal pattern

### Output Format

```
time,result,mode,dist_type
0.000245,50.1234,seq,gaussian
```

## Data Files

### exp1_size_quick.csv
- `size`: Grid dimension (lat/lon)
- `mode`: Algorithm (seq, omp)
- `dist`: Distribution type
- `time`: Execution time in seconds

### exp2_threads_quick.csv
- `threads`: Number of threads
- `mode`: Algorithm (static, dynamic)
- `dist`: Distribution type
- `time`: Execution time in seconds

### exp3_chunk_quick.csv
- `chunk`: Chunk size
- `mode`: Algorithm (static, dynamic)
- `dist`: Distribution type
- `time`: Execution time in seconds

### exp4_gran_quick.csv
- `gran`: Granularity parameter
- `dist`: Distribution type
- `time`: Execution time in seconds

### exp5_dists_quick.csv
- `dist`: Distribution name
- `mode`: Algorithm (seq, omp)
- `time`: Execution time in seconds

## Key Observations

### Skewed Data Impact

Skewed distributions (with most values small) typically show:
- **Different compute patterns**: Fewer non-zero aggregations
- **Load imbalance**: Some threads may finish earlier
- **Algorithm sensitivity**: Dynamic scheduling advantages vary

### Bottlenecks Across Distributions

1. **Gaussian/Uniform**: Well-balanced work distribution
2. **Skewed**: Potential load imbalance, benefit from dynamic scheduling
3. **Clustered**: Cache locality effects, memory access patterns
4. **Linear/Sinusoidal**: Predictable computation

## Extending Experiments

### Add New Distribution

Edit `src/generator/synthetic_generator.h`:

```cpp
void fill_custom(Container& cube, ...) {
    // Your distribution logic
}
```

Then register in `src/bench_exp.cpp`:

```cpp
else if (dist_type == "custom") {
    gen.fill_custom(data, ...);
}
```

### Add New Algorithm

Implement in `src/olap/full.h` or create new file, then add to `src/bench_exp.cpp`.

### Modify Experiment Ranges

Edit `run_experiments.py`:

```python
def exp1_size_vs_performance():
    sizes = [100, 200, 400, 600, 800, 1000]  # Modify here
    ...
```

## Performance Tips

1. **Warm-up**: First run may be slower due to system effects
2. **Reproducibility**: Use same seed for comparison
3. **System Isolation**: Run on idle system for consistent results
4. **Large Datasets**: Use smaller sizes for quick iteration

## Files

- `src/generator/synthetic_generator.h` - Synthetic data generation
- `src/bench_exp.cpp` - Main experiment binary
- `run_experiments.py` - Python experiment orchestration
- `scripts/data/` - CSV results
- `scripts/plots/` - Generated plots

## See Also

- `src/cube/simple_cube.h` - Datacube structure
- `src/olap/full.h` - OLAP aggregation algorithms
- `src/builder/sc_builder.h` - Cube building utilities

