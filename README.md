# DataCube: Parallel OLAP on Spatiotemporal Data

A C++ benchmark for evaluating different parallelization strategies on spatiotemporal datacube aggregations.

## Overview

This project implements and compares multiple parallel approaches for computing aggregations (mean) over 3D spatiotemporal datacubes. The cube represents data indexed by:
- **Time** (T): temporal dimension
- **Latitude** (LAT): spatial dimension
- **Longitude** (LON): spatial dimension

## Data Structure

The `SimpleCube<Dtype>` class stores a 3D array:

```
Cube[T][LAT][LON] → Dtype
```

Where each cell `cube.at(t, i, j)` accesses the value at time `t`, latitude `i`, longitude `j`.

## Aggregation: Mean

The aggregation computes the mean over a sub-cube defined by an `Area` (spatial region) and `Duration` (temporal range):

$$
\text{mean} = \frac{\sum_{t=t_{start}}^{t_{end}-1} \sum_{i=lat_0}^{lat_1-1} \sum_{j=lon_0}^{lon_1-1} x_{t,i,j}}{N}
$$

where $N = (t_{end}-t_{start}) \times (lat_1-lat_0) \times (lon_1-lon_0)$ is the total number of elements.

The `MeanAgg` struct implements this using:
- `sum`: running sum of all values
- `count`: number of valid (non-negative) entries

## Parallelization Strategies

### 1. Sequential (FullSeq)

Simple triple-nested loop iterating through all elements:

```
for t in [t_start, t_end):
    for i in [lat[0], lat[1]):
        for j in [lon[0], lon[1]):
            agg.update(cube.at(t,i,j))
```

Time complexity: $O(T \times LAT \times LON)$

### 2. Static Partitioning (FullStatic)

Divides the cube into fixed-size 3D sub-cubes (chunks) before computation:

$$
n_t = \lceil T / S.t \rceil, \quad n_{lat} = \lceil LAT / S.lat \rceil, \quad n_{lon} = \lceil LON / S.lon \rceil
$$

Total chunks: $N_{chunks} = n_t \times n_{lat} \times n_{lon}$

Each thread receives $\lceil N_{chunks} / num\_threads \rceil$ chunks statically. Each thread maintains a local `MeanAgg` to avoid locks, and results are merged at the end.

### 3. Dynamic Partitioning (FullDynamic)

Uses an atomic counter to let threads grab chunks on-demand:

```cpp
size_t start = next_chunk.fetch_add(chunks_per_thread);
```

- Better load balancing when chunk processing times vary
- `chunks_per_thread` controls granularity of work distribution
- Same merge-at-end pattern as static

### 4. OpenMP (FullOMPSimple)

Uses OpenMP's `parallel for` with `collapse(3)` to parallelize the triple loop directly:

```cpp
#pragma omp parallel for collapse(3) reduction(MeanAggReduce:agg)
for t in ...
    for i in ...
        for j in ...
```

The `collapse(3)` fuses all three loops into a single parallel workload. A custom reduction operator merges thread-local aggregations.

## Build & Run

```bash
mkdir build && cd build
cmake ..
make
```

**Usage:**
```bash
./bench <mode> LAT LON T [params...]

# Sequential
./bench seq 100 100 100

# Static: threads ct clat clon
./bench static 100 100 100 4 10 25 25

# Dynamic: threads ct clat clon granularity
./bench dynamic 100 100 100 4 10 25 25 2

# OpenMP (uses all available cores)
./bench omp 100 100 100
```

## Benchmark Parameters

| Parameter | Description |
|-----------|-------------|
| LAT, LON | Spatial dimensions |
| T | Temporal dimension |
| threads | Number of worker threads |
| ct, clat, clon | Sub-cube chunk sizes |
| gran | Chunks grabbed per fetch (dynamic) |

## Mathematics Summary

| Method | Work Division | Load Balance | Synchronization |
|--------|---------------|--------------|------------------|
| Seq | None | N/A | None |
| Static | Pre-assigned chunks | Fixed | Implicit (at merge) |
| Dynamic | Atomic fetch | Adaptive | Atomic counter |
| OpenMP | Loop-based | Runtime | OMP runtime |

## Dependencies

- C++17 or later
- CMake 3.10+
- OpenMP (for `omp` mode)