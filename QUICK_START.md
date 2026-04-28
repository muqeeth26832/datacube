# Quick Start Guide: Datacube Experiments

## Setup (One Time)

```bash
cd build
cmake ..
make -j4
```

## Run All Experiments (< 2 minutes)

```bash
python3 run_experiments.py
```

This runs all 5 experiments and generates plots in `scripts/plots/`.

## Run Individual Experiments

### 1. Size vs Performance
Test how algorithms scale with problem size (100x100 to 500x500):
```bash
python3 -c "
import subprocess
from pathlib import Path

BENCH = Path('build/bench_exp')

for size in [100, 200, 300, 400, 500]:
    for dist in ['gaussian', 'skewed']:
        t_seq, _ = subprocess.run([str(BENCH), 'seq', str(size), str(size), '2', dist], 
                                  capture_output=True, text=True).stdout.strip().split(',')[:2]
        t_omp, _ = subprocess.run([str(BENCH), 'omp', str(size), str(size), '2', dist],
                                  capture_output=True, text=True).stdout.strip().split(',')[:2]
        print(f'{size}x{size} {dist:10} | seq: {float(t_seq):.6f}s | omp: {float(t_omp):.6f}s')
"
```

### 2. Thread Scaling
Test parallel efficiency (2, 4, 8 threads):
```bash
BENCH=./build/bench_exp

for th in 2 4 8; do
    echo "=== $th threads ==="
    for dist in gaussian skewed; do
        # Static scheduling
        $BENCH static 300 300 2 $dist 42 $th 2 50 50
        # Dynamic scheduling
        $BENCH dynamic 300 300 2 $dist 42 $th 2 50 50 4
    done
done
```

### 3. Chunk Size Tuning
Find optimal chunk size:
```bash
for chunk in 20 40 60 80; do
    echo "Chunk $chunk x $chunk:"
    ./build/bench_exp static 280 280 2 gaussian 42 8 2 $chunk $chunk
    ./build/bench_exp dynamic 280 280 2 gaussian 42 8 2 $chunk $chunk 4
done
```

### 4. Granularity (Work-Stealing)
Tune dynamic scheduling granularity:
```bash
for gran in 1 2 4 6 8; do
    ./build/bench_exp dynamic 300 300 2 gaussian 42 8 2 50 50 $gran
done
```

### 5. All Distributions
Compare all 6 data patterns:
```bash
for dist in uniform gaussian skewed clustered linear sinusoidal; do
    echo "Distribution: $dist"
    ./build/bench_exp seq 250 250 2 $dist 42
    ./build/bench_exp omp 250 250 2 $dist 42
done
```

## Binary Reference

```
./build/bench_exp <mode> <LAT> <LON> <T> <DIST> [seed] [extra...]

Modes:
  seq       - Sequential
  omp       - OpenMP parallel
  static    - Thread pool, static distribution
  dynamic   - Thread pool, dynamic work-stealing

Distributions:
  uniform    - Random [0, 100]
  gaussian   - Normal(50, 15)
  skewed     - Exponential (right-skewed)
  clustered  - 5 Gaussian clusters
  linear     - Linear trend + noise
  sinusoidal - Sine wave + noise

Examples:

  # Basic sequential
  ./bench_exp seq 200 200 4 gaussian 42
  Output: time,result,mode,dist_type

  # Static scheduling, 8 threads, 50x50 chunks
  ./bench_exp static 200 200 4 gaussian 42 8 2 50 50

  # Dynamic scheduling, 8 threads, 50x50 chunks, gran=4
  ./bench_exp dynamic 200 200 4 gaussian 42 8 2 50 50 4
```

## View Results

```bash
# Raw data (CSV)
cat scripts/data/exp*_quick.csv

# Plots
ls -lh scripts/plots/exp*.png

# Display plot (Linux)
feh scripts/plots/exp1_size.png
```

## Key Observations

### Exp1: Size Scaling
- Gaussian: Higher computational complexity due to distribution
- Skewed: Faster sequential time, less work overall
- OMP overhead more visible on small problems

### Exp2: Thread Scaling  
- Static: Load imbalance with skewed data
- Dynamic: Better work distribution, but higher overhead
- Problem size must be large enough to justify threading

### Exp3: Chunk Size
- Small chunks: High overhead
- Large chunks: Potential load imbalance
- Sweet spot: 40-60 for 280x280 grids

### Exp4: Granularity
- Lower granularity: More work-stealing, higher contention
- Higher granularity: Less stealing, may miss work distribution
- Balance needed for skewed data

### Exp5: Distribution Impact
- Uniform/Gaussian: High parallelization potential
- Skewed: Complex behavior, OpenMP may be slower
- Clustered/Linear: Cache effects visible
- Sinusoidal: Periodic patterns affect load

## Modify Experiments

Edit `run_experiments.py`:

```python
# Change size ranges
sizes = [100, 200, 300, 400, 500]  # Edit here

# Change thread counts
thread_counts = [2, 4, 8, 16]  # Edit here

# Change distributions tested
dist_types = ["gaussian", "skewed"]  # Add more here
```

## Next Steps

1. Run baseline experiments on target system
2. Analyze plots for algorithmic bottlenecks
3. Tune parameters for your workload
4. Add custom distributions if needed
5. Integrate best configuration into production

See `EXPERIMENTS.md` for full documentation.
