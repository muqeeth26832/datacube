# Climate DataCube OLAP - Project Status

**Project**: `/home/muqeeth26832/Desktop/sem6/PCP/mp/datacube/`
**Status**: IN PROGRESS

---

## Purpose

Streamlit web app for OLAP experiments on GPM DPR India precipitation data.
- Loads real 15M points from zarr into memory
- Shows rainfall map with time slider
- Date range selection (converts to time index)
- Region selection (lat/lon)
- Runs C++ (seq/static/dynamic/OMP) + xarray benchmarks
- Compares speed and verifies correctness

---

## Data

| Aspect | Value |
|-------|-------|
| Source | `/media/muqeeth26832/KALI LINUX/GPM_DPR_India_2024.zarr/2D` |
| Points | 15,643,524 |
| Grid | India: lat 5°-40°, lon 65°-100°, 0.25° resolution |
| Time | hourly (2024-06-...) |
| Datacube | [time][lat][lon] |

---

## Directory Structure

```
datacube/
├── app.py              # Streamlit app (simplified)
├── benchmark.cpp      # C++ CLI binary
├── compile.sh        # Compile script
├── requirements.txt  # Python deps
├── src/
│   ├── cube/simple_cube.h
│   ├── olap/full.h
│   └── loader/zarr_loader.{h,cpp}
└── aaaa/xarray_ops.py
```

---

## To Run

```bash
cd /home/muqeeth26832/Desktop/sem6/PCP/mp/datacube

# Compile C++
./compile.sh

# Run app
streamlit run app.py
```

---

## Current Work

- [x] Load datacube on startup (once into session state)
- [x] Show map with time slider
- [x] Date range -> index conversion
- [x] Region selection
- [x] C++ / xarray benchmarks
- [ ] Fix date parsing (DONE)
- [ ] Clean up project

---

## C++ Binary

```bash
./benchmark <mode> LAT LON T [--data-file FILE]
mode: seq, static, dynamic, omp
```

Output: `time_ms,result_value`

---

## Notes

- Timestamp format: `2024-06-01T07:05:54`
- Date conversion: `%Y-%m-%dT%H`
- Both C++ and xarray use same in-memory data
- Theme toggle in sidebar