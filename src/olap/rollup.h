#pragma once

#include "../cube/simple_cube.h"
#include "full.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <functional>
#include <thread>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <stdexcept>
#include <new>

namespace olap {

template<typename Dtype, typename AggFactory>
SimpleCube<Dtype> RollupSeq(
    const SimpleCube<Dtype>& cube,
    const Area& A,
    const Duration& D,
    AggFactory make_agg)
{
    size_t t_len = D.t_end - D.t_start;
    size_t lat_len = A.lat[1] - A.lat[0];
    size_t lon_len = A.lon[1] - A.lon[0];
    SimpleCube<Dtype> result(1, lat_len, lon_len);

    for (size_t i = A.lat[0]; i < A.lat[1]; ++i) {
        for (size_t j = A.lon[0]; j < A.lon[1]; ++j) {
            auto agg = make_agg();
            for (size_t t = D.t_start; t < D.t_end; ++t)
                agg.update(cube.at(t, i, j));
            result.at(0, i - A.lat[0], j - A.lon[0]) =
                static_cast<Dtype>(agg.finalize());
        }
    }
    return result;
}

template<typename Dtype, typename AggFactory>
SimpleCube<Dtype> RollupStatic(
    const SimpleCube<Dtype>& cube,
    const Area& A,
    const Duration& D,
    AggFactory make_agg,
    size_t num_threads,
    SubCubeSize S)
{
    using Agg = decltype(make_agg());

    size_t t_len = D.t_end- D.t_end;
    size_t lat_len = A.lat[1] - A.lat[0];
    size_t lon_len = A.lon[1] - A.lon[0];

    if (S.t == 0 || S.lat == 0 || S.lon == 0)
        throw std::invalid_argument("SubCubeSize t/lat/lon must be > 0");

    SimpleCube<Dtype> result(1, lat_len, lon_len);

    // Calculate number of chunks per dimension
    size_t n_t = (t_len + S.t - 1) / S.t;
    size_t n_lat = (lat_len + S.lat - 1) / S.lat;
    size_t n_lon = (lon_len + S.lon - 1) / S.lon;
    size_t total_chunks = n_t * n_lat * n_lon;

    if (total_chunks == 0)
        return result;

    size_t chunks_per_thread = (total_chunks + num_threads - 1) / num_threads;

    // Local aggregation grids for each thread
    std::vector<std::vector<std::vector<Agg>>> locals(
        num_threads,
        std::vector<std::vector<Agg>>(lat_len, std::vector<Agg>(lon_len))
    );

    for (auto& grid : locals)
        for (auto& row : grid)
            for (auto& cell : row)
                cell = make_agg();

    std::vector<std::thread> threads;

    for (size_t tid = 0; tid < num_threads; ++tid) {
        threads.emplace_back([&, tid]() {
            size_t start_chunk = tid * chunks_per_thread;
            size_t end_chunk = std::min(start_chunk + chunks_per_thread, total_chunks);

            for (size_t cid = start_chunk; cid < end_chunk; ++cid) {
                // Map chunk ID to 2D indices
                size_t t_id = cid / (n_lat * n_lon);
                size_t rem = cid % (n_lat * n_lon);
                size_t lat_id = rem / n_lon;
                size_t lon_id = rem % n_lon;

                // Compute boundaries
                size_t t_start = D.t_start + t_id * S.t;
                size_t t_end = std::min(t_start + S.t, D.t_end);

                size_t lat_start = A.lat[0] + lat_id * S.lat;
                size_t lat_end = std::min(lat_start + S.lat, A.lat[1]);
                size_t lon_start = A.lon[0] + lon_id * S.lon;
                size_t lon_end = std::min(lon_start + S.lon, A.lon[1]);

                // Process chunk
                for (size_t i = lat_start; i < lat_end; ++i) {
                    for (size_t j = lon_start; j < lon_end; ++j) {
                        Agg agg = make_agg();
                        for (size_t t = t_start; t < t_end; ++t)
                            agg.update(cube.at(t, i, j));
                        locals[tid][i - A.lat[0]][j - A.lon[0]].merge(agg);
                    }
                }
            }
        });
    }

    for (auto& t : threads) t.join();

    // Merge results into output cube
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < lat_len; ++i) {
        for (size_t j = 0; j < lon_len; ++j) {
            Agg final = make_agg();
            for (size_t tid = 0; tid < num_threads; ++tid)
                final.merge(locals[tid][i][j]);
            result.at(0, i, j) = static_cast<Dtype>(final.finalize());
        }
    }

    return result;
}

template<typename Dtype, typename AggFactory>
SimpleCube<Dtype> RollupDynamic(
    const SimpleCube<Dtype>& cube,
    const Area& A,
    const Duration& D,
    AggFactory make_agg,
    size_t num_threads,
    SubCubeSize S,
    size_t granularity)
{
    using Agg = decltype(make_agg());

    size_t t_len = D.t_end - D.t_start;
    size_t lat_len = A.lat[1] - A.lat[0];
    size_t lon_len = A.lon[1] - A.lon[0];

    if (S.t == 0 || S.lat == 0 || S.lon == 0)
        throw std::invalid_argument("SubCubeSize t/lat/lon must be > 0");

    SimpleCube<Dtype> result(1, lat_len, lon_len);

    // Calculate number of chunks per dimension
    size_t n_t = (t_len + S.t - 1) / S.t;
    size_t n_lat = (lat_len + S.lat - 1) / S.lat;
    size_t n_lon = (lon_len + S.lon - 1) / S.lon;
    size_t total_chunks = n_t * n_lat * n_lon;

    if (total_chunks == 0)
        return result;

    // Local aggregation grids for each thread
    std::vector<std::vector<std::vector<Agg>>> locals(
        num_threads,
        std::vector<std::vector<Agg>>(lat_len, std::vector<Agg>(lon_len))
    );

    for (auto& grid : locals)
        for (auto& row : grid)
            for (auto& cell : row)
                cell = make_agg();

    std::atomic<size_t> next_chunk(0);
    std::vector<std::thread> threads;

    for (size_t tid = 0; tid < num_threads; ++tid) {
        threads.emplace_back([&, tid]() {
            while (true) {
                size_t start = next_chunk.fetch_add(granularity, std::memory_order_relaxed);
                if (start >= total_chunks) break;

                size_t end = std::min(start + granularity, total_chunks);

                for (size_t cid = start; cid < end; ++cid) {
                    // Map chunk ID to 2D indices
                    size_t t_id = cid / (n_lat * n_lon);
                    size_t rem = cid % (n_lat * n_lon);
                    size_t lat_id = rem / n_lon;
                    size_t lon_id = rem % n_lon;

                    // Compute boundaries
                    size_t t_start = D.t_start + t_id * S.t;
                    size_t t_end = std::min(t_start + S.t, D.t_end);

                    size_t lat_start = A.lat[0] + lat_id * S.lat;
                    size_t lat_end = std::min(lat_start + S.lat, A.lat[1]);
                    size_t lon_start = A.lon[0] + lon_id * S.lon;
                    size_t lon_end = std::min(lon_start + S.lon, A.lon[1]);

                    // Process chunk
                    for (size_t i = lat_start; i < lat_end; ++i) {
                        for (size_t j = lon_start; j < lon_end; ++j) {
                            Agg agg = make_agg();
                            for (size_t t = t_start; t < t_end; ++t)
                                agg.update(cube.at(t, i, j));
                            locals[tid][i - A.lat[0]][j - A.lon[0]].merge(agg);
                        }
                    }
                }
            }
        });
    }

    for (auto& t : threads) t.join();

    // Merge results into output cube
    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < lat_len; ++i) {
        for (size_t j = 0; j < lon_len; ++j) {
            Agg final = make_agg();
            for (size_t tid = 0; tid < num_threads; ++tid)
                final.merge(locals[tid][i][j]);
            result.at(0, i, j) = static_cast<Dtype>(final.finalize());
        }
    }

    return result;
}

template<typename Dtype, typename AggFactory>
SimpleCube<Dtype> RollupOmp(
    const SimpleCube<Dtype>& cube,
    const Area& A,
    const Duration& D,
    AggFactory make_agg,
    size_t num_threads,
    SubCubeSize S)
{
    using Agg = decltype(make_agg());
    (void)S;

    size_t lat_len = A.lat[1] - A.lat[0];
    size_t lon_len = A.lon[1] - A.lon[0];

    SimpleCube<Dtype> result(1, lat_len, lon_len);

    // Local aggregation grids for each thread
    std::vector<std::vector<std::vector<Agg>>> locals(
        num_threads,
        std::vector<std::vector<Agg>>(lat_len, std::vector<Agg>(lon_len))
    );

    for (auto& grid : locals)
        for (auto& row : grid)
            for (auto& cell : row)
                cell = make_agg();

    omp_set_num_threads(static_cast<int>(num_threads));

    // Process spatial dimensions in parallel
    #pragma omp parallel for collapse(2)
    for (size_t i = A.lat[0]; i < A.lat[1]; ++i) {
        for (size_t j = A.lon[0]; j < A.lon[1]; ++j) {
            int tid = omp_get_thread_num();
            Agg agg = make_agg();
            for (size_t t = D.t_start; t < D.t_end; ++t)
                agg.update(cube.at(t, i, j));
            locals[tid][i - A.lat[0]][j - A.lon[0]].merge(agg);
        }
    }

    // Merge results
    for (size_t i = 0; i < lat_len; ++i) {
        for (size_t j = 0; j < lon_len; ++j) {
            Agg final = make_agg();
            for (size_t tid = 0; tid < num_threads; ++tid)
                final.merge(locals[tid][i][j]);
            result.at(0, i, j) = static_cast<Dtype>(final.finalize());
        }
    }

    return result;
}

} // namespace olap
