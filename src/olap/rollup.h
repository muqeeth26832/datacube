#pragma once

#include "../cube/simple_cube.h"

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

namespace olap_experiments {

constexpr std::size_t DEFAULT_MEMORY_LIMIT_BYTES = 8ULL * 1024ULL * 1024ULL * 1024ULL;

struct MemoryLimitExceeded : std::runtime_error {
    std::size_t requested;
    std::size_t limit;
    MemoryLimitExceeded(std::size_t req, std::size_t lim)
        : std::runtime_error("Memory limit exceeded: requested " + std::to_string(req) +
                          " bytes, limit " + std::to_string(lim) + " bytes")
        , requested(req), limit(lim) {}
};

inline void check_memory_limit(std::size_t requested, std::size_t limit = DEFAULT_MEMORY_LIMIT_BYTES) {
    if (requested > limit) {
        throw MemoryLimitExceeded(requested, limit);
    }
}

template<typename Agg>
inline std::size_t estimate_local_buffer_size(
    std::size_t lat_len,
    std::size_t lon_len,
    std::size_t num_threads)
{
    return num_threads * lat_len * lon_len * sizeof(Agg);
}

inline std::size_t estimate_block_count(
    const Area& A,
    const Duration& D,
    const ChunkDim& cd)
{
    std::size_t lat_blocks = (A.lat[1] - A.lat[0] + cd.lat - 1) / cd.lat;
    std::size_t lon_blocks = (A.lon[1] - A.lon[0] + cd.lon - 1) / cd.lon;
    std::size_t t_blocks = (D.t_end - D.t_start + cd.t - 1) / cd.t;
    return lat_blocks * lon_blocks * t_blocks;
}

template<typename Dtype, typename Agg>
inline std::size_t estimate_total_memory(
    std::size_t lat_len,
    std::size_t lon_len,
    std::size_t num_threads,
    std::size_t block_count)
{
    std::size_t locals = num_threads * lat_len * lon_len * sizeof(Agg);
    std::size_t blocks = block_count * sizeof(Block);
    std::size_t result = sizeof(Dtype) * lat_len * lon_len;
    return locals + blocks + result;
}

struct Area {
    std::array<std::size_t, 2> lat;
    std::array<std::size_t, 2> lon;
};

struct Duration {
    std::size_t t_start;
    std::size_t t_end;
};

struct ChunkDim {
    std::size_t lat;
    std::size_t lon;
    std::size_t t;
};

struct MeanAgg {
    double sum{0.0};
    std::size_t count{0};

    inline void update(double v) {
        if (v >= 0) { sum += v; count++; }
    }
    inline void merge(const MeanAgg& o) { sum += o.sum; count += o.count; }
    inline double finalize() const { return count > 0 ? sum / count : -1; }
};

inline auto mean_agg_factory = []() { return MeanAgg{}; };

struct Block {
    size_t lat_s, lat_e;
    size_t lon_s, lon_e;
    size_t t_s, t_e;
};

template<typename Dtype, typename Agg>
inline void process_block(
    const SimpleCube<Dtype>& cube,
    std::vector<std::vector<Agg>>& local,
    const Block& b,
    size_t lat_off,
    size_t lon_off,
    std::function<Agg()> make_agg)
{
    for (size_t i = b.lat_s; i < b.lat_e; ++i) {
        for (size_t j = b.lon_s; j < b.lon_e; ++j) {

            Agg agg = make_agg();

            for (size_t t = b.t_s; t < b.t_e; ++t)
                agg.update(cube.at(t, i, j));

            local[i - lat_off][j - lon_off].merge(agg);
        }
    }
}

template<typename Dtype, typename AggFactory>
SimpleCube<Dtype> RollupSeq(
    const SimpleCube<Dtype>& cube,
    const Area& A,
    const Duration& D,
    AggFactory make_agg)
{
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
    ChunkDim cd,
    std::size_t memory_limit = DEFAULT_MEMORY_LIMIT_BYTES)
{
    using Agg = decltype(make_agg());

    size_t lat_len = A.lat[1] - A.lat[0];
    size_t lon_len = A.lon[1] - A.lon[0];

    std::size_t block_count = estimate_block_count(A, D, cd);
    std::size_t total_mem = estimate_total_memory<Dtype, Agg>(lat_len, lon_len, num_threads, block_count);
    check_memory_limit(total_mem, memory_limit);

    SimpleCube<Dtype> result(1, lat_len, lon_len);

    std::vector<Block> blocks;

    for (size_t i = A.lat[0]; i < A.lat[1]; i += cd.lat)
        for (size_t j = A.lon[0]; j < A.lon[1]; j += cd.lon)
            for (size_t t = D.t_start; t < D.t_end; t += cd.t)
                blocks.push_back({
                    i, std::min(i + cd.lat, A.lat[1]),
                    j, std::min(j + cd.lon, A.lon[1]),
                    t, std::min(t + cd.t, D.t_end)
                });

    std::vector<std::vector<std::vector<Agg>>> locals(
        num_threads,
        std::vector<std::vector<Agg>>(lat_len,
            std::vector<Agg>(lon_len))
    );

    for (auto& grid : locals)
        for (auto& row : grid)
            for (auto& cell : row)
                cell = make_agg();

    size_t per_thread = (blocks.size() + num_threads - 1) / num_threads;

    std::vector<std::thread> threads;

    for (size_t tid = 0; tid < num_threads; ++tid) {
        size_t start = tid * per_thread;
        size_t end = std::min(start + per_thread, blocks.size());

        threads.emplace_back([&, tid, start, end]() {
            for (size_t k = start; k < end; ++k) {
                process_block(
                    cube,
                    locals[tid],
                    blocks[k],
                    A.lat[0],
                    A.lon[0],
                    make_agg
                );
            }
        });
    }

    for (auto& t : threads) t.join();

    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < lat_len; ++i) {
        for (size_t j = 0; j < lon_len; ++j) {

            Agg final = make_agg();

            for (size_t tid = 0; tid < num_threads; ++tid)
                final.merge(locals[tid][i][j]);

            result.at(0, i, j) =
                static_cast<Dtype>(final.finalize());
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
    ChunkDim cd,
    size_t counter = 1,
    std::size_t memory_limit = DEFAULT_MEMORY_LIMIT_BYTES)
{
    using Agg = decltype(make_agg());

    size_t lat_len = A.lat[1] - A.lat[0];
    size_t lon_len = A.lon[1] - A.lon[0];

    std::size_t block_count = estimate_block_count(A, D, cd);
    std::size_t total_mem = estimate_total_memory<Dtype, Agg>(lat_len, lon_len, num_threads, block_count);
    check_memory_limit(total_mem, memory_limit);

    SimpleCube<Dtype> result(1, lat_len, lon_len);

    std::vector<Block> blocks;

    for (size_t i = A.lat[0]; i < A.lat[1]; i += cd.lat)
        for (size_t j = A.lon[0]; j < A.lon[1]; j += cd.lon)
            for (size_t t = D.t_start; t < D.t_end; t += cd.t)
                blocks.push_back({
                    i, std::min(i + cd.lat, A.lat[1]),
                    j, std::min(j + cd.lon, A.lon[1]),
                    t, std::min(t + cd.t, D.t_end)
                });

    std::vector<std::vector<std::vector<Agg>>> locals(
        num_threads,
        std::vector<std::vector<Agg>>(lat_len,
            std::vector<Agg>(lon_len))
    );

    for (auto& grid : locals)
        for (auto& row : grid)
            for (auto& cell : row)
                cell = make_agg();

    std::atomic<size_t> next{0};

    auto worker = [&](size_t tid) {
        while (true) {
            size_t start = next.fetch_add(counter);
            if (start >= blocks.size()) break;

            size_t end = std::min(start + counter, blocks.size());

            for (size_t k = start; k < end; ++k) {
                process_block(
                    cube,
                    locals[tid],
                    blocks[k],
                    A.lat[0],
                    A.lon[0],
                    make_agg
                );
            }
        }
    };

    std::vector<std::thread> threads;
    for (size_t k = 0; k < num_threads; ++k)
        threads.emplace_back(worker, k);

    for (auto& t : threads) t.join();

    #pragma omp parallel for collapse(2)
    for (size_t i = 0; i < lat_len; ++i) {
        for (size_t j = 0; j < lon_len; ++j) {

            Agg final = make_agg();

            for (size_t tid = 0; tid < num_threads; ++tid)
                final.merge(locals[tid][i][j]);

            result.at(0, i, j) =
                static_cast<Dtype>(final.finalize());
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
    ChunkDim cd,
    std::size_t memory_limit = DEFAULT_MEMORY_LIMIT_BYTES)
{
    using Agg = decltype(make_agg());

    size_t lat_len = A.lat[1] - A.lat[0];
    size_t lon_len = A.lon[1] - A.lon[0];

    std::size_t block_count = estimate_block_count(A, D, cd);
    std::size_t total_mem = estimate_total_memory<Dtype, Agg>(lat_len, lon_len, num_threads, block_count);
    check_memory_limit(total_mem, memory_limit);

    SimpleCube<Dtype> result(1, lat_len, lon_len);

    std::vector<Block> blocks;
    for (size_t i = A.lat[0]; i < A.lat[1]; i += cd.lat)
        for (size_t j = A.lon[0]; j < A.lon[1]; j += cd.lon)
            for (size_t t = D.t_start; t < D.t_end; t += cd.t)
                blocks.push_back({
                    i, std::min(i + cd.lat, A.lat[1]),
                    j, std::min(j + cd.lon, A.lon[1]),
                    t, std::min(t + cd.t, D.t_end)
                });

    std::vector<std::vector<std::vector<Agg>>> locals(
        num_threads,
        std::vector<std::vector<Agg>>(lat_len,
            std::vector<Agg>(lon_len))
    );

    for (auto& grid : locals)
        for (auto& row : grid)
            for (auto& cell : row)
                cell = make_agg();

    omp_set_num_threads(static_cast<int>(num_threads));
    #pragma omp parallel for schedule(dynamic, 1)
    for (size_t k = 0; k < blocks.size(); ++k) {
        int tid = omp_get_thread_num();
        process_block(
            cube,
            locals[tid],
            blocks[k],
            A.lat[0],
            A.lon[0],
            make_agg
        );
    }

    for (size_t i = 0; i < lat_len; ++i) {
        for (size_t j = 0; j < lon_len; ++j) {
            Agg final = make_agg();
            for (size_t tid = 0; tid < num_threads; ++tid)
                final.merge(locals[tid][i][j]);
            result.at(0, i, j) =
                static_cast<Dtype>(final.finalize());
        }
    }

    return result;
}

} // namespace olap_experiments