#pragma once
#include "../cube/simple_cube.h"

#include <vector>
#include <array>
#include <atomic>
#include <thread>
#include <algorithm>
namespace olap {

    struct Area {
        std::array<std::size_t, 2> lat;
        std::array<std::size_t, 2> lon;
    };
    struct Duration {
      std::size_t t_start;
      std::size_t t_end;
    };
    // ── MeanAgg ───────────────────────────────────────────────
    struct alignas(64) MeanAgg {
        double sum{0.0};
        std::size_t count{0};

        inline void update(double v) {
            if (v >= 0) { sum += v; count++; }
        }
        inline void merge(const MeanAgg& o) { sum += o.sum; count += o.count; }
        inline double finalize() const { return count > 0 ? sum / count : -1; }
    };

    inline auto mean_agg_factory = []() { return MeanAgg{}; };

    template<typename Dtype, typename AggFactory>
    Dtype FullSeq(
        const SimpleCube<Dtype>& cube,
        const Area& A,
        const Duration& D,
        AggFactory make_agg)
    {
        auto agg = make_agg();

        for (size_t t = D.t_start; t < D.t_end; ++t)
            for (size_t i = A.lat[0]; i < A.lat[1]; ++i)
                for (size_t j = A.lon[0]; j < A.lon[1]; ++j)
                    agg.update(cube.at(t, i, j));

        Dtype result = agg.finalize();
        return result;
    }

    struct SubCubeSize {
        size_t t;
        size_t lat;
        size_t lon;
    };

    template<typename Dtype,typename AggFactory>
    Dtype FullStatic(
        const SimpleCube<Dtype>& cube,
        const Area& A,
        const Duration& D,
        AggFactory make_agg,
        size_t num_threads,
        SubCubeSize S
        // size_t chunks_per_thread
    )
    {
        using Agg = decltype(make_agg()); // type of Agg

        size_t T = D.t_end - D.t_start;
        size_t LAT = A.lat[1] - A.lat[0];
        size_t LON = A.lon[1] - A.lon[0];

        // number of chunks per dimiension
        // upper bound
        size_t n_t   = (T + S.t - 1) / S.t;
        size_t n_lat = (LAT + S.lat - 1) / S.lat;
        size_t n_lon = (LON + S.lon - 1) / S.lon;

        size_t total_chunks = n_t * n_lat * n_lon;
        if(total_chunks==0)
            return 0;
        size_t chunks_per_thread =
            (total_chunks + num_threads - 1) / num_threads;

        std::vector<Agg> locals(num_threads);
        for(auto &a : locals) a= make_agg();

        std::vector<std::thread> threads;

        for(size_t tid=0;tid<num_threads;tid++)
        {
            threads.emplace_back([&,tid]{
                size_t start_chunk = tid*chunks_per_thread;
                size_t end_chunk = std::min(start_chunk + chunks_per_thread,total_chunks);

                for(size_t cid=start_chunk;cid<end_chunk;cid++){

                    // map cid -> 3d block
                    size_t t_id = cid/(n_lat*n_lon);
                    size_t rem  = cid % (n_lat * n_lon);

                    size_t lat_id = rem / n_lon;
                    size_t lon_id = rem % n_lon;

                    // compute boundaries
                    size_t t_start = D.t_start + t_id * S.t;
                    size_t t_end   = std::min(t_start + S.t, D.t_end);
                    size_t lat_start = A.lat[0] + lat_id * S.lat;
                    size_t lat_end   = std::min(lat_start + S.lat, A.lat[1]);
                    size_t lon_start = A.lon[0] + lon_id * S.lon;
                    size_t lon_end   = std::min(lon_start + S.lon, A.lon[1]);

                    //process sub cube
                    for (size_t t = t_start; t < t_end; ++t)
                        for (size_t i = lat_start; i < lat_end; ++i)
                            for (size_t j = lon_start; j < lon_end; ++j)
                                locals[tid].update(cube.at(t, i, j));
                }
            });
        }

        for(auto& th : threads) th.join();


        // final reduction
        Agg final = make_agg();
        for(auto& a : locals) final.merge(a);

        return final.finalize();
    }

    template<typename Dtype, typename AggFactory>
    Dtype FullDynamic(
        const SimpleCube<Dtype>& cube,
        const Area& A,
        const Duration& D,
        AggFactory make_agg,
        size_t num_threads,
        SubCubeSize S,
        size_t chunks_per_thread // how many chunks per fetch
    )
    {
        if (chunks_per_thread == 0)
            throw std::invalid_argument("chunks_per_thread must be > 0");
        using Agg = decltype(make_agg());

        size_t T   = D.t_end - D.t_start;
        size_t LAT = A.lat[1] - A.lat[0];
        size_t LON = A.lon[1] - A.lon[0];

        // number of chunks
        size_t n_t   = (T   + S.t   - 1) / S.t;
        size_t n_lat = (LAT + S.lat - 1) / S.lat;
        size_t n_lon = (LON + S.lon - 1) / S.lon;

        size_t total_chunks = n_t * n_lat * n_lon;
        if (total_chunks == 0)
            return 0;
        // size_t chunks_per_thread =
        //     (total_chunks + num_threads - 1) / num_threads;

        std::vector<Agg> locals(num_threads);
        for (auto& a : locals) a = make_agg();

        std::atomic<size_t> next_chunk(0);

        std::vector<std::thread> threads;

        for (size_t tid = 0; tid < num_threads; ++tid) {
            threads.emplace_back([&, tid]() {

                while (true) {
                    // grab a batch of chunks
                    size_t start = next_chunk.fetch_add(chunks_per_thread,std::memory_order_relaxed);
                    if (start >= total_chunks) break;

                    size_t end = std::min(start + chunks_per_thread, total_chunks);

                    for (size_t cid = start; cid < end; ++cid) {

                        // map cid → 3D block
                        size_t t_id = cid / (n_lat * n_lon);
                        size_t rem  = cid % (n_lat * n_lon);

                        size_t lat_id = rem / n_lon;
                        size_t lon_id = rem % n_lon;

                        // boundaries
                        size_t t_start = D.t_start + t_id * S.t;
                        size_t t_end   = std::min(t_start + S.t, D.t_end);

                        size_t lat_start = A.lat[0] + lat_id * S.lat;
                        size_t lat_end   = std::min(lat_start + S.lat, A.lat[1]);

                        size_t lon_start = A.lon[0] + lon_id * S.lon;
                        size_t lon_end   = std::min(lon_start + S.lon, A.lon[1]);

                        // process sub-cube
                        for (size_t t = t_start; t < t_end; ++t)
                            for (size_t i = lat_start; i < lat_end; ++i)
                                for (size_t j = lon_start; j < lon_end; ++j)
                                    locals[tid].update(cube.at(t, i, j));
                    }
                }
            });
        }

        for (auto& th : threads) th.join();

        // reduction
        Agg final = make_agg();
        for (auto& a : locals) final.merge(a);

        return final.finalize();
    }

    #pragma omp declare reduction(MeanAggReduce:MeanAgg: \
        omp_out.merge(omp_in)) initializer( \
        omp_priv = decltype(omp_orig)())

    template<typename Dtype>
    Dtype FullOMPSimple(
        const SimpleCube<Dtype>& cube,
        const Area& A,
        const Duration& D
    )
    {
        MeanAgg agg;

        #pragma omp parallel for collapse(3) reduction(MeanAggReduce:agg)
        for (size_t t = D.t_start; t < D.t_end; ++t)
            for (size_t i = A.lat[0]; i < A.lat[1]; ++i)
                for (size_t j = A.lon[0]; j < A.lon[1]; ++j)
                    agg.update(cube.at(t, i, j));

        return agg.finalize();
    }

}
