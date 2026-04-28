#include <iostream>
#include <chrono>
#include <string>
#include <vector>
#include <cstring>
#include "./cube/simple_cube.h"
#include "./olap/full.h"
#include "./generator/synthetic_generator.h"

using namespace std;
using namespace olap;

// ---------- cube generator with data distribution ----------
static SimpleCube<float> generate_cube_with_distribution(
    size_t T, size_t LAT, size_t LON, const string& dist_type, uint64_t seed)
{
    SimpleCube<float> cube(T, LAT, LON);
    SyntheticDataCubeGenerator<float> gen(seed);
    
    size_t total_elements = T * LAT * LON;
    std::vector<float> data(total_elements);
    
    if (dist_type == "uniform") {
        gen.fill_uniform(data, 0.0f, 100.0f);
    } else if (dist_type == "gaussian") {
        gen.fill_gaussian(data, 50.0f, 15.0f);
    } else if (dist_type == "skewed") {
        gen.fill_skewed(data, 20.0f);
    } else if (dist_type == "clustered") {
        gen.fill_clustered(data, 5, 10.0f);
    } else if (dist_type == "linear") {
        gen.fill_linear_trend(data, total_elements);
    } else if (dist_type == "sinusoidal") {
        gen.fill_sinusoidal(data, total_elements, 0.01f);
    } else {
        // Default: uniform
        gen.fill_uniform(data, 0.0f, 100.0f);
    }
    
    // Fill cube from flattened data
    size_t idx = 0;
    for (size_t t = 0; t < T; ++t) {
        for (size_t i = 0; i < LAT; ++i) {
            for (size_t j = 0; j < LON; ++j) {
                cube.at(t, i, j) = data[idx++];
            }
        }
    }
    
    return cube;
}

// ---------- timer ----------
template<typename Func>
double benchmark(Func f, int runs = 5) {
    double total = 0.0;

    for (int i = 0; i < runs; i++) {
        auto start = chrono::high_resolution_clock::now();
        auto res = f();
        auto end = chrono::high_resolution_clock::now();

        chrono::duration<double> diff = end - start;
        total += diff.count();
        (void)res;
    }

    return total / runs;
}

// ---------- main ----------
int main(int argc, char* argv[]) {

    if (argc < 6) {
        cerr << "Usage: ./bench_exp <mode> <LAT> <LON> <T> <dist_type> [extra params...]\n";
        cerr << "dist_type: uniform|gaussian|skewed|clustered|linear|sinusoidal\n";
        return 1;
    }

    string mode = argv[1];
    size_t LAT = stoul(argv[2]);
    size_t LON = stoul(argv[3]);
    size_t T   = stoul(argv[4]);
    string dist_type = argv[5];
    uint64_t seed = 42;
    
    if (argc > 6) {
        seed = stoull(argv[6]);
    }

    auto cube = generate_cube_with_distribution(T, LAT, LON, dist_type, seed);

    Area A{{0, LAT}, {0, LON}};
    Duration D{0, T};

    double time_taken = 0.0;
    double result_val = 0.0;

    // Output format: time,result,mode,dist_type,lat,lon,t
    try {
        // ---------------- SEQ ----------------
        if (mode == "seq") {
            time_taken = benchmark([&]() {
                result_val = FullSeq(cube, A, D, mean_agg_factory);
                return result_val;
            });
        }

        // ---------------- STATIC ----------------
        else if (mode == "static") {
            if (argc < 10) {
                cerr << "static: need threads + chunk sizes\n";
                return 1;
            }

            size_t threads = stoul(argv[7]);
            size_t ct = stoul(argv[8]);
            size_t clat = stoul(argv[9]);
            size_t clon = stoul(argc > 10 ? argv[10] : "10");

            SubCubeSize S{ct, clat, clon};

            time_taken = benchmark([&]() {
                result_val = FullStatic(cube, A, D, mean_agg_factory, threads, S);
                return result_val;
            });
        }

        // ---------------- DYNAMIC ----------------
        else if (mode == "dynamic") {
            if (argc < 11) {
                cerr << "dynamic: need threads + chunk + granularity\n";
                return 1;
            }

            size_t threads = stoul(argv[7]);
            size_t ct = stoul(argv[8]);
            size_t clat = stoul(argv[9]);
            size_t clon = stoul(argc > 10 ? argv[10] : "10");
            size_t gran = stoul(argc > 11 ? argv[11] : "4");

            SubCubeSize S{ct, clat, clon};

            time_taken = benchmark([&]() {
                result_val = FullDynamic(cube, A, D, mean_agg_factory, threads, S, gran);
                return result_val;
            });
        }

        // ---------------- OPENMP ----------------
        else if (mode == "omp") {
            time_taken = benchmark([&]() {
                result_val = FullOMPSimple(cube, A, D);
                return result_val;
            });
        }

        else {
            cerr << "Unknown mode\n";
            return 1;
        }

        // CSV format output: time,result,mode,dist_type
        cout << time_taken << "," << result_val << "," << mode << "," << dist_type << endl;

    } catch (const exception& e) {
        cerr << "Error: " << e.what() << endl;
        return 1;
    }

    return 0;
}
