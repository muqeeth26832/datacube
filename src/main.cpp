#include <iostream>
#include <chrono>
#include <string>
#include <vector>
#include "./cube/simple_cube.h"
#include "./olap/full.h"

using namespace std;
using namespace olap;

// ---------- cube generator ----------
static SimpleCube<float> generate_cube(size_t T, size_t LAT, size_t LON) {
    SimpleCube<float> cube(T, LAT, LON);
    for (size_t t = 0; t < T; ++t)
        for (size_t i = 0; i < LAT; ++i)
            for (size_t j = 0; j < LON; ++j)
                cube.at(t, i, j) = static_cast<float>((i + j + t) % 100);
    return cube;
}

// ---------- timer ----------
template<typename Func>
double benchmark(Func f, int runs = 5) {
    double total = 0.0;

    for (int i = 0; i < runs; i++) {
        auto start = chrono::high_resolution_clock::now();
        auto res = f(); // prevent optimization
        auto end = chrono::high_resolution_clock::now();

        chrono::duration<double> diff = end - start;
        total += diff.count();
        (void)res;
    }

    return total / runs;
}

// ---------- main ----------
int main(int argc, char* argv[]) {

    if (argc < 5) {
        cerr << "Usage: ./bench <mode> LAT LON T [extra params...]\n";
        return 1;
    }

    string mode = argv[1];

    size_t LAT = stoul(argv[2]);
    size_t LON = stoul(argv[3]);
    size_t T   = stoul(argv[4]);

    auto cube = generate_cube(T, LAT, LON);

    Area A{{0, LAT}, {0, LON}};
    Duration D{0, T};

    double time_taken = 0.0;
    double result_val = 0.0;

    // ---------------- SEQ ----------------
    if (mode == "seq") {
        time_taken = benchmark([&]() {
            result_val = FullSeq(cube, A, D, mean_agg_factory);
            return result_val;
        });
    }

    // ---------------- STATIC ----------------
    else if (mode == "static") {
        if (argc < 9) {
            cerr << "static: need threads + chunk sizes\n";
            return 1;
        }

        size_t threads = stoul(argv[5]);
        size_t ct = stoul(argv[6]);
        size_t clat = stoul(argv[7]);
        size_t clon = stoul(argv[8]);

        SubCubeSize S{ct, clat, clon};

        time_taken = benchmark([&]() {
            result_val = FullStatic(cube, A, D, mean_agg_factory, threads, S);
            return result_val;
        });
    }

    // ---------------- DYNAMIC ----------------
    else if (mode == "dynamic") {
        if (argc < 10) {
            cerr << "dynamic: need threads + chunk + granularity\n";
            return 1;
        }

        size_t threads = stoul(argv[5]);
        size_t ct = stoul(argv[6]);
        size_t clat = stoul(argv[7]);
        size_t clon = stoul(argv[8]);
        size_t gran = stoul(argv[9]);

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

    // ---------- output ----------
    cout << time_taken << "," << result_val << endl;

    return 0;
}
