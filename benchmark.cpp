#include <iostream>
#include <fstream>
#include <chrono>
#include <string>
#include <vector>
#include <cstring>
#include "src/cube/simple_cube.h"
#include "src/olap/full.h"

using namespace std;
using namespace olap;

template<typename Func>
pair<double, double> benchmark(Func f, int runs = 3) {
    double total = 0.0;
    double result = 0.0;

    for (int i = 0; i < runs; i++) {
        auto start = chrono::high_resolution_clock::now();
        result = f();
        auto end = chrono::high_resolution_clock::now();

        chrono::duration<double> diff = end - start;
        total += diff.count();
        (void)result;
    }

    return {total / runs, result};
}

SimpleCube<float> generate_cube(size_t T, size_t LAT, size_t LON) {
    SimpleCube<float> cube(T, LAT, LON);
    for (size_t t = 0; t < T; ++t)
        for (size_t i = 0; i < LAT; ++i)
            for (size_t j = 0; j < LON; ++j)
                cube.at(t, i, j) = static_cast<float>((i + j + t) % 100);
    return cube;
}

SimpleCube<float> load_from_file(const string& filename, size_t T, size_t LAT, size_t LON) {
    SimpleCube<float> cube(T, LAT, LON);
    
    ifstream file(filename, ios::binary | ios::ate);
    if (!file.is_open()) {
        cerr << "Error: Cannot open file " << filename << endl;
        return cube;
    }
    
    streampos file_size = file.tellg();
    file.seekg(0, ios::beg);
    
    size_t expected = T * LAT * LON * sizeof(float);
    if (file_size != static_cast<streampos>(expected)) {
        cerr << "Error: File size mismatch. Expected " << expected << " got " << file_size << endl;
        return cube;
    }
    
    vector<float> data(T * LAT * LON);
    file.read(reinterpret_cast<char*>(data.data()), expected);
    file.close();

    size_t idx = 0;
    for (size_t t = 0; t < T; ++t)
        for (size_t i = 0; i < LAT; ++i)
            for (size_t j = 0; j < LON; ++j)
                cube.at(t, i, j) = data[idx++];

    return cube;
}

int main(int argc, char* argv[]) {
    if (argc < 5) {
        cerr << "Usage: ./benchmark <mode> LAT LON T [--data-file FILE]" << endl;
        cerr << "Modes: seq, static, dynamic, omp" << endl;
        return 1;
    }

    string mode = argv[1];
    size_t LAT = stoul(argv[2]);
    size_t LON = stoul(argv[3]);
    size_t T = stoul(argv[4]);

    string data_file;
    bool use_file = false;
    if (argc > 5 && string(argv[5]) == "--data-file") {
        data_file = argv[6];
        use_file = true;
    }

    SimpleCube<float> cube = generate_cube(T, LAT, LON);
    if (use_file) {
        cube = load_from_file(data_file, T, LAT, LON);
    }

    Area A{{0, LAT}, {0, LON}};
    Duration D{0, T};

    double time_taken = 0.0;
    double result = 0.0;

    if (mode == "seq") {
        auto [time, res] = benchmark([&]() {
            return FullSeq<float>(cube, A, D, mean_agg_factory);
        });
        time_taken = time;
        result = res;
    }
    else if (mode == "static") {
        size_t arg_idx = use_file ? 7 : 5;
        if (argc < arg_idx + 3) {
            cerr << "static: need threads + chunk sizes" << endl;
            return 1;
        }
        size_t threads = stoul(argv[arg_idx]);
        size_t ct = stoul(argv[arg_idx + 1]);
        size_t clat = stoul(argv[arg_idx + 2]);
        size_t clon = stoul(argv[arg_idx + 3]);

        SubCubeSize S{ct, clat, clon};

        auto [time, res] = benchmark([&]() {
            return FullStatic<float>(cube, A, D, mean_agg_factory, threads, S);
        });
        time_taken = time;
        result = res;
    }
    else if (mode == "dynamic") {
        size_t arg_idx = use_file ? 7 : 5;
        if (argc < arg_idx + 4) {
            cerr << "dynamic: need threads + chunk + granularity" << endl;
            return 1;
        }
        size_t threads = stoul(argv[arg_idx]);
        size_t ct = stoul(argv[arg_idx + 1]);
        size_t clat = stoul(argv[arg_idx + 2]);
        size_t clon = stoul(argv[arg_idx + 3]);
        size_t gran = stoul(argv[arg_idx + 4]);

        SubCubeSize S{ct, clat, clon};

        auto [time, res] = benchmark([&]() {
            return FullDynamic<float>(cube, A, D, mean_agg_factory, threads, S, gran);
        });
        time_taken = time;
        result = res;
    }
    else if (mode == "omp") {
        auto [time, res] = benchmark([&]() {
            return FullOMPSimple<float>(cube, A, D);
        });
        time_taken = time;
        result = res;
    }
    else {
        cerr << "Unknown mode: " << mode << endl;
        return 1;
    }

    cout << time_taken * 1000.0 << "," << result << endl;

    return 0;
}