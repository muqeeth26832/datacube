#include <iostream>
#include <fstream>
#include <chrono>
#include <string>
#include <vector>
#include <cstring>
#include "src/cube/simple_cube.h"
#include "src/olap/full.h"
#include "src/olap/rollup.h"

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

// For rollup operations that return SimpleCube instead of scalar
template<typename Func>
pair<double, SimpleCube<float>> benchmark_rollup(Func f, int runs = 3) {
    double total = 0.0;
    SimpleCube<float> result(1, 1, 1); // Placeholder

    for (int i = 0; i < runs; i++) {
        auto start = chrono::high_resolution_clock::now();
        result = f();
        auto end = chrono::high_resolution_clock::now();

        chrono::duration<double> diff = end - start;
        total += diff.count();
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
    if (argc < 6) {
        cerr << "Usage: ./benchmark <full|rollup> <mode> LAT LON T [--data-file FILE] [params...]" << endl;
        cerr << "Operations: full, rollup" << endl;
        cerr << "Modes: seq, static, dynamic, omp" << endl;
        cerr << "Example: ./benchmark full seq 100 100 50" << endl;
        cerr << "         ./benchmark rollup static 100 100 50 4 5 10 10 --data-file data.bin" << endl;
        return 1;
    }

    string operation = argv[1];
    string mode = argv[2];
    size_t LAT = 0, LON = 0, T = 0;
    try {
        LAT = stoul(argv[3]);
        LON = stoul(argv[4]);
        T = stoul(argv[5]);
    } catch (const std::exception& e) {
        cerr << "Parse error: " << e.what() << endl;
        cerr << "argv[3]=" << argv[3] << " argv[4]=" << argv[4] << " argv[5]=" << argv[5] << endl;
        return 1;
    }

    string data_file;
    bool use_file = false;
    int data_file_idx = 6;
    if (argc > 6 && string(argv[6]) == "--data-file") {
        data_file = argv[7];
        use_file = true;
        data_file_idx = 8;
    }

    SimpleCube<float> cube = generate_cube(T, LAT, LON);
    if (use_file) {
        cube = load_from_file(data_file, T, LAT, LON);
    }

    double time_taken = 0.0;
    double result = 0.0;

    if (operation == "full") {
        olap::Area A{{0, LAT}, {0, LON}};
        olap::Duration D{0, T};

        if (mode == "seq") {
            auto [time, res] = benchmark([&]() {
                return olap::FullSeq<float>(cube, A, D, olap::mean_agg_factory);
            });
            time_taken = time;
            result = res;
        }
        else if (mode == "static") {
            int arg_idx = use_file ? data_file_idx : 6;
            if (argc < arg_idx + 3) {
                cerr << "static: need threads + chunk sizes" << endl;
                return 1;
            }
            size_t threads = stoul(argv[arg_idx]);
            size_t ct = stoul(argv[arg_idx + 1]);
            size_t clat = stoul(argv[arg_idx + 2]);
            size_t clon = stoul(argv[arg_idx + 3]);

            olap::SubCubeSize S{ct, clat, clon};

            auto [time, res] = benchmark([&]() {
                return olap::FullStatic<float>(cube, A, D, olap::mean_agg_factory, threads, S);
            });
            time_taken = time;
            result = res;
        }
        else if (mode == "dynamic") {
            int arg_idx = use_file ? data_file_idx : 6;
            if (argc < arg_idx + 4) {
                cerr << "dynamic: need threads + chunk + granularity" << endl;
                return 1;
            }
            size_t threads = stoul(argv[arg_idx]);
            size_t ct = stoul(argv[arg_idx + 1]);
            size_t clat = stoul(argv[arg_idx + 2]);
            size_t clon = stoul(argv[arg_idx + 3]);
            size_t gran = stoul(argv[arg_idx + 4]);

            olap::SubCubeSize S{ct, clat, clon};

            auto [time, res] = benchmark([&]() {
                return olap::FullDynamic<float>(cube, A, D, olap::mean_agg_factory, threads, S, gran);
            });
            time_taken = time;
            result = res;
        }
        else if (mode == "omp") {
            auto [time, res] = benchmark([&]() {
                return olap::FullOMPSimple<float>(cube, A, D);
            });
            time_taken = time;
            result = res;
        }
        else {
            cerr << "Unknown mode: " << mode << endl;
            return 1;
        }
    }
    else if (operation == "rollup") {
        olap::Area A{{0, LAT}, {0, LON}};
        olap::Duration D{0, T};
        
        if (mode == "seq") {
            auto [time, res] = benchmark_rollup([&]() {
                return olap::RollupSeq<float>(cube, A, D, olap::mean_agg_factory);
            });
            time_taken = time;
            // For rollup, output a representative value (e.g., mean of output)
            result = 0.0;
            int count = 0;
            for (size_t i = 0; i < res.time_dim(); ++i) {
                for (size_t j = 0; j < res.lat_dim(); ++j) {
                    for (size_t k = 0; k < res.lon_dim(); ++k) {
                        float val = res.at(i, j, k);
                        if (val >= 0) {
                            result += val;
                            count++;
                        }
                    }
                }
            }
            result = count > 0 ? result / count : -1.0;
        }
        else if (mode == "static") {
            int arg_idx = use_file ? data_file_idx : 6;
            if (argc < arg_idx + 3) {
                cerr << "static: need threads + chunk sizes" << endl;
                return 1;
            }
            size_t threads = stoul(argv[arg_idx]);
            size_t ct = stoul(argv[arg_idx + 1]);
            size_t clat = stoul(argv[arg_idx + 2]);
            size_t clon = stoul(argv[arg_idx + 3]);

            olap::ChunkDim cd{ct, clat, clon};

            auto [time, res] = benchmark_rollup([&]() {
                return olap::RollupStatic<float>(cube, A, D, olap::mean_agg_factory, threads, cd);
            });
            time_taken = time;
            result = 0.0;
            int count = 0;
            for (size_t i = 0; i < res.time_dim(); ++i) {
                for (size_t j = 0; j < res.lat_dim(); ++j) {
                    for (size_t k = 0; k < res.lon_dim(); ++k) {
                        float val = res.at(i, j, k);
                        if (val >= 0) {
                            result += val;
                            count++;
                        }
                    }
                }
            }
            result = count > 0 ? result / count : -1.0;
        }
        else if (mode == "dynamic") {
            int arg_idx = use_file ? data_file_idx : 6;
            if (argc < arg_idx + 4) {
                cerr << "dynamic: need threads + chunk + granularity" << endl;
                return 1;
            }
            size_t threads = stoul(argv[arg_idx]);
            size_t ct = stoul(argv[arg_idx + 1]);
            size_t clat = stoul(argv[arg_idx + 2]);
            size_t clon = stoul(argv[arg_idx + 3]);
            size_t gran = stoul(argv[arg_idx + 4]);

            olap::ChunkDim cd{ct, clat, clon};

            auto [time, res] = benchmark_rollup([&]() {
                return olap::RollupDynamic<float>(cube, A, D, olap::mean_agg_factory, threads, cd, gran);
            });
            time_taken = time;
            result = 0.0;
            int count = 0;
            for (size_t i = 0; i < res.time_dim(); ++i) {
                for (size_t j = 0; j < res.lat_dim(); ++j) {
                    for (size_t k = 0; k < res.lon_dim(); ++k) {
                        float val = res.at(i, j, k);
                        if (val >= 0) {
                            result += val;
                            count++;
                        }
                    }
                }
            }
            result = count > 0 ? result / count : -1.0;
        }
        else if (mode == "omp") {
            int arg_idx = use_file ? data_file_idx : 6;
            if (argc < arg_idx + 2) {
                cerr << "omp: need threads + chunk sizes" << endl;
                return 1;
            }
            size_t threads = stoul(argv[arg_idx]);
            size_t ct = stoul(argv[arg_idx + 1]);
            size_t clat = stoul(argv[arg_idx + 2]);
            size_t clon = stoul(argv[arg_idx + 3]);

            olap::ChunkDim cd{ct, clat, clon};

            auto [time, res] = benchmark_rollup([&]() {
                return olap::RollupOmp<float>(cube, A, D, olap::mean_agg_factory, threads, cd);
            });
            time_taken = time;
            result = 0.0;
            int count = 0;
            for (size_t i = 0; i < res.time_dim(); ++i) {
                for (size_t j = 0; j < res.lat_dim(); ++j) {
                    for (size_t k = 0; k < res.lon_dim(); ++k) {
                        float val = res.at(i, j, k);
                        if (val >= 0) {
                            result += val;
                            count++;
                        }
                    }
                }
            }
            result = count > 0 ? result / count : -1.0;
        }
        else {
            cerr << "Unknown mode: " << mode << endl;
            return 1;
        }
    }
    else {
        cerr << "Unknown operation: " << operation << ". Supported: 'full', 'rollup'" << endl;
        return 1;
    }

    cout << time_taken * 1000.0 << "," << result << endl;

    return 0;
}