#!/bin/bash
set -e

cd "$(dirname "$0")"

OS="$(uname -s)"

if [ "$OS" = "Linux" ]; then
    echo "Compiling for Linux..."
    g++ -O3 -fopenmp -lpthread -std=c++17 benchmark.cpp -o benchmark
elif [ "$OS" = "Darwin" ]; then
    echo "Compiling for Mac..."
    g++ -O2 -Xpreprocessor -fopenmp -lomp -lpthread -std=c++17 benchmark.cpp -o benchmark
else
    echo "COMPILE_FAILED: Unknown OS"
    exit 1
fi

if [ $? -eq 0 ]; then
    echo "COMPILE_OK"
else
    echo "COMPILE_FAILED"
    exit 1
fi
