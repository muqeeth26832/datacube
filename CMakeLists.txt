cmake_minimum_required(VERSION 3.16)
project(datacube LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

set(ZARR_LOADER_SOURCES
    src/loader/zarr_loader.cpp
)

set(BUILDER_SOURCES
    src/builder/sc_builder.cpp
)

add_executable(benchmark benchmark.cpp)
target_sources(benchmark PRIVATE 
    ${ZARR_LOADER_SOURCES}
    ${BUILDER_SOURCES}
)
target_include_directories(benchmark PRIVATE src)
target_link_libraries(benchmark PRIVATE OpenMP::OpenMP_CXX)
target_compile_options(benchmark PRIVATE -Wall -Wextra -O2)

add_executable(bench src/main.cpp)
target_include_directories(bench PRIVATE src)
if(OpenMP_CXX_FOUND)
    target_link_libraries(bench PRIVATE OpenMP::OpenMP_CXX)
endif()
target_compile_options(bench PRIVATE -Wall -Wextra -O2)