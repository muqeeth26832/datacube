cmake_minimum_required(VERSION 3.16)
project(datacube LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable OpenMP if available
find_package(OpenMP QUIET)

add_executable(bench src/main.cpp)
target_include_directories(bench PRIVATE src)

if(OpenMP_CXX_FOUND)
    target_link_libraries(bench PRIVATE OpenMP::OpenMP_CXX)
    target_compile_definitions(bench PRIVATE HAVE_OPENMP)
endif()

# Compiler warnings
target_compile_options(bench PRIVATE -Wall -Wextra -O2)
