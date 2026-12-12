# Native flight steps of the PX4 x500: Python extension module `_flight_native` (nanobind).
# Build with  python scripts/build/build_flight_native.py  (copies the module to src/aero/).
# Separate from cpp/CMakeLists.txt (MPM / LBM / shell) and cpp/fem (FEM step): its own small module.
cmake_minimum_required(VERSION 3.18)
project(flight_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(FLIGHT_NATIVE_MARCH "Optimise for the build machine (-march=native)" OFF)

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_flight_native NB_STATIC flight.cpp)
# no FMA contraction or fast-math: the steps follow the Python reference operation by operation
target_compile_options(_flight_native PRIVATE -O3 -ffp-contract=off -fno-fast-math -Wall)
if(FLIGHT_NATIVE_MARCH)
  target_compile_options(_flight_native PRIVATE -march=native)
endif()
