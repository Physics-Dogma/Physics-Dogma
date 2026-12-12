# Native floating-base kernels of the orbit ping-pong planner and plant: Python extension module `_fbase_native`
# (nanobind + Eigen). Build with  python scripts/build/build_fbase_native.py  (copies the module to src/robot/).
# Separate from cpp/CMakeLists.txt (MPM / LBM / shell), cpp/fem (FEM step) and cpp/flight (x500): its own small module.
cmake_minimum_required(VERSION 3.18)
project(fbase_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(FBASE_NATIVE_MARCH "Optimise for the build machine (-march=native)" OFF)
set(FBASE_EIGEN_DIR "" CACHE PATH "Eigen 3 source / include directory (default: the copy of the FEM build, else find_package, else download 3.4.0)")

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

# ---- Eigen (header only)
if(FBASE_EIGEN_DIR)
  set(EIGEN_INCLUDE "${FBASE_EIGEN_DIR}")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../../build/fem_native/_deps/eigen-src/Eigen/Dense")
  set(EIGEN_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../build/fem_native/_deps/eigen-src")
else()
  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(TARGET Eigen3::Eigen)
    get_target_property(EIGEN_INCLUDE Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
  else()
    include(FetchContent)
    FetchContent_Declare(eigen
      URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
      SOURCE_SUBDIR no_cmake_project)  # headers only, Eigen's own CMake project is not configured
    FetchContent_MakeAvailable(eigen)
    set(EIGEN_INCLUDE "${eigen_SOURCE_DIR}")
  endif()
endif()
message(STATUS "fbase_native: Eigen from ${EIGEN_INCLUDE}")

nanobind_add_module(_fbase_native NB_STATIC fbase.cpp)
target_include_directories(_fbase_native PRIVATE "${EIGEN_INCLUDE}")
# no FMA contraction or fast-math: the kernels follow the Python / numba reference operation by operation
target_compile_options(_fbase_native PRIVATE -O3 -ffp-contract=off -fno-fast-math -Wall)
if(FBASE_NATIVE_MARCH)
  target_compile_options(_fbase_native PRIVATE -march=native)
endif()
