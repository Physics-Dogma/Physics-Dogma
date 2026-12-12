# Native per-step physics of the FEM objects: Python extension module `_fem_native` (nanobind).
# Build with  python scripts/build/build_fem_native.py  (copies the module to src/native_fem/).
cmake_minimum_required(VERSION 3.18)
project(fem_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(FEM_NATIVE_MARCH "Optimise for the build machine (-march=native)" ON)
option(FEM_NATIVE_OPENMP "Parallel element assembly of the full model (OpenMP)" ON)
set(FEM_EIGEN_DIR "" CACHE PATH "Eigen 3 source / include directory (default: find_package, else download 3.4.0)")

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

# ---- Eigen (header only)
if(FEM_EIGEN_DIR)
  set(EIGEN_INCLUDE "${FEM_EIGEN_DIR}")
else()
  find_package(Eigen3 3.3 QUIET NO_MODULE)
  if(TARGET Eigen3::Eigen)
    get_target_property(EIGEN_INCLUDE Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
  else()
    include(FetchContent)
    FetchContent_Declare(eigen
      URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
      URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72
      DOWNLOAD_EXTRACT_TIMESTAMP TRUE
      SOURCE_SUBDIR no_cmake_project)  # headers only, Eigen's own CMake project is not configured
    FetchContent_MakeAvailable(eigen)
    set(EIGEN_INCLUDE "${eigen_SOURCE_DIR}")
  endif()
endif()
message(STATUS "fem_native: Eigen from ${EIGEN_INCLUDE}")

nanobind_add_module(_fem_native NB_STATIC
  src/module.cpp src/contact.cpp src/solid.cpp src/reduced.cpp src/full.cpp src/supernodal.cpp)
target_include_directories(_fem_native PRIVATE "${EIGEN_INCLUDE}")
# no FMA contraction or fast-math: the kernels follow the Python reference operation by operation
target_compile_options(_fem_native PRIVATE -O3 -ffp-contract=off -fno-fast-math -Wall -Wno-unknown-pragmas)
target_compile_definitions(_fem_native PRIVATE EIGEN_DONT_PARALLELIZE)
if(FEM_NATIVE_MARCH)
  target_compile_options(_fem_native PRIVATE -march=native)
endif()
if(FEM_NATIVE_OPENMP)
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
    target_link_libraries(_fem_native PRIVATE OpenMP::OpenMP_CXX)
  endif()
endif()
