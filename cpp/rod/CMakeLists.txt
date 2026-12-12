# Native discrete elastic rod engine of the thread and hair examples (src/rod/system.py is the Python reference):
# Python extension module `_rod_native` (nanobind). Build with  python scripts/build/build_rod_native.py
# (copies the module to src/rod/). A separate CMake project: it does not touch the other native targets.
cmake_minimum_required(VERSION 3.18)
project(rod_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(ROD_NATIVE_MARCH "Optimise for the build machine (-march=native)" OFF)
set(ROD_EIGEN_DIR "" CACHE PATH "Eigen 3 source / include directory (default: find_package, else download 3.4.0)")

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)
find_package(OpenMP)

if(ROD_EIGEN_DIR)
  set(EIGEN_INCLUDE "${ROD_EIGEN_DIR}")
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
      SOURCE_SUBDIR no_cmake_project)
    FetchContent_MakeAvailable(eigen)
    set(EIGEN_INCLUDE "${eigen_SOURCE_DIR}")
  endif()
endif()
message(STATUS "rod_native: Eigen from ${EIGEN_INCLUDE}")

nanobind_add_module(_rod_native NB_STATIC src/rod.cpp src/module.cpp)
target_include_directories(_rod_native PRIVATE "${EIGEN_INCLUDE}")
# no fast-math: the results follow the Python reference to round-off
target_compile_options(_rod_native PRIVATE -O3 -fno-fast-math -Wall)
# Eigen may use OpenMP in its dense products (the capacitance LU of the rod-rod coupling)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_rod_native PRIVATE OpenMP::OpenMP_CXX)
endif()
if(ROD_NATIVE_MARCH)
  target_compile_options(_rod_native PRIVATE -march=native)
endif()
