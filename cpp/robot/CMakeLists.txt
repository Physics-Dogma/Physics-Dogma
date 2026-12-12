# Native rigid-rigid contact of the dynamic Panda (Moreau-Jean step of src/robot/nonsmooth.py, narrow phase of
# src/robot/collision.py and src/robot/gjk.py, projected Gauss-Seidel and the Alart-Curnier Newton of
# src/robot/nonsmooth_kernels.py): Python extension module `_robot_native` (nanobind).
# Build with  python scripts/build/build_robot_native.py  (copies the module to src/robot/).
# Separate from cpp/fem (FEM step), cpp/flight (x500) and cpp/floating_base (orbit planner): its own small module.
cmake_minimum_required(VERSION 3.18)
project(robot_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(ROBOT_NATIVE_MARCH "Optimise for the build machine (-march=native)" OFF)
set(ROBOT_EIGEN_DIR "" CACHE PATH "Eigen 3 source / include directory (default: find_package, else download 3.4.0)")

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

if(ROBOT_EIGEN_DIR)
  set(EIGEN_INCLUDE "${ROBOT_EIGEN_DIR}")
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
message(STATUS "robot_native: Eigen from ${EIGEN_INCLUDE}")

nanobind_add_module(_robot_native NB_STATIC src/rigid.cpp src/module.cpp)
target_include_directories(_robot_native PRIVATE "${EIGEN_INCLUDE}")
# no FMA contraction or fast-math: the kernels follow the Python reference operation by operation; Eigen's own
# vectorised products are not used in the solver loops (explicit loops in the order of the numba kernels)
target_compile_options(_robot_native PRIVATE -O3 -ffp-contract=off -fno-fast-math -Wall)
target_compile_definitions(_robot_native PRIVATE EIGEN_DONT_PARALLELIZE EIGEN_DONT_VECTORIZE)
if(ROBOT_NATIVE_MARCH)
  target_compile_options(_robot_native PRIVATE -march=native)
endif()
