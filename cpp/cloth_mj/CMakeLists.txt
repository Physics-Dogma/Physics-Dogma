# MuJoCo-algorithm cloth step (2D flex, discrete integrator, soft contact, primal Newton) of src/cloth/mj_reference.py: Python extension
# module `_cloth_mj_native` (nanobind). Build with  python scripts/build/build_cloth_mj_native.py  (copies the module to src/cloth/).
# Its own small project, separate from cpp/fem, cpp/robot and the other native modules.
cmake_minimum_required(VERSION 3.18)
project(cloth_mj_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(CLOTH_MJ_MARCH "Optimise for the build machine (-march=native)" ON)
set(CLOTH_MJ_EIGEN_DIR "" CACHE PATH "Eigen 3 source / include directory (default: find_package, else download 3.4.0)")

find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                OUTPUT_VARIABLE nanobind_ROOT OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(nanobind CONFIG REQUIRED)

if(CLOTH_MJ_EIGEN_DIR)
  set(EIGEN_INCLUDE "${CLOTH_MJ_EIGEN_DIR}")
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
message(STATUS "cloth_mj_native: Eigen from ${EIGEN_INCLUDE}")

nanobind_add_module(_cloth_mj_native NB_STATIC src/mj.cpp src/module.cpp ../fem/src/supernodal.cpp)
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
  target_link_libraries(_cloth_mj_native PRIVATE OpenMP::OpenMP_CXX)
endif()
target_include_directories(_cloth_mj_native PRIVATE "${EIGEN_INCLUDE}")
target_compile_options(_cloth_mj_native PRIVATE -O3 -ffp-contract=off -fno-fast-math -Wall)
target_compile_definitions(_cloth_mj_native PRIVATE EIGEN_DONT_PARALLELIZE)
if(CLOTH_MJ_MARCH)
  target_compile_options(_cloth_mj_native PRIVATE -march=native)
endif()
