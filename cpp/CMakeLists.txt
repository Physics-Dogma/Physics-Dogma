# Native engines (MLS-MPM granular, D3Q19 free-surface LBM, explicit shell FEM) as one nanobind extension module.
#
# Built in place by scripts/build/build_native.py:
#   cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(which python) \
#         -Dnanobind_DIR=$(python -m nanobind --cmake_dir)
#   cmake --build cpp/build -j
# The module src/native/_native.<abi>.so is written next to src/native/__init__.py.
cmake_minimum_required(VERSION 3.18...3.31)
project(rsim_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(RSIM_MARCH_NATIVE "Compile with -march=native (not portable to other CPUs)" OFF)
option(RSIM_OPENMP "Use OpenMP" ON)
set(RSIM_OUTPUT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../src/native" CACHE PATH "Where the extension module is written")

find_package(Python 3.10 COMPONENTS Interpreter Development.Module REQUIRED)
if(NOT nanobind_DIR)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_DIR)
endif()
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_native NB_STATIC
  src/bindings.cpp
  src/mpm.cpp
  src/lbm.cpp
  src/lbm_refine.cpp
  src/shell.cpp)

target_include_directories(_native PRIVATE src)
if(MSVC)
  target_compile_options(_native PRIVATE /O2)
else()
  target_compile_options(_native PRIVATE -O3 -fno-math-errno -Wall -Wno-unknown-pragmas)
endif()
if(RSIM_MARCH_NATIVE AND NOT MSVC)
  target_compile_options(_native PRIVATE -march=native)
  target_compile_definitions(_native PRIVATE RSIM_MARCH_NATIVE=1)
endif()
if(RSIM_OPENMP)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(_native PRIVATE OpenMP::OpenMP_CXX)
endif()

# scikit-build-core sets SKBUILD; then install into the package instead of writing in place
if(DEFINED SKBUILD)
  install(TARGETS _native LIBRARY DESTINATION src/native)
else()
  set_target_properties(_native PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${RSIM_OUTPUT_DIR}"
                                           LIBRARY_OUTPUT_DIRECTORY_RELEASE "${RSIM_OUTPUT_DIR}")
endif()
