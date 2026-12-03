cmake_minimum_required(VERSION 3.26)
project(octane_native LANGUAGES CXX)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(OpenMP REQUIRED)
if(NOT EXISTS "${ROCKETSIM_SOURCE}/src/RocketSim.h")
  message(FATAL_ERROR "Set ROCKETSIM_SOURCE to the pinned source checkout")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
  "import torch; from pathlib import Path; print(Path(torch.__file__).parent / 'include')"
  OUTPUT_VARIABLE TORCH_INCLUDE OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
file(GLOB_RECURSE PHYSICS CONFIGURE_DEPENDS
  "${ROCKETSIM_SOURCE}/src/*.cpp" "${ROCKETSIM_SOURCE}/libsrc/bullet3-3.24/*.cpp")
Python3_add_library(_native MODULE WITH_SOABI collector.cpp ${PHYSICS})
target_compile_features(_native PRIVATE cxx_std_20)
target_include_directories(_native PRIVATE "${ROCKETSIM_SOURCE}/src" "${ROCKETSIM_SOURCE}/libsrc" "${TORCH_INCLUDE}")
target_compile_definitions(_native PRIVATE RS_DONT_LOG=1 XXH_INLINE_ALL=1 XXH_STATIC_LINKING_ONLY=1)
target_compile_options(_native PRIVATE -O3 -fvisibility=hidden)
target_link_libraries(_native PRIVATE OpenMP::OpenMP_CXX)
set_target_properties(_native PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${OCTANE_OUTPUT}")
