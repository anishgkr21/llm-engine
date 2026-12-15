cmake_minimum_required(VERSION 3.18)
project(llm_engine LANGUAGES CXX)

# CUDA is enabled later, when the first CUDA code lands (DESIGN.md D4, D8).

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# Core engine library. Position-independent so it can be linked into llm_ops.
add_library(llm_core
  src/model/weights.cpp
  src/kernels/cpu_ops.cpp
)
target_include_directories(llm_core PUBLIC src)
set_target_properties(llm_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# C interface to the ops, loaded by the Python tests through ctypes (DESIGN.md D13).
add_library(llm_ops SHARED src/kernels/c_api.cpp)
target_link_libraries(llm_ops PRIVATE llm_core)
target_compile_definitions(llm_ops PRIVATE LLM_OPS_BUILD)
set_target_properties(llm_ops PROPERTIES CXX_VISIBILITY_PRESET hidden)
if(MINGW)
  # Bundle the MinGW C++ runtime into the DLL. Python's DLL loader ignores PATH,
  # so it could not find libstdc++-6.dll otherwise.
  target_link_options(llm_ops PRIVATE -static)
endif()

enable_testing()

add_executable(run_tests
  tests/test_main.cpp
  tests/test_platform.cpp
  tests/test_weights.cpp
  tests/test_cpu_ops.cpp
)
target_include_directories(run_tests PRIVATE tests)
target_link_libraries(run_tests PRIVATE llm_core)
add_test(NAME unit_tests COMMAND run_tests)

# Test helper driven by tests/python/test_loader.py.
add_executable(dump_weights tests/dump_weights.cpp)
target_link_libraries(dump_weights PRIVATE llm_core)
