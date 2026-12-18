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
  src/model/cpu_model.cpp
  src/model/tokenizer.cpp
  src/kernels/cpu_ops.cpp
  src/runtime/kv_cache.cpp
  src/runtime/sampler.cpp
  src/runtime/generate.cpp
)
target_include_directories(llm_core PUBLIC src)
set_target_properties(llm_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# OpenMP splits matmul output rows across threads (DESIGN.md D11). Without it the
# build is single-threaded and produces bit-identical results.
find_package(OpenMP)
if(OpenMP_CXX_FOUND AND MINGW)
  # OpenMP::OpenMP_CXX names the import library libgomp.dll.a by full path, which
  # -static cannot override, so llm_ops would need libgomp-1.dll at runtime. Passing
  # -fopenmp to the driver lets it pick libgomp.a for -static links (llm_ops) and
  # the DLL for ordinary executables.
  target_compile_options(llm_core PUBLIC ${OpenMP_CXX_FLAGS})
  target_link_options(llm_core PUBLIC ${OpenMP_CXX_FLAGS})
elseif(OpenMP_CXX_FOUND)
  target_link_libraries(llm_core PUBLIC OpenMP::OpenMP_CXX)
else()
  message(WARNING "OpenMP not found: CPU ops will run single-threaded")
endif()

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
  tests/test_kv_cache.cpp
  tests/test_cpu_model.cpp
  tests/test_tokenizer.cpp
  tests/test_generate.cpp
  tests/test_philox.cpp
  tests/test_sampler.cpp
)
target_include_directories(run_tests PRIVATE tests)
target_link_libraries(run_tests PRIVATE llm_core)
add_test(NAME unit_tests COMMAND run_tests)

# Greedy generation from the command line (DESIGN.md D17).
add_executable(llm_generate src/cli/generate.cpp)
target_link_libraries(llm_generate PRIVATE llm_core)
if(MINGW)
  # Runs as a subprocess of the tests; no dependency on MinGW DLLs being on PATH.
  target_link_options(llm_generate PRIVATE -static)
endif()

# Test helper driven by tests/python/test_loader.py.
add_executable(dump_weights tests/dump_weights.cpp)
target_link_libraries(dump_weights PRIVATE llm_core)
