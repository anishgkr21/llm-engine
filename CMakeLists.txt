cmake_minimum_required(VERSION 3.18)
project(llm_engine LANGUAGES CXX)

# CUDA is opt-in: configure with -DLLM_CUDA=ON (DESIGN.md D21). The default build has no
# CUDA code and needs no CUDA toolkit, so it also builds on machines without a GPU.
option(LLM_CUDA "Build the CUDA code (needs nvcc 12 or newer)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Warnings for C++ sources only: nvcc does not accept these flags directly. CUDA sources
# get their own flags in the LLM_CUDA block below.
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/W4>)
else()
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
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

# Benchmarks (D27, D28), driven by bench/run_bench.py. Without CUDA: the CPU engine only.
add_executable(llm_bench src/cli/bench.cpp)
target_link_libraries(llm_bench PRIVATE llm_core)
if(MINGW)
  target_link_options(llm_bench PRIVATE -static)
endif()

# Test helper driven by tests/python/test_loader.py.
add_executable(dump_weights tests/dump_weights.cpp)
target_link_libraries(dump_weights PRIVATE llm_core)

# ---------------------------------------------------------------------------------------
# CUDA (DESIGN.md D21). Only with -DLLM_CUDA=ON; asking for it without nvcc is an error,
# never a silent CPU-only build.
if(LLM_CUDA)
  if(MINGW)
    message(FATAL_ERROR "LLM_CUDA needs nvcc, which on Windows only works with MSVC, not MinGW")
  endif()
  # Must be set before enable_language(CUDA), which otherwise picks the compiler's default.
  # 75 = Turing (T4). Override on the command line for another GPU, e.g.
  # -DCMAKE_CUDA_ARCHITECTURES=86.
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
  endif()
  enable_language(CUDA)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.0)
    message(FATAL_ERROR "LLM_CUDA needs nvcc 12 or newer; found ${CMAKE_CUDA_COMPILER_VERSION} "
                        "at ${CMAKE_CUDA_COMPILER}")
  endif()
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  # One copy of the runtime: the shared libcudart, which CUDA::cudart also names.
  set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  find_package(CUDAToolkit REQUIRED)
  message(STATUS "CUDA: nvcc ${CMAKE_CUDA_COMPILER_VERSION}, architectures ${CMAKE_CUDA_ARCHITECTURES}")

  # Recorded in llm_device_info's report. A list's ';' would split the definition.
  string(REPLACE ";" "," LLM_CUDA_ARCHS_STR "${CMAKE_CUDA_ARCHITECTURES}")

  add_library(llm_cuda STATIC
    src/runtime/device.cu
    src/model/gpu_weights.cpp      # weight upload (D22)
    src/kernels/cuda_ops.cu        # CUDA ops: embedding lookup (D22)
    src/runtime/device_kv_cache.cpp  # KV cache in GPU memory (D25)
    src/model/gpu_model.cpp        # the GPU forward pass (D26)
    src/runtime/event_recorder.cpp # per-op timing for the benchmarks (D27)
    src/kernels/bench_kernels.cu   # the bandwidth-ceiling kernel (D27)
  )
  target_include_directories(llm_cuda PUBLIC src)
  target_link_libraries(llm_cuda PUBLIC llm_core CUDA::cudart)
  # Position-independent like llm_core, so it can go into a shared library.
  set_target_properties(llm_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_options(llm_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall$<COMMA>-Wextra>)
  target_compile_definitions(llm_cuda PRIVATE
    LLM_CUDA_ARCHS="${LLM_CUDA_ARCHS_STR}"
    LLM_NVCC_VERSION="${CMAKE_CUDA_COMPILER_VERSION}")

  # Device report: properties, peak bandwidth from the specs, and the launch check.
  # llm_generate --gpu (D26 16d).
  target_link_libraries(llm_generate PRIVATE llm_cuda)
  target_compile_definitions(llm_generate PRIVATE LLM_HAVE_CUDA)

  # llm_bench with the GPU backend too (D27, D28).
  target_link_libraries(llm_bench PRIVATE llm_cuda)
  target_compile_definitions(llm_bench PRIVATE LLM_HAVE_CUDA)

  add_executable(llm_device_info src/cli/device_info.cpp)
  target_link_libraries(llm_device_info PRIVATE llm_cuda)

  # C interface to the CUDA ops, loaded by the Python tests through ctypes (D22).
  add_library(llm_cuda_ops SHARED src/kernels/cuda_c_api.cpp)
  target_link_libraries(llm_cuda_ops PRIVATE llm_cuda)
  set_target_properties(llm_cuda_ops PROPERTIES CXX_VISIBILITY_PRESET hidden)

  # Test helper driven by tests/python/test_gpu_weights.py (D22).
  add_executable(gpu_weights_check tests/gpu_weights_check.cpp)
  target_link_libraries(gpu_weights_check PRIVATE llm_cuda)

  # Test helper driven by tests/python/test_gpu_forward.py (D26): decode = prefill on a
  # model.bin, run under compute-sanitizer there.
  add_executable(gpu_forward_check tests/gpu_forward_check.cpp)
  target_link_libraries(gpu_forward_check PRIVATE llm_cuda)

  add_executable(run_cuda_tests tests/test_main.cpp tests/test_cuda.cpp)
  target_include_directories(run_cuda_tests PRIVATE tests)
  target_link_libraries(run_cuda_tests PRIVATE llm_cuda)
  add_test(NAME cuda_tests COMMAND run_cuda_tests)
endif()
