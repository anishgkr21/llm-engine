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

enable_testing()

add_executable(run_tests
  tests/test_main.cpp
  tests/test_platform.cpp
)
target_include_directories(run_tests PRIVATE tests)

add_test(NAME unit_tests COMMAND run_tests)
