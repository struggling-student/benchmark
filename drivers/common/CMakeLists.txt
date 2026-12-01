# drivers/common: the engine-neutral timing core shared by the native drivers (drivers/README.md).
#
# Two targets:
#   bench_common    static library (bench.c), C11 + POSIX, no dependencies; link it from a C or C++ driver.
#   bench_selftest  a probe of SHA-256, the manifest reader, the JSON writer and the argmax for tests/drivers/.
#
# Used by drivers/CMakeLists.txt (add_subdirectory(common)); also builds on its own:
#   cmake -S drivers/common -B <build dir> && cmake --build <build dir>
cmake_minimum_required(VERSION 3.25)
set(_bench_selftest_exclude EXCLUDE_FROM_ALL) # inside the drivers build: only on request (--target bench_selftest)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(bench_common LANGUAGES C)
  set(_bench_selftest_exclude)
endif()

add_library(bench_common STATIC bench.c)
target_include_directories(bench_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(bench_common PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
                                              POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(bench_common PRIVATE _POSIX_C_SOURCE=200809L)
target_compile_options(bench_common PRIVATE -Wall -Wextra -Wpedantic)
find_library(BENCH_LIBM m)
if(BENCH_LIBM)
  target_link_libraries(bench_common PUBLIC "${BENCH_LIBM}")
endif()

add_executable(bench_selftest ${_bench_selftest_exclude} bench_selftest.c)
set_target_properties(bench_selftest PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_compile_options(bench_selftest PRIVATE -Wall -Wextra -Wpedantic)
target_link_libraries(bench_selftest PRIVATE bench_common)
