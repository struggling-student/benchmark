# Native drivers of the benchmark (drivers/README.md). Built by scripts/build-<engine>.sh, never by hand in a campaign.
#
# TinyLlama.c (ADR-006): the engine has no library target or public header, so the driver is compiled against the
# source files of a pinned TinyLlama.c tree given by path, without modifying it:
#
#   cmake -S drivers -B <build dir> -DTINYLLAMA_SOURCE=<tree at the pin> [-DTINYLLAMA_COMMIT=<hex>]
#   cmake --build <build dir> --target tinyllama_driver_fp32 tinyllama_driver_q8
#
# The tree's own CMakeLists.txt is added as a subdirectory with its tests off, so the engine is compiled exactly as
# TinyLlama.c compiles its `run` (FP32) and `runq` (Q8_0) executables: the same OBJECT libraries (tl_common_native,
# tl_engine_native and tl_fp32_native / tl_int8_native), the same defines, include path and flags (tl_set_native).
# Only the main program differs: drivers/tinyllama_driver.c + drivers/common/bench.c, plus TinyLlama.c's own
# src/app/report.c for its placement report. TinyLlama.c's `run` and `runq` stay available as targets (cross-check).
#
# drivers/common is engine-neutral (bench_common); the llama.cpp driver (WP-3.2) links the same library.

# TinyLlama.c sets its MODE=release flags as cache entries before its project() so they win over CMake's defaults
# (TinyLlama.c@c5c73e3:CMakeLists.txt:13-20, "Release keeps asserts live"). Here project() runs first, so the same entry
# must exist before it, or TinyLlama.c's sources would be compiled with CMake's "-O3 -DNDEBUG". Keep it equal to the
# pinned CMakeLists.txt; build-tinyllama.sh records the flags actually used (from <build dir>/config).
cmake_minimum_required(VERSION 3.25)
set(CMAKE_C_FLAGS_RELEASE "-O3" CACHE STRING "C flags of MODE=release (as TinyLlama.c)")
project(bench_drivers LANGUAGES C)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

add_subdirectory(common)

set(TINYLLAMA_SOURCE "" CACHE PATH "TinyLlama.c source tree at the pinned commit (read only)")
set(TINYLLAMA_COMMIT "" CACHE STRING "Commit of TINYLLAMA_SOURCE, embedded in the driver (empty = unknown)")

if(TINYLLAMA_SOURCE)
  if(NOT EXISTS "${TINYLLAMA_SOURCE}/CMakeLists.txt" OR NOT EXISTS "${TINYLLAMA_SOURCE}/src/core/runtime.h")
    message(FATAL_ERROR "TINYLLAMA_SOURCE=${TINYLLAMA_SOURCE} is not a TinyLlama.c tree")
  endif()
  # Only the engine: no test binaries (TinyLlama.c's run and runq are still declared).
  set(TINYLLAMA_BUILD_TESTS OFF CACHE BOOL "TinyLlama.c test binaries" FORCE)
  add_subdirectory("${TINYLLAMA_SOURCE}" tinyllama)

  foreach(_part common engine fp32 int8 app)
    if(NOT TARGET tl_${_part}_native)
      message(FATAL_ERROR "TinyLlama.c at ${TINYLLAMA_SOURCE} has no target tl_${_part}_native: the driver build "
                          "follows the pinned CMakeLists.txt (ADR-006) and needs an update for this tree")
    endif()
  endforeach()
  # BUILD_MODE and BUILD_FLAGS exactly as TinyLlama.c gives them to its report (the tl_app_native definitions).
  get_target_property(_tl_app_definitions tl_app_native COMPILE_DEFINITIONS)

  # The engine sources each driver links, read from the pinned CMakeLists.txt (recorded by build-tinyllama.sh).
  set(_tl_sources_json "{")
  set(_tl_first TRUE)
  foreach(_part common engine fp32 int8)
    get_target_property(_tl_part_sources tl_${_part}_native SOURCES)
    set(_tl_items "")
    foreach(_source IN LISTS _tl_part_sources)
      if(IS_ABSOLUTE "${_source}")
        file(RELATIVE_PATH _source "${TINYLLAMA_SOURCE}" "${_source}")
      endif()
      list(APPEND _tl_items "\"${_source}\"")
    endforeach()
    list(JOIN _tl_items ", " _tl_items_text)
    if(NOT _tl_first)
      string(APPEND _tl_sources_json ", ")
    endif()
    string(APPEND _tl_sources_json "\"${_part}\": [${_tl_items_text}]")
    set(_tl_first FALSE)
  endforeach()
  string(APPEND _tl_sources_json ", \"app\": [\"src/app/report.c\"]}")
  file(WRITE "${CMAKE_BINARY_DIR}/tinyllama-sources.json" "${_tl_sources_json}\n")

  # tinyllama_driver_<precision>: <format part> + engine + common, in the order of TinyLlama.c's tl_binary(run …).
  foreach(_variant "fp32;fp32" "q8;int8")
    list(GET _variant 0 _precision)
    list(GET _variant 1 _format)
    set(_target tinyllama_driver_${_precision})
    add_executable(${_target} tinyllama_driver.c "${TINYLLAMA_SOURCE}/src/app/report.c")
    target_sources(${_target} PRIVATE $<TARGET_OBJECTS:tl_${_format}_native> $<TARGET_OBJECTS:tl_engine_native>
                                      $<TARGET_OBJECTS:tl_common_native>)
    target_link_libraries(${_target} PRIVATE tl_set_native bench_common)
    target_compile_definitions(${_target} PRIVATE ${_tl_app_definitions}
                                                  BENCH_TINYLLAMA_COMMIT="${TINYLLAMA_COMMIT}")
    set_target_properties(${_target} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
                                                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
