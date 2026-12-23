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

  # Settings the engine can name at run time (ADR-049). A tree from before a setting has no function for it: the driver
  # then reports the only behaviour that tree has.
  set(_tl_reports "")
  foreach(_name kernels_kv_dtype_name k_q8_decode_name)
    file(STRINGS "${TINYLLAMA_SOURCE}/src/kernels/kernels.h" _declared REGEX "[ *]${_name}\\(")
    if(_declared)
      string(TOUPPER "BENCH_HAS_${_name}" _macro)
      list(APPEND _tl_reports ${_macro})
    endif()
  endforeach()

  # tinyllama_driver_<precision>: <format part> + engine + common, in the order of TinyLlama.c's tl_binary(run …).
  foreach(_variant "fp32;fp32" "q8;int8")
    list(GET _variant 0 _precision)
    list(GET _variant 1 _format)
    set(_target tinyllama_driver_${_precision})
    add_executable(${_target} tinyllama_driver.c "${TINYLLAMA_SOURCE}/src/app/report.c")
    target_sources(${_target} PRIVATE $<TARGET_OBJECTS:tl_${_format}_native> $<TARGET_OBJECTS:tl_engine_native>
                                      $<TARGET_OBJECTS:tl_common_native>)
    target_link_libraries(${_target} PRIVATE tl_set_native bench_common)
    target_compile_definitions(${_target} PRIVATE ${_tl_app_definitions} ${_tl_reports}
                                                  BENCH_TINYLLAMA_COMMIT="${TINYLLAMA_COMMIT}")
    set_target_properties(${_target} PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF
                                                RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()

# llama.cpp (ADR-005, WP-3.2): the driver links libllama of a pinned llama.cpp tree given by path, without modifying it:
#
#   cmake -S drivers -B <build dir> -DLLAMACPP_SOURCE=<tree at the pin> [-DLLAMACPP_COMMIT=<hex>] [-DGGML_...=...]
#   cmake --build <build dir> --target llamacpp_driver llama-bench llama-simple
#
# The tree's CMakeLists.txt is added as a subdirectory, so libllama and ggml are compiled by llama.cpp's own CMake with
# the GGML_* options given on the command line (scripts/build-llamacpp.sh passes and records them). Static libraries:
# each program is one self-contained file that bench build can hash and move. llama-bench (the cross-check of ADR-005)
# and llama-simple (greedy text generation, used by tests/drivers for the greedy agreement check) come from the same
# configuration. llama.cpp's tests, server and unified app are not built.
#
# The TinyLlama.c section above sets CMAKE_C_FLAGS_RELEASE to "-O3" (no -DNDEBUG) before project(); that would change
# how ggml's C sources are compiled. scripts/build-llamacpp.sh therefore passes CMake's own Release default
# (-DCMAKE_C_FLAGS_RELEASE="-O3 -DNDEBUG", what a standalone llama.cpp build uses), and a build tree configures one
# engine only.
set(LLAMACPP_SOURCE "" CACHE PATH "llama.cpp source tree at the pinned commit (read only)")
set(LLAMACPP_COMMIT "" CACHE STRING "Commit of LLAMACPP_SOURCE, embedded in the driver (empty = unknown)")

if(LLAMACPP_SOURCE)
  if(TINYLLAMA_SOURCE)
    message(FATAL_ERROR "configure llama.cpp and TinyLlama.c in separate build trees (their Release C flags differ)")
  endif()
  if(NOT EXISTS "${LLAMACPP_SOURCE}/CMakeLists.txt" OR NOT EXISTS "${LLAMACPP_SOURCE}/include/llama.h"
     OR NOT EXISTS "${LLAMACPP_SOURCE}/ggml/include/ggml-cpu.h")
    message(FATAL_ERROR "LLAMACPP_SOURCE=${LLAMACPP_SOURCE} is not a llama.cpp tree")
  endif()
  enable_language(CXX)
  # Static libraries, and only what the three programs need (llama.cpp@2924a0e:CMakeLists.txt:79,129-139,145).
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "llama.cpp and ggml as static libraries" FORCE)
  set(LLAMA_BUILD_COMMON ON CACHE BOOL "llama.cpp common library (llama-bench)" FORCE)
  set(LLAMA_BUILD_TOOLS ON CACHE BOOL "llama.cpp tools (llama-bench)" FORCE)
  set(LLAMA_BUILD_EXAMPLES ON CACHE BOOL "llama.cpp examples (llama-simple)" FORCE)
  set(LLAMA_BUILD_TESTS OFF CACHE BOOL "llama.cpp tests" FORCE)
  set(LLAMA_BUILD_SERVER OFF CACHE BOOL "llama.cpp server" FORCE)
  set(LLAMA_BUILD_APP OFF CACHE BOOL "llama.cpp unified binary" FORCE)
  set(LLAMA_OPENSSL OFF CACHE BOOL "llama.cpp HTTPS (model downloads; never used here)" FORCE)
  # llama.cpp's build info (llama-bench prints it) comes from `git rev-parse` in the source tree
  # (llama.cpp@2924a0e:cmake/build-info.cmake); an exported tree has no git, so the known commit is passed instead.
  if(LLAMACPP_COMMIT AND NOT DEFINED LLAMA_BUILD_COMMIT)
    set(LLAMA_BUILD_COMMIT "${LLAMACPP_COMMIT}")
  endif()
  add_subdirectory("${LLAMACPP_SOURCE}" llama.cpp)

  foreach(_target llama ggml ggml-cpu llama-bench llama-simple)
    if(NOT TARGET ${_target})
      message(FATAL_ERROR "llama.cpp at ${LLAMACPP_SOURCE} has no target ${_target}: the driver build follows the "
                          "pinned CMakeLists.txt (ADR-005) and needs an update for this tree")
    endif()
  endforeach()

  add_executable(llamacpp_driver llamacpp_driver.cpp)
  target_link_libraries(llamacpp_driver PRIVATE llama ggml bench_common)
  target_compile_features(llamacpp_driver PRIVATE cxx_std_17)
  target_compile_options(llamacpp_driver PRIVATE -Wall -Wextra)
  target_compile_definitions(llamacpp_driver PRIVATE BENCH_LLAMACPP_COMMIT="${LLAMACPP_COMMIT}")
  set_target_properties(llamacpp_driver PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  # What CMake resolved, for build-facts.json (scripts/build-llamacpp.sh): compilers and the ggml options in effect.
  set(_lc_json "{\n  \"c_compiler_id\": \"${CMAKE_C_COMPILER_ID}\",\n")
  string(APPEND _lc_json "  \"c_compiler_version\": \"${CMAKE_C_COMPILER_VERSION}\",\n")
  string(APPEND _lc_json "  \"cxx_compiler\": \"${CMAKE_CXX_COMPILER}\",\n")
  string(APPEND _lc_json "  \"cxx_compiler_id\": \"${CMAKE_CXX_COMPILER_ID}\",\n")
  string(APPEND _lc_json "  \"cxx_compiler_version\": \"${CMAKE_CXX_COMPILER_VERSION}\",\n")
  string(APPEND _lc_json "  \"system_processor\": \"${CMAKE_SYSTEM_PROCESSOR}\",\n  \"options\": {")
  set(_lc_first TRUE)
  foreach(_option BUILD_SHARED_LIBS GGML_NATIVE GGML_OPENMP GGML_BACKEND_DL GGML_CPU_ALL_VARIANTS GGML_CPU_REPACK
                  GGML_LLAMAFILE GGML_METAL GGML_BLAS GGML_ACCELERATE GGML_CUDA GGML_VULKAN GGML_AVX512 GGML_AVX512_VNNI
                  GGML_AVX512_BF16 GGML_AMX_TILE GGML_AMX_INT8 GGML_AMX_BF16 GGML_LTO GGML_CCACHE LLAMA_BUILD_COMMIT)
    if(NOT _lc_first)
      string(APPEND _lc_json ",")
    endif()
    if(DEFINED ${_option})
      string(APPEND _lc_json "\n    \"${_option}\": \"${${_option}}\"")
    else()
      string(APPEND _lc_json "\n    \"${_option}\": null")
    endif()
    set(_lc_first FALSE)
  endforeach()
  string(APPEND _lc_json "\n  }\n}\n")
  file(WRITE "${CMAKE_BINARY_DIR}/llamacpp-config.json" "${_lc_json}")
endif()
