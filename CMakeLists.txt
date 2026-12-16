cmake_minimum_required(VERSION 3.16)
project(zerop_kernels LANGUAGES CXX)

include(CheckCXXSourceCompiles)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
set(ZEROP_ARCH "broadwell" CACHE STRING
    "Value for -march/-mtune. 'broadwell' (default, AVX2+FMA+F16C, matches the paper binaries) or 'native'.")
option(ZEROP_STATIC "Link fully static binaries (as used for the paper's portable *_bdw builds)" OFF)
option(ZEROP_WITH_TMALIGN
       "Compile the legacy --rescore3d-legacy TM-align score (CPU: Foldseek lib/tmalign, GPL-3.0, needs FOLDSEEK_SRC_DIR; GPU: TM-align-derived search). --rescore3d is pure MIT and always built" OFF)
option(ZEROP_ENABLE_VNNI256
       "Compile runtime-dispatched 256-bit AVX-512 VNNI kernel in sw_fast_0p_mmap on x86_64" ON)
option(ZEROP_WITH_CUDA
       "Build standalone CUDA GPU search engine sw_fast_0p_gpu (requires CUDA Toolkit and cuBLAS)" OFF)
set(FOLDSEEK_SRC_DIR "" CACHE PATH "Path to a Foldseek source checkout (needed only with ZEROP_WITH_TMALIGN=ON)")

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# Binaries go to <repo>/bin unless the caller overrides it.
if(NOT CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/bin")
endif()

find_package(OpenMP REQUIRED COMPONENTS CXX)

set(ZEROP_CXX_FLAGS -O3 -DNDEBUG -fsigned-char
    -march=${ZEROP_ARCH} -mtune=${ZEROP_ARCH} -mavx2 -mfma -mf16c
    -include cstdint)

# ---------------------------------------------------------------------------
# Stage-3 3D rescoring
#   --rescore3d        sw * sqrt(TM_ms * lrLDDT): pure MIT (cpp/zerop_tm.h), always built.
#   --rescore3d-legacy paper-v1 Foldseek TM-align * all-pair LDDT: needs the optional,
#                      GPL-3.0 Foldseek lib/tmalign + MMseqs2 simd headers below.
# ---------------------------------------------------------------------------
if(ZEROP_WITH_TMALIGN)
  if(NOT FOLDSEEK_SRC_DIR OR NOT EXISTS "${FOLDSEEK_SRC_DIR}/lib/tmalign/TMalign.cpp")
    message(FATAL_ERROR
      "ZEROP_WITH_TMALIGN=ON needs -DFOLDSEEK_SRC_DIR=<foldseek checkout> containing lib/tmalign/TMalign.cpp")
  endif()
  add_library(zerop_tmalign STATIC
    ${FOLDSEEK_SRC_DIR}/lib/tmalign/TMalign.cpp
    ${FOLDSEEK_SRC_DIR}/lib/tmalign/affineneedlemanwunsch.cpp)
  target_include_directories(zerop_tmalign PUBLIC
    ${FOLDSEEK_SRC_DIR}/lib
    ${FOLDSEEK_SRC_DIR}/lib/tmalign
    ${FOLDSEEK_SRC_DIR}/lib/mmseqs/lib/simd
    ${FOLDSEEK_SRC_DIR}/lib/mmseqs/lib/simde)
  # Same flags as Foldseek's own tmalign target (no automatic FMA contraction).
  target_compile_options(zerop_tmalign PRIVATE ${ZEROP_CXX_FLAGS} -w -ffp-contract=off)
  target_compile_definitions(zerop_tmalign PUBLIC ZEROP_WITH_TMALIGN=1)
  message(STATUS "zerop: TM-align ON (Foldseek at ${FOLDSEEK_SRC_DIR}): --rescore3d (MIT TM_ms + lrLDDT) "
                 "and --rescore3d-legacy (Foldseek TM-align + LDDT); binaries are GPL-3.0 combined works")
else()
  message(STATUS "zerop: TM-align OFF: pure-MIT build with built-in --rescore3d (TM_ms + lrLDDT); "
                 "--rescore3d-legacy disabled; binaries are MIT")
endif()


# Probe the compiler (not the host CPU) for AVX-512VL+VNNI target-attribute support.
# The runtime kernel remains optional and is selected only after __builtin_cpu_supports succeeds.
if(ZEROP_ENABLE_VNNI256 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
  set(CMAKE_REQUIRED_FLAGS "-O2")
  check_cxx_source_compiles([[#include <immintrin.h>
__attribute__((target("avx512f,avx512vl,avx512vnni,prefer-vector-width=256")))
static int probe_vnni256(unsigned x) {
    __m256i v = _mm256_set1_epi32((int)x);
    __m256i acc = _mm256_setzero_si256();
    acc = _mm256_dpbusd_epi32(acc, v, v);
    return _mm256_extract_epi32(acc, 0)
         + ((__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl")
             && __builtin_cpu_supports("avx512vnni")) ? 0 : 0);
}
int main() { return probe_vnni256(1); }
]] ZEROP_COMPILER_SUPPORTS_VNNI256)
  unset(CMAKE_REQUIRED_FLAGS)
  if(ZEROP_COMPILER_SUPPORTS_VNNI256)
    message(STATUS "zerop: runtime-dispatched VNNI-256 kernel compiler support: yes")
  else()
    message(STATUS "zerop: runtime-dispatched VNNI-256 kernel compiler support: no")
  endif()
endif()

# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
set(ZEROP_KERNELS
  sw_fast_0p_mmap      # primary engine: createdb, builddiag and mmap search
  sw_fast_0p           # in-memory engine (speed benchmarks)
  sw_gotoh_t548_aln    # reference fp32 Gotoh SW with --dump-aln
  sw_gotoh_mm_aln      # multimer chain-vs-chain SW with alignment dump
  sw_gotoh_iter2       # multi-domain SW (iterative second-domain pass)
)

foreach(k ${ZEROP_KERNELS})
  add_executable(${k} cpp/${k}.cpp)
  target_include_directories(${k} PRIVATE ${CMAKE_SOURCE_DIR}/cpp)
  target_compile_options(${k} PRIVATE ${ZEROP_CXX_FLAGS})
  target_link_libraries(${k} PRIVATE OpenMP::OpenMP_CXX)
  if(ZEROP_WITH_TMALIGN)
    target_link_libraries(${k} PRIVATE zerop_tmalign)
  endif()
  if(ZEROP_STATIC)
    target_link_options(${k} PRIVATE -static -static-libgcc -static-libstdc++)
  endif()
endforeach()

if(ZEROP_ENABLE_VNNI256 AND ZEROP_COMPILER_SUPPORTS_VNNI256)
  target_compile_definitions(sw_fast_0p_mmap PRIVATE ZEROP_ENABLE_VNNI256=1)
endif()

# Complex-level LDDT rescoring (no TM-align). Same ISA flags as the kernels: FMA contraction
# changes the last digits, and the paper binary was built with them.
add_executable(cplx_lddt_rescore cpp/cplx_lddt_rescore.cpp)
target_compile_options(cplx_lddt_rescore PRIVATE ${ZEROP_CXX_FLAGS})
target_link_libraries(cplx_lddt_rescore PRIVATE OpenMP::OpenMP_CXX)
if(ZEROP_STATIC)
  target_link_options(cplx_lddt_rescore PRIVATE -static -static-libgcc -static-libstdc++)
endif()

install(TARGETS ${ZEROP_KERNELS} cplx_lddt_rescore RUNTIME DESTINATION bin)

include(CTest)
if(BUILD_TESTING)
  add_executable(feat55_parity tests/feat55_parity.cpp)
  target_include_directories(feat55_parity PRIVATE ${CMAKE_SOURCE_DIR}/cpp)
  target_compile_options(feat55_parity PRIVATE ${ZEROP_CXX_FLAGS} -ffp-contract=off)
  target_link_libraries(feat55_parity PRIVATE OpenMP::OpenMP_CXX)
  set_target_properties(feat55_parity PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}")
  add_test(NAME sw_mmap_self_test COMMAND sw_fast_0p_mmap --self-test)
  if(EXISTS "${CMAKE_SOURCE_DIR}/webapp/data_docker/scope_target_0p.meta")
    add_test(NAME feat55_parity
             COMMAND feat55_parity "${CMAKE_SOURCE_DIR}/webapp/data_docker/scope_target_0p" 10 500)
    set_tests_properties(feat55_parity PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
  endif()
endif()

# ---------------------------------------------------------------------------
# Optional CUDA GPU search engine (sw_fast_0p_gpu)
# ---------------------------------------------------------------------------
if(ZEROP_WITH_CUDA)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_executable(sw_fast_0p_gpu cpp/sw_fast_0p_gpu.cu)
  target_include_directories(sw_fast_0p_gpu PRIVATE ${CMAKE_SOURCE_DIR}/cpp)
  set_target_properties(sw_fast_0p_gpu PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
  )
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set_target_properties(sw_fast_0p_gpu PROPERTIES CUDA_ARCHITECTURES "75;86;90")
  endif()
  target_link_libraries(sw_fast_0p_gpu PRIVATE CUDA::cublas CUDA::cudart)
  # The GPU legacy TM-align search (--rescore3d-legacy) is compiled only in the opt-in
  # TM-align build; default MIT GPU builds reject --rescore3d-legacy.
  if(ZEROP_WITH_TMALIGN)
    target_compile_definitions(sw_fast_0p_gpu PRIVATE ZEROP_WITH_TMALIGN=1)
  endif()
  install(TARGETS sw_fast_0p_gpu RUNTIME DESTINATION bin)
endif()
