cmake_minimum_required(VERSION 3.25)
project(kascade LANGUAGES CXX)
option(KASCADE_BUILD_BENCHMARKS "Build benchmarks" ${PROJECT_IS_TOP_LEVEL})
option(KASCADE_ENABLE_FORMAT_CMAKE "Enable Format.cmake and fetch it" OFF)
option(KASCADE_BUILD_TESTS "Build tests" OFF)

find_package(MPI REQUIRED)

include(FetchContent)
if(PROJECT_IS_TOP_LEVEL)
  if (KASCADE_ENABLE_FORMAT_CMAKE)
    FetchContent_Declare(
      Format.cmake
      GIT_REPOSITORY https://github.com/TheLartians/Format.cmake
      GIT_TAG v1.8.3)
    FetchContent_MakeAvailable(Format.cmake)
  endif()
endif()

add_library(${CMAKE_PROJECT_NAME}_cxx_flags INTERFACE)
if(KASCADE_CXX_FLAGS)
  target_compile_options(${CMAKE_PROJECT_NAME}_cxx_flags
                         INTERFACE ${KASCADE_CXX_FLAGS})
endif()

FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt
  GIT_TAG 11.0.2
  GIT_SHALLOW ON
  SYSTEM FIND_PACKAGE_ARGS 11.0)
set(SPDLOG_FMT_EXTERNAL_HO ON)
FetchContent_Declare(
  spdlog
  GIT_REPOSITORY https://github.com/gabime/spdlog
  GIT_TAG v1.16.0
  GIT_SHALLOW ON
  SYSTEM)
FetchContent_MakeAvailable(fmt spdlog)

FetchContent_Declare(
  kassert
  GIT_REPOSITORY https://github.com/kamping-site/kassert
  GIT_TAG v1.0.0
  SYSTEM EXCLUDE_FROM_ALL)

set (KAMPING_ENABLE_SERIALIZATION OFF)
set (KAMPING_ENABLE_REFLECTION OFF)
FetchContent_Declare(
  kamping
  GIT_REPOSITORY https://github.com/kamping-site/kamping
  GIT_TAG v0.3.1
  GIT_SHALLOW ON
  SYSTEM EXCLUDE_FROM_ALL)

set(ABSL_PROPAGATE_CXX_STD ON)
FetchContent_Declare(
  absl
  GIT_REPOSITORY https://github.com/abseil/abseil-cpp
  GIT_TAG 20250814.0
  GIT_SHALLOW ON
  PATCH_COMMAND
    patch -p1 --forward <
    ${PROJECT_SOURCE_DIR}/cmake/patches/macos_no_define_xopen_source.patch ||
    true EXCLUDE_FROM_ALL SYSTEM)

set(KAGEN_BUILD_APPS OFF)
set(KAGEN_BUILD_EXAMPLES OFF)
set(KAGEN_USE_CGAL OFF)
set(KAGEN_USE_SPARSEHASH OFF)
set(KAGEN_USE_XXHASH ON)
FetchContent_Declare(
  kagen
  GIT_REPOSITORY https://github.com/KarlsruheGraphGeneration/KaGen
  GIT_TAG kascade-partial-path-permutation-v1.0
  GIT_SHALLOW ON
  EXCLUDE_FROM_ALL SYSTEM)

FetchContent_MakeAvailable(kamping kassert kagen absl)
add_subdirectory(lib)

if(KASCADE_BUILD_BENCHMARKS)
  add_subdirectory(bench)
endif()

if(KASCADE_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

FetchContent_Declare(
  kaval
  GIT_REPOSITORY https://github.com/niklas-uhl/kaval.git
  GIT_TAG feat/horeka2
  SOURCE_DIR ${CMAKE_CURRENT_LIST_DIR}/kaval)
FetchContent_MakeAvailable(kaval)

FetchContent_Declare(
  BriefKAsten
  GIT_REPOSITORY https://github.com/niklas-uhl/BriefKAsten
  # Pinned to a commit so "which briefkasten" is reproducible; bump deliberately.
  # GIT_SHALLOW omitted: a shallow clone cannot resolve an arbitrary commit.
  GIT_TAG 70c65e5a1292066830994990fba9a57b4a52e3e3 # v0.5.0 + PR #45 (drain polls before snapshot) + PR #46 (Config::complete_all_sends) + PR #47 (Config::credit_unit)
  SYSTEM)
FetchContent_MakeAvailable(BriefKAsten)
