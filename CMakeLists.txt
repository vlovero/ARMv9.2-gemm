cmake_minimum_required(VERSION 3.15)
project(SME_GEMM LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_STANDARD 20)

if(APPLE)
    set(CMAKE_THREAD_LIBS_INIT "-lpthread")
    set(CMAKE_HAVE_THREADS_LIBRARY 1)
    set(CMAKE_USE_WIN32_THREADS_INIT 0)
    set(CMAKE_USE_PTHREADS_INIT 1)
    set(THREADS_PREFER_PTHREAD_FLAG ON)
endif()

# ------------------------------------------------------------------------------
# Project options
# ------------------------------------------------------------------------------
option(BUILD_SHARED_LIBS              "Build shared library instead of static"  OFF)
option(USE_OPENMP                     "Enable OpenMP parallelization"           OFF)
option(SME_GEMM_BUILD_BENCHMARKS      "Build benchmark executables"             OFF)
option(SME_GEMM_BUILD_TESTS           "Build test executables"                  OFF)
option(SME_GEMM_USE_EXTERNAL_BLAS     "Use find_package(BLAS) to link benchmarks against an external BLAS instead of sme_gemm" OFF)

# BLAS Configuration options
set(SME_GEMM_BLAS_VENDOR       "" CACHE STRING "Specify BLAS vendor to help find_package(BLAS) (e.g. OpenBLAS, Intel10_64lp)")
set(SME_GEMM_BLAS_LIBRARIES    "" CACHE STRING "Manually specify BLAS library path(s) to bypass find_package search")
set(SME_GEMM_BLAS_INCLUDE_DIRS "" CACHE PATH    "Manually specify BLAS include directories")

if(USE_OPENMP)
    find_package(OpenMP REQUIRED)
endif()

# ------------------------------------------------------------------------------
# Core library
# ------------------------------------------------------------------------------
add_library(sme_gemm
    src/cgemm.cpp
    src/dgemm.cpp
    src/sgemm.cpp
    src/zgemm.cpp
)

target_compile_options(sme_gemm PRIVATE
    -march=armv9.2-a+sme+sme-f64f64+nosve
)

if(USE_OPENMP)
    target_link_libraries(sme_gemm PRIVATE OpenMP::OpenMP_CXX)
    target_compile_options(sme_gemm PRIVATE ${OpenMP_CXX_FLAGS})
endif()

set_target_properties(sme_gemm PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# ------------------------------------------------------------------------------
# Google Benchmark
# ------------------------------------------------------------------------------
if(SME_GEMM_BUILD_BENCHMARKS)
    find_package(benchmark REQUIRED)

    if(NOT SME_GEMM_USE_EXTERNAL_BLAS)
        # Fallback: Use sme_gemm as the BLAS library
        set(BLAS_LIBRARIES "sme_gemm" CACHE STRING "BLAS libraries" FORCE)
        set(BLAS_FOUND TRUE CACHE BOOL "BLAS found" FORCE)
        set(BLAS_blas_WORKS TRUE CACHE INTERNAL "BLAS works" FORCE)
    elseif(SME_GEMM_BLAS_LIBRARIES)
        # Manual path: Inject the user-provided library path and bypass search
        set(BLAS_LIBRARIES "${SME_GEMM_BLAS_LIBRARIES}" CACHE STRING "BLAS libraries" FORCE)
        set(BLAS_FOUND TRUE CACHE BOOL "BLAS found" FORCE)
        set(BLAS_blas_WORKS TRUE CACHE INTERNAL "BLAS works" FORCE)
    else()
        # Vendor search: Pass our vendor option to FindBLAS.cmake's expected variable
        if(SME_GEMM_BLAS_VENDOR)
            set(BLA_VENDOR "${SME_GEMM_BLAS_VENDOR}" CACHE STRING "BLAS vendor" FORCE)
        endif()
    endif()

    # Use find_package for BLAS. It will either search the system (using BLA_VENDOR), 
    # use the manual path, or use the sme_gemm target we injected above.
    find_package(BLAS REQUIRED)

    # Ensure the modern BLAS::BLAS target exists
    if(NOT TARGET BLAS::BLAS)
        add_library(BLAS::BLAS INTERFACE IMPORTED)
        set_target_properties(BLAS::BLAS PROPERTIES 
            INTERFACE_LINK_LIBRARIES "${BLAS_LIBRARIES}"
        )
        if(SME_GEMM_BLAS_INCLUDE_DIRS)
            set_target_properties(BLAS::BLAS PROPERTIES 
                INTERFACE_INCLUDE_DIRECTORIES "${SME_GEMM_BLAS_INCLUDE_DIRS}"
            )
        endif()
    endif()

    add_subdirectory(benchmarks)
endif()

# ------------------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------------------
if(SME_GEMM_BUILD_TESTS)
    enable_testing()
    add_subdirectory(tests)
endif()

# ------------------------------------------------------------------------------
# Installation
# ------------------------------------------------------------------------------
include(GNUInstallDirs)

install(TARGETS sme_gemm
    EXPORT sme_gemmTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT sme_gemmTargets
    FILE sme_gemmTargets.cmake
    NAMESPACE sme_gemm::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sme_gemm
)
