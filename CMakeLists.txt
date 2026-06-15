cmake_minimum_required(VERSION 3.15)
project(SME_GEMM LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

option(BUILD_SHARED_LIBS "Build shared library instead of static" OFF)
option(USE_OPENMP "Enable OpenMP parallelization" OFF)

if(USE_OPENMP)
    find_package(OpenMP REQUIRED)
endif()

add_library(sme_gemm
    src/cgemm.cpp
    src/dgemm.cpp
    src/sgemm.cpp
    src/zgemm.cpp
)

target_compile_options(sme_gemm PRIVATE
    -march=armv9.2-a+sme+sme-f64f64+nosve
)

# OpenMP support
if(USE_OPENMP)
    target_link_libraries(sme_gemm PRIVATE OpenMP::OpenMP_CXX)
    target_compile_options(sme_gemm PRIVATE ${OpenMP_CXX_FLAGS})
endif()

# Position independent code (required for shared libraries)
set_target_properties(sme_gemm PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

# ------------------------------------------------------------------------------
# Installation (optional)
# ------------------------------------------------------------------------------
include(GNUInstallDirs)
install(TARGETS sme_gemm
    EXPORT sme_gemmTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# Export package configuration
install(EXPORT sme_gemmTargets
    FILE sme_gemmTargets.cmake
    NAMESPACE sme_gemm::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/sme_gemm
)

# ------------------------------------------------------------------------------
# export compile commands for IDE support
# ------------------------------------------------------------------------------
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
