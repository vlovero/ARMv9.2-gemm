# Helper: register a benchmark executable.
function(sme_gemm_add_benchmark name)
    add_executable(${name} ${ARGN})
    
    # Link against the found BLAS (which will be sme_gemm if no external BLAS is specified)
    target_link_libraries(${name} PRIVATE
        BLAS::BLAS
        benchmark::benchmark
        benchmark::benchmark_main
    )
    
    target_compile_options(${name} PRIVATE
        -march=armv9.2-a+sme+sme-f64f64+nosve
    )

    # Install into <prefix>/bin
    install(TARGETS ${name} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endfunction()

# Benchmark targets
sme_gemm_add_benchmark(bench_dgemm bench_dgemm.cpp)
sme_gemm_add_benchmark(bench_sgemm bench_sgemm.cpp)
sme_gemm_add_benchmark(bench_cgemm bench_cgemm.cpp)
sme_gemm_add_benchmark(bench_zgemm bench_zgemm.cpp)