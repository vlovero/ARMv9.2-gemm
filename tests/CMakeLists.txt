# tests/CMakeLists.txt

function(sme_gemm_add_test name)
    add_executable(${name} ${ARGN})
    target_link_libraries(${name} PRIVATE sme_gemm)
    
    target_compile_options(${name} PRIVATE
        -march=armv9.2-a+sme+sme-f64f64+nosve
    )

    # Install into <prefix>/bin
    install(TARGETS ${name} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})

    # Register with ctest
    add_test(NAME ${name} COMMAND ${name})
endfunction()


sme_gemm_add_test(test_dgemm test_dgemm.cpp)
sme_gemm_add_test(test_sgemm test_sgemm.cpp)
sme_gemm_add_test(test_cgemm test_cgemm.cpp)
sme_gemm_add_test(test_zgemm test_zgemm.cpp)