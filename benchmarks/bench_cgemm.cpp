#include <benchmark/benchmark.h>
#include <cmath>
#include <complex>
#include <vector>

extern "C" {
    // Fortran BLAS signature
    void cgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const std::complex<float> *alpha, const std::complex<float> *a, const int *lda, const std::complex<float> *b, const int *ldb, const std::complex<float> *beta, std::complex<float> *c, const int *ldc);
}

static void BM_CGEMM(benchmark::State &state)
{
    int N[1] = { (int)state.range(0) };
    std::complex<float> alpha[1] = { 1.1f };
    std::complex<float> beta[1] = { 1.2f };

    std::vector<std::complex<float>> A(N[0] * N[0], 1.0f);
    std::vector<std::complex<float>> B(N[0] * N[0], 1.0f);
    std::vector<std::complex<float>> C(N[0] * N[0], 1.0f);

    for (auto _ : state) {
        cgemm_("N", "N", N, N, N, alpha, A.data(), N, B.data(), N, beta, C.data(), N);
    }

    state.SetComplexityN(state.range(0));
    // Complex GEMM takes 8 real FLOPs per multiply-add (4 mults + 4 adds)
    state.counters["FLOPs"] = benchmark::Counter(state.iterations() * 8.0 * std::pow(*N, 3), benchmark::Counter::kIsRate);
}

BENCHMARK(BM_CGEMM)->RangeMultiplier(2)->Range(32, 1024)->Complexity()->MinTime(2.0)->Unit(benchmark::kMillisecond);
BENCHMARK_MAIN();
