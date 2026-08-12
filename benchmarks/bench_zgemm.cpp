#include <benchmark/benchmark.h>
#include <cmath>
#include <complex>
#include <vector>

extern "C" {
    // Fortran BLAS signature
    void zgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const std::complex<double> *alpha, const std::complex<double> *a, const int *lda, const std::complex<double> *b, const int *ldb, const std::complex<double> *beta, std::complex<double> *c, const int *ldc);
}

static void BM_ZGEMM(benchmark::State &state)
{
    int N[1] = { (int)state.range(0) };
    std::complex<double> alpha[1] = { 1.1 };
    std::complex<double> beta[1] = { 1.2 };

    std::vector<std::complex<double>> A(N[0] * N[0], 1.0);
    std::vector<std::complex<double>> B(N[0] * N[0], 1.0);
    std::vector<std::complex<double>> C(N[0] * N[0], 1.0);

    for (auto _ : state) {
        zgemm_("N", "N", N, N, N, alpha, A.data(), N, B.data(), N, beta, C.data(), N);
    }

    state.SetComplexityN(state.range(0));
    // Complex GEMM takes 8 real FLOPs per multiply-add (4 mults + 4 adds)
    state.counters["FLOPs"] = benchmark::Counter(state.iterations() * 8.0 * std::pow(*N, 3), benchmark::Counter::kIsRate);
}

BENCHMARK(BM_ZGEMM)->RangeMultiplier(2)->Range(32, 1024)->Complexity()->MinTime(2.0)->Unit(benchmark::kMillisecond);
BENCHMARK_MAIN();
