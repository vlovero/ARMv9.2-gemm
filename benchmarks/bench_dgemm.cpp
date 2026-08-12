#include <benchmark/benchmark.h>
#include <cmath>
#include <vector>

extern "C" {
    // Fortran BLAS signature
    void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const double *alpha, const double *a, const int *lda, const double *b, const int *ldb, const double *beta, double *c, const int *ldc);
}

static void BM_DGEMM(benchmark::State &state)
{
    int N[1] = { (int)state.range(0) };
    double alpha[1] = { 1.1 }, beta[1] = { 1.2 };

    std::vector<double> A(N[0] * N[0], 1.0);
    std::vector<double> B(N[0] * N[0], 1.0);
    std::vector<double> C(N[0] * N[0], 1.0);

    for (auto _ : state) {
        dgemm_("N", "N", N, N, N, alpha, A.data(), N, B.data(), N, beta, C.data(), N);
    }

    state.SetComplexityN(state.range(0));
    state.counters["FLOPs"] = benchmark::Counter(state.iterations() * 2.0 * std::pow(*N, 3), benchmark::Counter::kIsRate);
}

BENCHMARK(BM_DGEMM)->RangeMultiplier(2)->Range(32, 1024)->Complexity()->MinTime(2.0)->Unit(benchmark::kMillisecond);
BENCHMARK_MAIN();
