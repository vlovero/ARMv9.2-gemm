#include <benchmark/benchmark.h>
#include <vector>

extern "C" {
    // Fortran BLAS signature
    void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const double *alpha, const double *a, const int *lda, const double *b, const int *ldb, const double *beta, double *c, const int *ldc);
}

template <char _TA, char _TB>
static void BM_DGEMM(benchmark::State &state)
{
    const char TA[1] = { _TA };
    const char TB[1] = { _TB };
    int N[1] = { (int)state.range(0) };
    double alpha[1] = { 1.1 }, beta[1] = { 1.2 };

    std::vector<double> A(N[0] * N[0], 1.0);
    std::vector<double> B(N[0] * N[0], 1.0);
    std::vector<double> C(N[0] * N[0], 1.0);

    for (auto _ : state) {
        dgemm_(TA, TB, N, N, N, alpha, A.data(), N, B.data(), N, beta, C.data(), N);
    }

    state.SetComplexityN(state.range(0));
    state.counters["FLOPs"] = benchmark::Counter(state.iterations() * 2.0 * std::pow(*N, 3), benchmark::Counter::kIsRate);
}

static void apply_args(benchmark::internal::Benchmark *b)
{
    constexpr int sizes[] = { 32, 64, 128, 256, 512, 500, 707, 1000, 1414, 2000, 2828, 4000, 5657, 8000 };
    for (const auto size : sizes) {
        b->Args({ size });
    }
    b->MinTime(2.0);
    b->Unit(benchmark::kMillisecond);
}

#define N 'N'
#define T 'T'
#define C 'C'

BENCHMARK(BM_DGEMM<N, N>)->Apply(apply_args);
BENCHMARK(BM_DGEMM<N, T>)->Apply(apply_args);
BENCHMARK(BM_DGEMM<T, N>)->Apply(apply_args);
BENCHMARK(BM_DGEMM<T, T>)->Apply(apply_args);
BENCHMARK_MAIN();
