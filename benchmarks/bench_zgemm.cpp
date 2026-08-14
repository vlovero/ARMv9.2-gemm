#include <benchmark/benchmark.h>
#include <cmath>
#include <complex>
#include <vector>

extern "C" {
    // Fortran BLAS signature
    void zgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const std::complex<double> *alpha, const std::complex<double> *a, const int *lda, const std::complex<double> *b, const int *ldb, const std::complex<double> *beta, std::complex<double> *c, const int *ldc);
}

template <char _TA, char _TB>
static void BM_ZGEMM(benchmark::State &state)
{
    const char TA[1] = { _TA };
    const char TB[1] = { _TB };
    int N[1] = { (int)state.range(0) };
    std::complex<double> alpha[1] = { 1.1 }, beta[1] = { 1.2 };

    std::vector<std::complex<double>> A(N[0] * N[0], 1.0);
    std::vector<std::complex<double>> B(N[0] * N[0], 1.0);
    std::vector<std::complex<double>> C(N[0] * N[0], 1.0);

    for (auto _ : state) {
        zgemm_(TA, TB, N, N, N, alpha, A.data(), N, B.data(), N, beta, C.data(), N);
    }

    state.SetComplexityN(state.range(0));
    state.counters["FLOPs"] = benchmark::Counter(state.iterations() * 8.0 * std::pow(*N, 3), benchmark::Counter::kIsRate);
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

BENCHMARK(BM_ZGEMM<N, N>)->Apply(apply_args);
BENCHMARK(BM_ZGEMM<N, T>)->Apply(apply_args);
BENCHMARK(BM_ZGEMM<T, N>)->Apply(apply_args);
BENCHMARK(BM_ZGEMM<T, T>)->Apply(apply_args);
BENCHMARK(BM_ZGEMM<N, C>)->Apply(apply_args);
BENCHMARK(BM_ZGEMM<C, N>)->Apply(apply_args);
BENCHMARK(BM_ZGEMM<C, C>)->Apply(apply_args);
BENCHMARK_MAIN();
