#include <benchmark/benchmark.h>
#include <cmath>
#include <complex>
#include <vector>

extern "C" {
    // Fortran BLAS signature
    void cgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const std::complex<float> *alpha, const std::complex<float> *a, const int *lda, const std::complex<float> *b, const int *ldb, const std::complex<float> *beta, std::complex<float> *c, const int *ldc);
}

template <char _TA, char _TB>
static void BM_CGEMM(benchmark::State &state)
{
    const char TA[1] = { _TA };
    const char TB[1] = { _TB };
    int N[1] = { (int)state.range(0) };
    std::complex<float> alpha[1] = { 1.1f }, beta[1] = { 1.2f };

    std::vector<std::complex<float>> A(N[0] * N[0], 1.0);
    std::vector<std::complex<float>> B(N[0] * N[0], 1.0);
    std::vector<std::complex<float>> C(N[0] * N[0], 1.0);

    for (auto _ : state) {
        cgemm_(TA, TB, N, N, N, alpha, A.data(), N, B.data(), N, beta, C.data(), N);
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

BENCHMARK(BM_CGEMM<N, N>)->Apply(apply_args);
BENCHMARK(BM_CGEMM<N, T>)->Apply(apply_args);
BENCHMARK(BM_CGEMM<T, N>)->Apply(apply_args);
BENCHMARK(BM_CGEMM<T, T>)->Apply(apply_args);
BENCHMARK(BM_CGEMM<N, C>)->Apply(apply_args);
BENCHMARK(BM_CGEMM<C, N>)->Apply(apply_args);
BENCHMARK(BM_CGEMM<C, C>)->Apply(apply_args);
BENCHMARK_MAIN();