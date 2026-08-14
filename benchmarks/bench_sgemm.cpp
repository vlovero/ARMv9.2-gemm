#include <benchmark/benchmark.h>
#include <vector>

extern "C" {
    // Fortran BLAS signature
    void sgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const float *alpha, const float *a, const int *lda, const float *b, const int *ldb, const float *beta, float *c, const int *ldc);
}

template <char _TA, char _TB>
static void BM_SGEMM(benchmark::State &state)
{
    const char TA[1] = { _TA };
    const char TB[1] = { _TB };
    int N[1] = { (int)state.range(0) };
    float alpha[1] = { 1.1f }, beta[1] = { 1.2f };

    std::vector<float> A(N[0] * N[0], 1.0f);
    std::vector<float> B(N[0] * N[0], 1.0f);
    std::vector<float> C(N[0] * N[0], 1.0f);

    for (auto _ : state) {
        sgemm_(TA, TB, N, N, N, alpha, A.data(), N, B.data(), N, beta, C.data(), N);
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

BENCHMARK(BM_SGEMM<N, N>)->Apply(apply_args);
BENCHMARK(BM_SGEMM<N, T>)->Apply(apply_args);
BENCHMARK(BM_SGEMM<T, N>)->Apply(apply_args);
BENCHMARK(BM_SGEMM<T, T>)->Apply(apply_args);
BENCHMARK_MAIN();
