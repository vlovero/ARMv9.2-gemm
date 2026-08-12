#include <benchmark/benchmark.h>
#include <cmath>
#include <vector>

extern "C" {
    // Fortran BLAS signature
    void sgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const float *alpha, const float *a, const int *lda, const float *b, const int *ldb, const float *beta, float *c, const int *ldc);
}

static void BM_SGEMM(benchmark::State &state)
{
    int N[1] = { (int)state.range(0) };
    float alpha[1] = { 1.1f }, beta[1] = { 1.2f };

    std::vector<float> A(N[0] * N[0], 1.0f);
    std::vector<float> B(N[0] * N[0], 1.0f);
    std::vector<float> C(N[0] * N[0], 1.0f);

    for (auto _ : state) {
        sgemm_("N", "N", N, N, N, alpha, A.data(), N, B.data(), N, beta, C.data(), N);
    }

    state.SetComplexityN(state.range(0));
    state.counters["FLOPs"] = benchmark::Counter(state.iterations() * 2.0 * std::pow(*N, 3), benchmark::Counter::kIsRate);
}

BENCHMARK(BM_SGEMM)->RangeMultiplier(2)->Range(32, 1024)->Complexity()->MinTime(2.0)->Unit(benchmark::kMillisecond);
BENCHMARK_MAIN();
