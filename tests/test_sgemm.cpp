#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

extern "C" {
    void sgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const float *alpha, const float *a, const int *lda, const float *b, const int *ldb, const float *beta, float *c, const int *ldc);
}

int tests_run = 0;
int tests_failed = 0;

void check_close(const int n, const int m, const float *Cres, const float *Cans, const int ldc)
{
    int i, j;
    volatile float err, tol, scale, val;

    err = 0.0;
    scale = 0.0;
    tol = std::numeric_limits<float>::epsilon();

    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            val = Cans[j + i * ldc] * Cans[j + i * ldc];
            scale += val * val;
            val = std::abs(Cans[j + i * ldc] - Cres[j + i * ldc]);
            err = std::max(err, val);
        }
    }
    err = 0.5 * err / std::sqrt(scale);

    if (tol < err) {
        tests_failed++;
        printf(" error : %.3e tolerance : %.3e\n FAILED\n", err, tol);
    }
    else {
        puts(" PASSED");
    }

    tests_run++;
}

void naive_sgemm(char transa, char transb, int m, int n, int k, float alpha, const std::vector<float> &a, int lda, const std::vector<float> &b, int ldb, float beta, std::vector<float> &c, int ldc)
{
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            float sum = 0.0f;
            for (int l = 0; l < k; ++l) {
                float a_val = (transa == 'N' || transa == 'n') ? a[l * lda + i] : a[i * lda + l];
                float b_val = (transb == 'N' || transb == 'n') ? b[j * ldb + l] : b[l * ldb + j];
                sum += a_val * b_val;
            }
            c[j * ldc + i] = alpha * sum + beta * c[j * ldc + i];
        }
    }
}

void run_test(int m, int n, int k)
{
    std::vector<char> trans_opts = { 'N', 'T' };
    for (char ta : trans_opts) {
        for (char tb : trans_opts) {
            int rowsA = (ta == 'N') ? m : k;
            int colsA = (ta == 'N') ? k : m;
            int rowsB = (tb == 'N') ? k : n;
            int colsB = (tb == 'N') ? n : k;

            int lda = std::max(1, rowsA);
            int ldb = std::max(1, rowsB);
            int ldc = std::max(1, m);

            std::vector<float> a(lda * colsA), b(ldb * colsB), c(ldc * n), c_ref(ldc * n);
            srand(m * n + k);
            for (auto &v : a) {
                v = 1.0; // (float)rand() / RAND_MAX;
            }
            for (auto &v : b) {
                v = 1.0; // (float)rand() / RAND_MAX;
            }
            for (auto &v : c) {
                v = 1.0; // (float)rand() / RAND_MAX;
            }
            c_ref = c;

            float alpha = 1.5f, beta = 0.5f;
            printf("Testing sgemm M=%4d N=%4d K=%4d TransA=%c TransB=%c ... ", m, n, k, ta, tb);

            sgemm_(&ta, &tb, &m, &n, &k, &alpha, a.data(), &lda, b.data(), &ldb, &beta, c.data(), &ldc);
            naive_sgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc);
            check_close(m, n, c.data(), c_ref.data(), ldc);
        }
    }
}

int main()
{
    printf("--- Running SGEMM Tests ---\n");
    // run_test(1, 1, 1);
    run_test(3, 4, 5);
    run_test(16, 16, 16);
    run_test(32, 64, 48);
    run_test(100, 50, 75);
    run_test(2100, 2100, 2100);

    if (tests_failed == 0) {
        printf("\nAll SGEMM tests passed! (%d checks)\n", tests_run);
        return 0;
    }
    else {
        printf("\n%d SGEMM checks failed!\n", tests_failed);
        return 1;
    }
}