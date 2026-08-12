#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

extern "C" {
    void dgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const double *alpha, const double *a, const int *lda, const double *b, const int *ldb, const double *beta, double *c, const int *ldc);
}

int tests_run = 0;
int tests_failed = 0;

void check_close(const int n, const int m, const double *Cres, const double *Cans, const int ldc)
{
    int i, j;
    double err, tol, scale, val;

    err = 0.0;
    scale = 0.0;
    tol = std::numeric_limits<double>::epsilon();

    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            val = Cans[j + i * ldc] * Cans[j + i * ldc];
            scale += val * val;
            err = std::max(err, std::abs(Cans[j + i * ldc] - Cres[j + i * ldc]));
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

void naive_dgemm(char transa, char transb, int m, int n, int k, double alpha, const std::vector<double> &a, int lda, const std::vector<double> &b, int ldb, double beta, std::vector<double> &c, int ldc)
{
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            double sum = 0.0;
            for (int l = 0; l < k; ++l) {
                double a_val = (transa == 'N' || transa == 'n') ? a[l * lda + i] : a[i * lda + l];
                double b_val = (transb == 'N' || transb == 'n') ? b[j * ldb + l] : b[l * ldb + j];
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

            std::vector<double> a(lda * colsA), b(ldb * colsB), c(ldc * n), c_ref(ldc * n);

            srand(m * n + k);
            for (auto &v : a) {
                v = 1.0; // (double)rand() / RAND_MAX;
            }
            for (auto &v : b) {
                v = 1.0; // (double)rand() / RAND_MAX;
            }
            for (auto &v : c) {
                v = 1.0; // (double)rand() / RAND_MAX;
            }
            c_ref = c;

            double alpha = 1.0, beta = 0.0;

            printf("Testing dgemm M=%4d N=%4d K=%4d TransA=%c TransB=%c ... ", m, n, k, ta, tb);

            dgemm_(&ta, &tb, &m, &n, &k, &alpha, a.data(), &lda, b.data(), &ldb, &beta, c.data(), &ldc);
            naive_dgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc);

            check_close(m, n, c.data(), c_ref.data(), ldc);
        }
    }
}

int main()
{
    printf("--- Running DGEMM Tests ---\n");

    run_test(1, 1, 1);
    run_test(3, 4, 5);
    run_test(16, 16, 16);
    run_test(17, 17, 17);
    run_test(32, 64, 48);
    run_test(100, 50, 75);
    run_test(1100, 1100, 1100);

    if (tests_failed == 0) {
        printf("\nAll DGEMM tests passed! (%d checks)\n", tests_run);
        return 0;
    }
    else {
        printf("\n%d DGEMM checks failed!\n", tests_failed);
        return 1;
    }
}