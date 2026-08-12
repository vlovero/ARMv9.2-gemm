#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <valarray>
#include <vector>

using cf = std::complex<float>;

extern "C" {
    void cgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const cf *alpha, const cf *a, const int *lda, const cf *b, const int *ldb, const cf *beta, cf *c, const int *ldc);
}

int tests_run = 0;
int tests_failed = 0;

void check_close(const int n, const int m, const cf *Cres, const cf *Cans, const int ldc)
{
    int i, j;
    float err, tol, scale;

    err = 0.0;
    scale = 0.0;
    tol = std::numeric_limits<float>::epsilon();

    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            scale += std::norm(Cans[j + i * ldc]);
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

void naive_cgemm(char transa, char transb, int m, int n, int k, cf alpha, const std::vector<cf> &a, int lda, const std::vector<cf> &b, int ldb, cf beta, std::vector<cf> &c, int ldc)
{
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            cf sum = 0.0f;
            for (int l = 0; l < k; ++l) {
                cf a_val = (transa == 'N' || transa == 'n') ? a[l * lda + i] : (transa == 'T' || transa == 't') ? a[i * lda + l] : std::conj(a[i * lda + l]);
                cf b_val = (transb == 'N' || transb == 'n') ? b[j * ldb + l] : (transb == 'T' || transb == 't') ? b[l * ldb + j] : std::conj(b[l * ldb + j]);
                sum += a_val * b_val;
            }
            c[j * ldc + i] = alpha * sum + beta * c[j * ldc + i];
        }
    }
}

void run_test(int m, int n, int k)
{
    std::vector<char> trans_opts = { 'N', 'T', 'C' };
    for (char ta : trans_opts) {
        for (char tb : trans_opts) {
            int rowsA = (ta == 'N') ? m : k;
            int colsA = (ta == 'N') ? k : m;
            int rowsB = (tb == 'N') ? k : n;
            int colsB = (tb == 'N') ? n : k;

            int lda = std::max(1, rowsA);
            int ldb = std::max(1, rowsB);
            int ldc = std::max(1, m);

            std::vector<cf> a(lda * colsA), b(ldb * colsB), c(ldc * n), c_ref(ldc * n);
            srand(m * n + k);
            for (auto &v : a) {
                v = cf((float)rand() / RAND_MAX, (float)rand() / RAND_MAX);
            }
            for (auto &v : b) {
                v = cf((float)rand() / RAND_MAX, (float)rand() / RAND_MAX);
            }
            for (auto &v : c) {
                v = cf((float)rand() / RAND_MAX, (float)rand() / RAND_MAX);
            }
            c_ref = c;

            cf alpha(1.5f, 0.5f), beta(0.5f, -0.5f);
            printf("Testing cgemm M=%4d N=%4d K=%4d TransA=%c TransB=%c ... ", m, n, k, ta, tb);

            cgemm_(&ta, &tb, &m, &n, &k, &alpha, a.data(), &lda, b.data(), &ldb, &beta, c.data(), &ldc);
            naive_cgemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c_ref, ldc);
            check_close(m, n, c.data(), c_ref.data(), ldc);
        }
    }
}

int main()
{
    printf("--- Running CGEMM Tests ---\n");
    run_test(1, 1, 1);
    run_test(3, 4, 5);
    run_test(16, 16, 16);
    run_test(32, 64, 48);
    run_test(100, 50, 75);
    run_test(1100, 1100, 1100);

    if (tests_failed == 0) {
        printf("\nAll CGEMM tests passed! (%d checks)\n", tests_run);
        return 0;
    }
    else {
        printf("\n%d CGEMM checks failed!\n", tests_failed);
        return 1;
    }
}