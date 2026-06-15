#include <algorithm>
#include <arm_neon.h>
#include <complex>
#include <cstddef>

#define KERNEL_ALPHA 0
#define USE_VECTORIZED_PACKING 1

using cfloat = std::complex<float>;


struct SMEGuard
{
    inline SMEGuard()
    {
        asm volatile("smstart\n\t" ::: "memory");
    }
    inline ~SMEGuard()
    {
        asm volatile("smstop\n\t" ::: "memory");
    }
};

constexpr int MC = 256;
constexpr int KC = 512;
constexpr int NC = 1024;

inline void cgemm_sme_compute_16x16_tile(int current_K, const float *A_ptr, const float *B_ptr, cfloat *C_ptr, size_t ldc, int beta_mode, const cfloat *beta_ptr)
{
    size_t ldc_bytes = ldc * sizeof(cfloat);
    SMEGuard __stream_guard;

    asm volatile("ptrue p0.s\n\t"
                 "zero {za}\n\t"
                 "cmp %w[beta_mode], #0\n\t"
                 "b.eq 19f\n\t"

                 // FIX 1: Correct SVE mnemonics for loading 32-bit floats (Real/Imag)
                 "cmp %w[beta_mode], #1\n\t"
                 "b.ne 10f\n\t"
                 "ld1rw z30.s, p0/z, [%[beta_ptr]]\n\t" // Load beta.real()
                 "add x15, %[beta_ptr], #4\n\t"         // 4-byte offset for float
                 "ld1rw z31.s, p0/z, [x15]\n\t"         // Load beta.imag()
                 "10:\n\t"

                 "mov w12, #0\n\t"
                 "mov x13, %[c]\n\t"
                 "100:\n\t"
                 "ld1w z0.s, p0/z, [x13]\n\t"
                 "add x14, x13, #64\n\t"
                 "ld1w z1.s, p0/z, [x14]\n\t"
                 "uzp1 z2.s, z0.s, z1.s\n\t" // z2 = C_re
                 "uzp2 z3.s, z0.s, z1.s\n\t" // z3 = C_im

                 "cmp %w[beta_mode], #1\n\t"
                 "b.ne 101f\n\t"

                 // FIX 2: Fully implemented Complex Beta Multiplication using movprfx
                 "movprfx z4, z2\n\t"
                 "fmul z4.s, p0/m, z4.s, z30.s\n\t" // z4 = Cre * Bre
                 "movprfx z5, z3\n\t"
                 "fmul z5.s, p0/m, z5.s, z31.s\n\t" // z5 = Cim * Bim
                 "movprfx z6, z4\n\t"
                 "fsub z6.s, p0/m, z6.s, z5.s\n\t" // z6 = Cre' (Cre*Bre - Cim*Bim)

                 "movprfx z8, z2\n\t"
                 "fmul z8.s, p0/m, z8.s, z31.s\n\t" // z8 = Cre * Bim
                 "movprfx z9, z3\n\t"
                 "fmul z9.s, p0/m, z9.s, z30.s\n\t" // z9 = Cim * Bre
                 "movprfx z7, z8\n\t"
                 "fadd z7.s, p0/m, z7.s, z9.s\n\t" // z7 = Cim' (Cre*Bim + Cim*Bre)

                 "mova za0v.s[w12, 0], p0/m, z6.s\n\t"
                 "mova za2v.s[w12, 0], p0/m, z7.s\n\t"
                 "b 102f\n\t"

                 "101:\n\t" // Fallback: beta == 1.0
                 "mova za0v.s[w12, 0], p0/m, z2.s\n\t"
                 "mova za2v.s[w12, 0], p0/m, z3.s\n\t"

                 "102:\n\t"
                 "add x13, x13, %[ldc_bytes]\n\t"
                 "add w12, w12, #1\n\t"
                 "cmp w12, #16\n\t"
                 "b.ne 100b\n\t"

                 "19:\n\t"
                 "mov w10, %w[k]\n\t"
                 "cbz w10, 3f\n\t"
                 "11:\n\t"
                 "ld1w z0.s, p0/z, [%[a], #0, mul vl]\n\t"
                 "ld1w z1.s, p0/z, [%[a], #1, mul vl]\n\t"
                 "ld1w z2.s, p0/z, [%[b], #0, mul vl]\n\t"
                 "ld1w z3.s, p0/z, [%[b], #1, mul vl]\n\t"
                 "fmopa za0.s, p0/m, p0/m, z0.s, z2.s\n\t"
                 "fmopa za1.s, p0/m, p0/m, z1.s, z3.s\n\t"
                 "fmopa za2.s, p0/m, p0/m, z0.s, z3.s\n\t"
                 "fmopa za3.s, p0/m, p0/m, z1.s, z2.s\n\t"
                 "add %[a], %[a], #128\n\t"
                 "add %[b], %[b], #128\n\t"
                 "subs w10, w10, #1\n\t"
                 "b.ne 11b\n\t"

                 "3:\n\t"
                 "mov w12, #0\n\t"
                 "mov x13, %[c]\n\t"
                 "200:\n\t"
                 "mova z0.s, p0/m, za0v.s[w12, 0]\n\t"
                 "mova z1.s, p0/m, za1v.s[w12, 0]\n\t"
                 "mova z2.s, p0/m, za2v.s[w12, 0]\n\t"
                 "mova z3.s, p0/m, za3v.s[w12, 0]\n\t"

                 // FIX 3: Non-destructive SVE arithmetic on store
                 "movprfx z4, z0\n\t"
                 "fsub z4.s, p0/m, z4.s, z1.s\n\t"
                 "movprfx z5, z2\n\t"
                 "fadd z5.s, p0/m, z5.s, z3.s\n\t"

                 "zip1 z6.s, z4.s, z5.s\n\t"
                 "zip2 z7.s, z4.s, z5.s\n\t"
                 "st1w z6.s, p0, [x13]\n\t"
                 "add x14, x13, #64\n\t"
                 "st1w z7.s, p0, [x14]\n\t"
                 "add x13, x13, %[ldc_bytes]\n\t"
                 "add w12, w12, #1\n\t"
                 "cmp w12, #16\n\t"
                 "b.ne 200b\n\t"
    : [a] "+r"(A_ptr), [b] "+r"(B_ptr)
    : [k] "r"(current_K), [c] "r"(C_ptr), [ldc_bytes] "r"(ldc_bytes), [beta_mode] "r"(beta_mode), [beta_ptr] "r"(beta_ptr)
    // Updated Clobber list to cover x15 and z8-z9, z30-z31
    : "x10", "w12", "x13", "x14", "x15", "p0", "memory", "cc", "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8", "z9", "z30", "z31", "za");
}

void cgemm_sme_NN(int M, int N, int K, cfloat alpha, const cfloat *A, int lda, const cfloat *b, int ldb, cfloat beta, cfloat *C, int ldc)
{
    alignas(256) thread_local static float A_pack[MC * KC * 2];
    alignas(256) thread_local static float B_pack[KC * NC * 2];
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < N; j += NC) {
        int current_N = std::min(NC, N - j);
        int N_pad = (current_N + 15) & ~15;
        for (int k = 0; k < K; k += KC) {
            int current_K = std::min(KC, K - k);
            size_t panel_stride_B = 32 * (size_t)current_K;
            int beta_mode = (k == 0) ? ((beta == cfloat(0, 0)) ? 0 : (beta != cfloat(1, 0) ? 1 : 2)) : 2;

            for (int jj = 0; jj < current_N; jj += 16) {
                float *__restrict B_out = &B_pack[(jj / 16) * panel_stride_B];
                for (int kk = 0; kk < current_K; ++kk) {
                    for (int bc = 0; bc < 16; ++bc) {
                        cfloat val = (jj + bc < current_N) ? b[(j + jj + bc) * ldb + k + kk] : cfloat(0, 0);
                        B_out[kk * 32 + bc] = val.real();
                        B_out[kk * 32 + 16 + bc] = val.imag();
                    }
                }
            }
            for (int i = 0; i < M; i += MC) {
                int current_M = std::min(MC, M - i);
                int M_pad = (current_M + 15) & ~15;
                size_t panel_stride_A = 32 * (size_t)current_K;
                for (int ii = 0; ii < current_M; ii += 16) {
                    float *__restrict A_out = &A_pack[(ii / 16) * panel_stride_A];
                    for (int kk = 0; kk < current_K; ++kk) {
                        for (int br = 0; br < 16; ++br) {
                            cfloat val = (ii + br < current_M) ? A[(k + kk) * lda + i + ii + br] * alpha : cfloat(0, 0);
                            A_out[kk * 32 + br] = val.real();
                            A_out[kk * 32 + 16 + br] = val.imag();
                        }
                    }
                }
                for (int jj = 0; jj < N_pad; jj += 16) {
                    int current_N_block = std::min(16, current_N - jj);
                    float *B_ptr = &B_pack[(jj / 16) * panel_stride_B];
                    for (int ii = 0; ii < M_pad; ii += 16) {
                        int current_M_block = std::min(16, current_M - ii);
                        float *A_ptr = &A_pack[(ii / 16) * panel_stride_A];
                        cfloat *C_ptr = &C[(i + ii) + (j + jj) * ldc];
                        if (current_M_block == 16 && current_N_block == 16) {
                            cgemm_sme_compute_16x16_tile(current_K, A_ptr, B_ptr, C_ptr, ldc, beta_mode, &beta);
                        }
                        else {
                            alignas(256) cfloat C_buffer[256];
                            if (beta_mode != 0) {
                                for (int idx = 0; idx < 256; ++idx) {
                                    C_buffer[idx] = cfloat(0, 0);
                                }
                                for (int bc = 0; bc < current_N_block; ++bc) {
                                    for (int br = 0; br < current_M_block; ++br) {
                                        C_buffer[br + bc * 16] = C_ptr[br + bc * ldc];
                                    }
                                }
                            }
                            cgemm_sme_compute_16x16_tile(current_K, A_ptr, B_ptr, C_buffer, 16, beta_mode, &beta);
                            for (int bc = 0; bc < current_N_block; ++bc) {
                                for (int br = 0; br < current_M_block; ++br) {
                                    C_ptr[br + bc * ldc] = C_buffer[br + bc * 16];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void cgemm_sme_TN(int M, int N, int K, cfloat alpha, const cfloat *A, int lda, const cfloat *b, int ldb, cfloat beta, cfloat *C, int ldc)
{
    alignas(256) thread_local static float A_pack[MC * KC * 2];
    alignas(256) thread_local static float B_pack[KC * NC * 2];
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < N; j += NC) {
        int current_N = std::min(NC, N - j);
        int N_pad = (current_N + 15) & ~15;
        for (int k = 0; k < K; k += KC) {
            int current_K = std::min(KC, K - k);
            size_t panel_stride_B = 32 * (size_t)current_K;
            int beta_mode = (k == 0) ? ((beta == cfloat(0, 0)) ? 0 : (beta != cfloat(1, 0) ? 1 : 2)) : 2;

            for (int jj = 0; jj < current_N; jj += 16) {
                float *__restrict B_out = &B_pack[(jj / 16) * panel_stride_B];
                for (int kk = 0; kk < current_K; ++kk) {
                    for (int bc = 0; bc < 16; ++bc) {
                        cfloat val = (jj + bc < current_N) ? b[(j + jj + bc) * ldb + k + kk] : cfloat(0, 0);
                        B_out[kk * 32 + bc] = val.real();
                        B_out[kk * 32 + 16 + bc] = val.imag();
                    }
                }
            }
            for (int i = 0; i < M; i += MC) {
                int current_M = std::min(MC, M - i);
                int M_pad = (current_M + 15) & ~15;
                size_t panel_stride_A = 32 * (size_t)current_K;
                for (int ii = 0; ii < current_M; ii += 16) {
                    float *__restrict A_out = &A_pack[(ii / 16) * panel_stride_A];
                    for (int kk = 0; kk < current_K; ++kk) {
                        for (int br = 0; br < 16; ++br) {
                            cfloat val = (ii + br < current_M) ? A[(i + ii + br) * lda + k + kk] * alpha : cfloat(0, 0);
                            A_out[kk * 32 + br] = val.real();
                            A_out[kk * 32 + 16 + br] = val.imag();
                        }
                    }
                }
                for (int jj = 0; jj < N_pad; jj += 16) {
                    int current_N_block = std::min(16, current_N - jj);
                    float *B_ptr = &B_pack[(jj / 16) * panel_stride_B];
                    for (int ii = 0; ii < M_pad; ii += 16) {
                        int current_M_block = std::min(16, current_M - ii);
                        float *A_ptr = &A_pack[(ii / 16) * panel_stride_A];
                        cfloat *C_ptr = &C[(i + ii) + (j + jj) * ldc];
                        if (current_M_block == 16 && current_N_block == 16) {
                            cgemm_sme_compute_16x16_tile(current_K, A_ptr, B_ptr, C_ptr, ldc, beta_mode, &beta);
                        }
                        else {
                            alignas(256) cfloat C_buffer[256];
                            if (beta_mode != 0) {
                                for (int idx = 0; idx < 256; ++idx) {
                                    C_buffer[idx] = cfloat(0, 0);
                                }
                                for (int bc = 0; bc < current_N_block; ++bc) {
                                    for (int br = 0; br < current_M_block; ++br) {
                                        C_buffer[br + bc * 16] = C_ptr[br + bc * ldc];
                                    }
                                }
                            }
                            cgemm_sme_compute_16x16_tile(current_K, A_ptr, B_ptr, C_buffer, 16, beta_mode, &beta);
                            for (int bc = 0; bc < current_N_block; ++bc) {
                                for (int br = 0; br < current_M_block; ++br) {
                                    C_ptr[br + bc * ldc] = C_buffer[br + bc * 16];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void cgemm_sme_NT(int M, int N, int K, cfloat alpha, const cfloat *A, int lda, const cfloat *b, int ldb, cfloat beta, cfloat *C, int ldc)
{
    alignas(256) thread_local static float A_pack[MC * KC * 2];
    alignas(256) thread_local static float B_pack[KC * NC * 2];
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < N; j += NC) {
        int current_N = std::min(NC, N - j);
        int N_pad = (current_N + 15) & ~15;
        for (int k = 0; k < K; k += KC) {
            int current_K = std::min(KC, K - k);
            size_t panel_stride_B = 32 * (size_t)current_K;
            int beta_mode = (k == 0) ? ((beta == cfloat(0, 0)) ? 0 : (beta != cfloat(1, 0) ? 1 : 2)) : 2;

            for (int jj = 0; jj < current_N; jj += 16) {
                float *__restrict B_out = &B_pack[(jj / 16) * panel_stride_B];
                for (int kk = 0; kk < current_K; ++kk) {
                    for (int bc = 0; bc < 16; ++bc) {
                        cfloat val = (jj + bc < current_N) ? b[(k + kk) * ldb + j + jj + bc] : cfloat(0, 0);
                        B_out[kk * 32 + bc] = val.real();
                        B_out[kk * 32 + 16 + bc] = val.imag();
                    }
                }
            }
            for (int i = 0; i < M; i += MC) {
                int current_M = std::min(MC, M - i);
                int M_pad = (current_M + 15) & ~15;
                size_t panel_stride_A = 32 * (size_t)current_K;
                for (int ii = 0; ii < current_M; ii += 16) {
                    float *__restrict A_out = &A_pack[(ii / 16) * panel_stride_A];
                    for (int kk = 0; kk < current_K; ++kk) {
                        for (int br = 0; br < 16; ++br) {
                            cfloat val = (ii + br < current_M) ? A[(k + kk) * lda + i + ii + br] * alpha : cfloat(0, 0);
                            A_out[kk * 32 + br] = val.real();
                            A_out[kk * 32 + 16 + br] = val.imag();
                        }
                    }
                }
                for (int jj = 0; jj < N_pad; jj += 16) {
                    int current_N_block = std::min(16, current_N - jj);
                    float *B_ptr = &B_pack[(jj / 16) * panel_stride_B];
                    for (int ii = 0; ii < M_pad; ii += 16) {
                        int current_M_block = std::min(16, current_M - ii);
                        float *A_ptr = &A_pack[(ii / 16) * panel_stride_A];
                        cfloat *C_ptr = &C[(i + ii) + (j + jj) * ldc];
                        if (current_M_block == 16 && current_N_block == 16) {
                            cgemm_sme_compute_16x16_tile(current_K, A_ptr, B_ptr, C_ptr, ldc, beta_mode, &beta);
                        }
                        else {
                            alignas(256) cfloat C_buffer[256];
                            if (beta_mode != 0) {
                                for (int idx = 0; idx < 256; ++idx) {
                                    C_buffer[idx] = cfloat(0, 0);
                                }
                                for (int bc = 0; bc < current_N_block; ++bc) {
                                    for (int br = 0; br < current_M_block; ++br) {
                                        C_buffer[br + bc * 16] = C_ptr[br + bc * ldc];
                                    }
                                }
                            }
                            cgemm_sme_compute_16x16_tile(current_K, A_ptr, B_ptr, C_buffer, 16, beta_mode, &beta);
                            for (int bc = 0; bc < current_N_block; ++bc) {
                                for (int br = 0; br < current_M_block; ++br) {
                                    C_ptr[br + bc * ldc] = C_buffer[br + bc * 16];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

void cgemm_sme_TT(int M, int N, int K, cfloat alpha, const cfloat *A, int lda, const cfloat *b, int ldb, cfloat beta, cfloat *C, int ldc)
{
    alignas(256) thread_local static float A_pack[MC * KC * 2];
    alignas(256) thread_local static float B_pack[KC * NC * 2];
#pragma omp parallel for schedule(dynamic, 1)
    for (int j = 0; j < N; j += NC) {
        int current_N = std::min(NC, N - j);
        int N_pad = (current_N + 15) & ~15;
        for (int k = 0; k < K; k += KC) {
            int current_K = std::min(KC, K - k);
            size_t panel_stride_B = 32 * (size_t)current_K;
            int beta_mode = (k == 0) ? ((beta == cfloat(0, 0)) ? 0 : (beta != cfloat(1, 0) ? 1 : 2)) : 2;

            for (int jj = 0; jj < current_N; jj += 16) {
                float *__restrict B_out = &B_pack[(jj / 16) * panel_stride_B];
                for (int kk = 0; kk < current_K; ++kk) {
                    for (int bc = 0; bc < 16; ++bc) {
                        cfloat val = (jj + bc < current_N) ? b[(k + kk) * ldb + j + jj + bc] : cfloat(0, 0);
                        B_out[kk * 32 + bc] = val.real();
                        B_out[kk * 32 + 16 + bc] = val.imag();
                    }
                }
            }
            for (int i = 0; i < M; i += MC) {
                int current_M = std::min(MC, M - i);
                int M_pad = (current_M + 15) & ~15;
                size_t panel_stride_A = 32 * (size_t)current_K;
                for (int ii = 0; ii < current_M; ii += 16) {
                    float *__restrict A_out = &A_pack[(ii / 16) * panel_stride_A];
                    for (int kk = 0; kk < current_K; ++kk) {
                        for (int br = 0; br < 16; ++br) {
                            cfloat val = (ii + br < current_M) ? A[(i + ii + br) * lda + k + kk] * alpha : cfloat(0, 0);
                            A_out[kk * 32 + br] = val.real();
                            A_out[kk * 32 + 16 + br] = val.imag();
                        }
                    }
                }
                for (int jj = 0; jj < N_pad; jj += 16) {
                    int current_N_block = std::min(16, current_N - jj);
                    float *B_ptr = &B_pack[(jj / 16) * panel_stride_B];
                    for (int ii = 0; ii < M_pad; ii += 16) {
                        int current_M_block = std::min(16, current_M - ii);
                        float *A_ptr = &A_pack[(ii / 16) * panel_stride_A];
                        cfloat *C_ptr = &C[(i + ii) + (j + jj) * ldc];
                        if (current_M_block == 16 && current_N_block == 16) {
                            cgemm_sme_compute_16x16_tile(current_K, A_ptr, B_ptr, C_ptr, ldc, beta_mode, &beta);
                        }
                        else {
                            alignas(256) cfloat C_buffer[256];
                            if (beta_mode != 0) {
                                for (int idx = 0; idx < 256; ++idx) {
                                    C_buffer[idx] = cfloat(0, 0);
                                }
                                for (int bc = 0; bc < current_N_block; ++bc) {
                                    for (int br = 0; br < current_M_block; ++br) {
                                        C_buffer[br + bc * 16] = C_ptr[br + bc * ldc];
                                    }
                                }
                            }
                            cgemm_sme_compute_16x16_tile(current_K, A_ptr, B_ptr, C_buffer, 16, beta_mode, &beta);
                            for (int bc = 0; bc < current_N_block; ++bc) {
                                for (int br = 0; br < current_M_block; ++br) {
                                    C_ptr[br + bc * ldc] = C_buffer[br + bc * 16];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

extern "C" void cgemm_(const char *transa, const char *transb, const int *m, const int *n, const int *k, const cfloat *alpha, const cfloat *a, const int *lda, const cfloat *b, const int *ldb, const cfloat *beta, cfloat *c, const int *ldc)
{
    bool trans_a = (*transa == 'T' || *transa == 't' || *transa == 'C' || *transa == 'c');
    bool trans_b = (*transb == 'T' || *transb == 't' || *transb == 'C' || *transb == 'c');
    if (!trans_a && !trans_b) {
        cgemm_sme_NN(*m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
    }
    else if (trans_a && !trans_b) {
        cgemm_sme_TN(*m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
    }
    else if (!trans_a && trans_b) {
        cgemm_sme_NT(*m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
    }
    else {
        cgemm_sme_TT(*m, *n, *k, *alpha, a, *lda, b, *ldb, *beta, c, *ldc);
    }
}
