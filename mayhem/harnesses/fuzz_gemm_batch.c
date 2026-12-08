/* cblas_?gemm_batch and cblas_?gemm_batch_strided (interface/gemm_batch*.c, driver/level3).
 * Each operand is allocated exactly as the CBLAS contract requires for the chosen order/trans:
 *   A: op(A) is m x k; stored (col-major) lda x (transA==N ? k : m), lda >= (N ? m : k)
 *   (row-major swaps rows/cols). Strided: group_size matrices, stride >= one matrix. */
#include <cblas.h>
#include "fuzz_common.h"

#define MAXD 24
#define MAXG 3
#define MAXS 3

static const enum CBLAS_TRANSPOSE TR[4] = {CblasNoTrans, CblasTrans, CblasConjTrans, CblasConjNoTrans};

/* rows/cols of the stored matrix for op(X) = r x c */
static void stored(enum CBLAS_ORDER o, enum CBLAS_TRANSPOSE t, int r, int c, int *ld_min, int *ncols) {
  int tr = (t == CblasTrans || t == CblasConjTrans);
  int sr = tr ? c : r, sc = tr ? r : c; /* stored column-major shape */
  if (o == CblasColMajor) { *ld_min = sr; *ncols = sc; }
  else { *ld_min = sc; *ncols = sr; }
  if (*ld_min < 1) *ld_min = 1;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int t = fz_int(&f, 4);
  size_t esz = fz_esz(t);
  int isf = fz_isf(t);
  enum CBLAS_ORDER o = fz_u8(&f) & 1 ? CblasRowMajor : CblasColMajor;
  int strided = fz_u8(&f) & 1;
  int ntr = (t >= 2) ? 4 : 2; /* ConjNoTrans only for complex */

  if (strided) {
    enum CBLAS_TRANSPOSE ta = TR[fz_int(&f, ntr)], tb = TR[fz_int(&f, ntr)];
    int m = fz_int(&f, MAXD + 1), n = fz_int(&f, MAXD + 1), k = fz_int(&f, MAXD + 1);
    int gs = fz_int(&f, MAXS + 1);
    int lda, ca, ldb, cb, ldc, cc;
    stored(o, ta, m, k, &lda, &ca);
    stored(o, tb, k, n, &ldb, &cb);
    stored(o, CblasNoTrans, m, n, &ldc, &cc);
    lda += fz_int(&f, 3); ldb += fz_int(&f, 3); ldc += fz_int(&f, 3);
    int sa = lda * ca + fz_int(&f, 4), sb = ldb * cb + fz_int(&f, 4), sc = ldc * cc + fz_int(&f, 4);
    double alpha[2] = {fz_dbl(&f), fz_dbl(&f)}, beta[2] = {fz_dbl(&f), fz_dbl(&f)};
    float falpha[2] = {(float)alpha[0], (float)alpha[1]}, fbeta[2] = {(float)beta[0], (float)beta[1]};
    /* the last matrix ends at (gs-1)*stride + ld*cols */
    size_t na = gs ? (size_t)(gs - 1) * sa + (size_t)lda * ca : 0;
    size_t nb = gs ? (size_t)(gs - 1) * sb + (size_t)ldb * cb : 0;
    size_t nc = gs ? (size_t)(gs - 1) * sc + (size_t)ldc * cc : 0;
    void *A = fz_arr(&f, na, esz, isf), *B = fz_arr(&f, nb, esz, isf), *C = fz_arr(&f, nc, esz, isf);
    switch (t) {
      case 0: cblas_sgemm_batch_strided(o, ta, tb, m, n, k, falpha[0], A, lda, sa, B, ldb, sb, fbeta[0], C, ldc, sc, gs); break;
      case 1: cblas_dgemm_batch_strided(o, ta, tb, m, n, k, alpha[0], A, lda, sa, B, ldb, sb, beta[0], C, ldc, sc, gs); break;
      case 2: cblas_cgemm_batch_strided(o, ta, tb, m, n, k, falpha, A, lda, sa, B, ldb, sb, fbeta, C, ldc, sc, gs); break;
      default: cblas_zgemm_batch_strided(o, ta, tb, m, n, k, alpha, A, lda, sa, B, ldb, sb, beta, C, ldc, sc, gs); break;
    }
    free(A); free(B); free(C);
    return 0;
  }

  int gc = fz_int(&f, MAXG + 1);
  enum CBLAS_TRANSPOSE ta[MAXG], tb[MAXG];
  blasint M[MAXG], N[MAXG], K[MAXG], LDA[MAXG], LDB[MAXG], LDC[MAXG], GS[MAXG];
  double al[MAXG * 2], be[MAXG * 2];
  float fal[MAXG * 2], fbe[MAXG * 2];
  void *ptrA[MAXG * MAXS], *ptrB[MAXG * MAXS], *ptrC[MAXG * MAXS];
  int total = 0;
  for (int g = 0; g < gc; g++) {
    int ca, cb, cc, l;
    ta[g] = TR[fz_int(&f, ntr)]; tb[g] = TR[fz_int(&f, ntr)];
    M[g] = fz_int(&f, MAXD + 1); N[g] = fz_int(&f, MAXD + 1); K[g] = fz_int(&f, MAXD + 1);
    GS[g] = fz_int(&f, MAXS + 1);
    stored(o, ta[g], M[g], K[g], &l, &ca); LDA[g] = l + fz_int(&f, 3);
    stored(o, tb[g], K[g], N[g], &l, &cb); LDB[g] = l + fz_int(&f, 3);
    stored(o, CblasNoTrans, M[g], N[g], &l, &cc); LDC[g] = l + fz_int(&f, 3);
    for (int i = 0; i < 2; i++) {
      al[2 * g + i] = fz_dbl(&f); be[2 * g + i] = fz_dbl(&f);
      fal[2 * g + i] = (float)al[2 * g + i]; fbe[2 * g + i] = (float)be[2 * g + i];
    }
    for (int s = 0; s < GS[g]; s++, total++) {
      ptrA[total] = fz_arr(&f, (size_t)LDA[g] * ca, esz, isf);
      ptrB[total] = fz_arr(&f, (size_t)LDB[g] * cb, esz, isf);
      ptrC[total] = fz_arr(&f, (size_t)LDC[g] * cc, esz, isf);
    }
  }
  /* real routines take one alpha per group: pack them contiguously */
  double ral[MAXG], rbe[MAXG];
  float rfal[MAXG], rfbe[MAXG];
  for (int g = 0; g < gc; g++) { ral[g] = al[2 * g]; rbe[g] = be[2 * g]; rfal[g] = fal[2 * g]; rfbe[g] = fbe[2 * g]; }
  switch (t) {
    case 0: cblas_sgemm_batch(o, ta, tb, M, N, K, rfal, (const float **)ptrA, LDA, (const float **)ptrB, LDB, rfbe, (float **)ptrC, LDC, gc, GS); break;
    case 1: cblas_dgemm_batch(o, ta, tb, M, N, K, ral, (const double **)ptrA, LDA, (const double **)ptrB, LDB, rbe, (double **)ptrC, LDC, gc, GS); break;
    case 2: cblas_cgemm_batch(o, ta, tb, M, N, K, fal, (const void **)ptrA, LDA, (const void **)ptrB, LDB, fbe, ptrC, LDC, gc, GS); break;
    default: cblas_zgemm_batch(o, ta, tb, M, N, K, al, (const void **)ptrA, LDA, (const void **)ptrB, LDB, be, ptrC, LDC, gc, GS); break;
  }
  for (int i = 0; i < total; i++) { free(ptrA[i]); free(ptrB[i]); free(ptrC[i]); }
  return 0;
}
