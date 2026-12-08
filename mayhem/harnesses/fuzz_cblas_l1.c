/* CBLAS level 1 + OpenBLAS extensions (interface level-1 wrappers, kernel/generic and
 * kernel/arm C kernels, interface/omatcopy.c, imatcopy.c, zimatcopy.c):
 * axpy, axpby, copy, swap, scal, dot/dotu/dotc, nrm2, asum, rot, rotm, i?amax, i?amin,
 * ?omatcopy, ?imatcopy. Vectors are 1+(n-1)*|inc| elements, per the BLAS contract.
 * omatcopy: A is rows x cols (lda >= rows col-major / >= cols row-major); B holds op(A)
 * (ldb >= its leading extent). imatcopy works in place: the buffer holds the larger of the two. */
#include <cblas.h>
#include "fuzz_common.h"

#define MAXN 96
#define MAXD 32

static size_t vlen(int len, int inc) {
  if (len <= 0) return 0;
  return 1 + (size_t)(len - 1) * (size_t)(inc < 0 ? -inc : inc);
}

static const enum CBLAS_TRANSPOSE TR[4] = {CblasNoTrans, CblasTrans, CblasConjTrans, CblasConjNoTrans};

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int r = fz_int(&f, 14);
  int t = fz_int(&f, 4);
  size_t esz = fz_esz(t);
  int isf = fz_isf(t);
  int n = fz_int(&f, MAXN + 1);
  int incx = fz_int(&f, 9) - 4, incy = fz_int(&f, 9) - 4;
  double da = fz_dbl(&f), db = fz_dbl(&f), za[2] = {da, fz_dbl(&f)}, zb[2] = {db, fz_dbl(&f)};
  float fa = (float)da, fb = (float)db, ca[2] = {fa, (float)za[1]}, cb[2] = {fb, (float)zb[1]};
  volatile double sink = 0;

  if (r >= 12) { /* omatcopy / imatcopy */
    enum CBLAS_ORDER o = fz_u8(&f) & 1 ? CblasRowMajor : CblasColMajor;
    enum CBLAS_TRANSPOSE tr = TR[fz_int(&f, t >= 2 ? 4 : 2)];
    int rows = fz_int(&f, MAXD + 1), cols = fz_int(&f, MAXD + 1);
    int trn = (tr == CblasTrans || tr == CblasConjTrans);
    int alead = o == CblasColMajor ? rows : cols, aoth = o == CblasColMajor ? cols : rows;
    int blead = trn ? aoth : alead, both = trn ? alead : aoth;
    int lda = (alead ? alead : 1) + fz_int(&f, 3), ldb = (blead ? blead : 1) + fz_int(&f, 3);
    size_t na = (size_t)lda * aoth, nb = (size_t)ldb * both;
    if (r == 12) {
      void *A = fz_arr(&f, na, esz, isf), *B = fz_arr(&f, nb, esz, isf);
      switch (t) {
        case 0: cblas_somatcopy(o, tr, rows, cols, fa, A, lda, B, ldb); break;
        case 1: cblas_domatcopy(o, tr, rows, cols, da, A, lda, B, ldb); break;
        case 2: cblas_comatcopy(o, tr, rows, cols, ca, A, lda, B, ldb); break;
        default: cblas_zomatcopy(o, tr, rows, cols, za, A, lda, B, ldb); break;
      }
      free(A); free(B);
    } else {
      void *A = fz_arr(&f, na > nb ? na : nb, esz, isf);
      switch (t) {
        case 0: cblas_simatcopy(o, tr, rows, cols, fa, A, lda, ldb); break;
        case 1: cblas_dimatcopy(o, tr, rows, cols, da, A, lda, ldb); break;
        case 2: cblas_cimatcopy(o, tr, rows, cols, ca, A, lda, ldb); break;
        default: cblas_zimatcopy(o, tr, rows, cols, za, A, lda, ldb); break;
      }
      free(A);
    }
    return 0;
  }

  void *X = fz_arr(&f, vlen(n, incx), esz, isf), *Y = fz_arr(&f, vlen(n, incy), esz, isf);
  double P[5] = {(double)(fz_int(&f, 4) - 2), fz_dbl(&f), fz_dbl(&f), fz_dbl(&f), fz_dbl(&f)};
  float Pf[5] = {(float)P[0], (float)P[1], (float)P[2], (float)P[3], (float)P[4]};
  double zres[2];
  float cres[2];
  switch (r) {
    case 0:
      if (t == 0) cblas_saxpy(n, fa, X, incx, Y, incy); else if (t == 1) cblas_daxpy(n, da, X, incx, Y, incy);
      else if (t == 2) cblas_caxpy(n, ca, X, incx, Y, incy); else cblas_zaxpy(n, za, X, incx, Y, incy);
      break;
    case 1:
      if (t == 0) cblas_saxpby(n, fa, X, incx, fb, Y, incy); else if (t == 1) cblas_daxpby(n, da, X, incx, db, Y, incy);
      else if (t == 2) cblas_caxpby(n, ca, X, incx, cb, Y, incy); else cblas_zaxpby(n, za, X, incx, zb, Y, incy);
      break;
    case 2:
      if (t == 0) cblas_scopy(n, X, incx, Y, incy); else if (t == 1) cblas_dcopy(n, X, incx, Y, incy);
      else if (t == 2) cblas_ccopy(n, X, incx, Y, incy); else cblas_zcopy(n, X, incx, Y, incy);
      break;
    case 3:
      if (t == 0) cblas_sswap(n, X, incx, Y, incy); else if (t == 1) cblas_dswap(n, X, incx, Y, incy);
      else if (t == 2) cblas_cswap(n, X, incx, Y, incy); else cblas_zswap(n, X, incx, Y, incy);
      break;
    case 4:
      if (t == 0) cblas_sscal(n, fa, X, incx); else if (t == 1) cblas_dscal(n, da, X, incx);
      else if (t == 2) cblas_cscal(n, ca, X, incx); else cblas_zscal(n, za, X, incx);
      break;
    case 5:
      if (t == 0) cblas_sscal(n, fa, X, incx); else if (t == 1) cblas_dscal(n, da, X, incx);
      else if (t == 2) cblas_csscal(n, fa, X, incx); else cblas_zdscal(n, da, X, incx);
      break;
    case 6:
      if (t == 0) sink = cblas_sdot(n, X, incx, Y, incy); else if (t == 1) sink = cblas_ddot(n, X, incx, Y, incy);
      else if (t == 2) { cblas_cdotu_sub(n, X, incx, Y, incy, cres); cblas_cdotc_sub(n, X, incx, Y, incy, cres); }
      else { cblas_zdotu_sub(n, X, incx, Y, incy, zres); cblas_zdotc_sub(n, X, incx, Y, incy, zres); }
      break;
    case 7:
      if (t == 0) sink = cblas_snrm2(n, X, incx) + cblas_sasum(n, X, incx);
      else if (t == 1) sink = cblas_dnrm2(n, X, incx) + cblas_dasum(n, X, incx);
      else if (t == 2) sink = cblas_scnrm2(n, X, incx) + cblas_scasum(n, X, incx);
      else sink = cblas_dznrm2(n, X, incx) + cblas_dzasum(n, X, incx);
      break;
    case 8:
      if (t == 0) cblas_srot(n, X, incx, Y, incy, fa, fb); else if (t == 1) cblas_drot(n, X, incx, Y, incy, da, db);
      else if (t == 2) cblas_csrot(n, X, incx, Y, incy, fa, fb); else cblas_zdrot(n, X, incx, Y, incy, da, db);
      break;
    case 9:
      if (isf) cblas_srotm(n, (float *)X, incx, (float *)Y, incy, Pf);
      else cblas_drotm(n, (double *)X, incx, (double *)Y, incy, P);
      break;
    case 10:
      if (t == 0) sink = cblas_isamax(n, X, incx) + cblas_isamin(n, X, incx);
      else if (t == 1) sink = cblas_idamax(n, X, incx) + cblas_idamin(n, X, incx);
      else if (t == 2) sink = cblas_icamax(n, X, incx) + cblas_icamin(n, X, incx);
      else sink = cblas_izamax(n, X, incx) + cblas_izamin(n, X, incx);
      break;
    default:
      if (t == 0) sink = cblas_samax(n, X, incx) + cblas_samin(n, X, incx);
      else if (t == 1) sink = cblas_damax(n, X, incx) + cblas_damin(n, X, incx);
      else if (t == 2) sink = cblas_scamax(n, X, incx) + cblas_scamin(n, X, incx);
      else sink = cblas_dzamax(n, X, incx) + cblas_dzamin(n, X, incx);
      break;
  }
  (void)sink;
  free(X); free(Y);
  return 0;
}
