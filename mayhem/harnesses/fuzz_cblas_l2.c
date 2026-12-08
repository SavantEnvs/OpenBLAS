/* CBLAS level 2 (interface/*.c level-2 wrappers, driver/level2 banded/packed/triangular loops,
 * kernel/generic gemv): gemv, gbmv, trmv, trsv, tbmv, tbsv, tpmv, tpsv for all types;
 * symv/sbmv/spmv/ger/syr/spr/syr2/spr2 for s,d and their complex hemv/hbmv/hpmv/geru,gerc/
 * her/hpr/her2/hpr2 counterparts for c,z.
 * Buffers follow the CBLAS contract exactly: vectors 1+(len-1)*|inc| elements; full matrices
 * lda*cols (col-major) / rows*lda (row-major) with lda >= the leading extent; band storage
 * lda >= kl+ku+1 (or k+1) times the other extent; packed n(n+1)/2. */
#include <cblas.h>
#include "fuzz_common.h"

#define MAXD 40

static size_t vlen(int len, int inc) {
  if (len <= 0) return 0;
  return 1 + (size_t)(len - 1) * (size_t)(inc < 0 ? -inc : inc);
}

#define ALL4(t, name, ARGS)                                       \
  switch (t) {                                                    \
    case 0: cblas_s##name ARGS(fa, fb); break;                    \
    case 1: cblas_d##name ARGS(da, db); break;                    \
    case 2: cblas_c##name ARGS(ca, cb); break;                    \
    default: cblas_z##name ARGS(za, zb); break;                   \
  }
/* real routine for s/d, a differently named complex one for c/z */
#define RC(t, rname, cname, ARGS)                                 \
  switch (t) {                                                    \
    case 0: cblas_s##rname ARGS(fa, fb); break;                   \
    case 1: cblas_d##rname ARGS(da, db); break;                   \
    case 2: cblas_c##cname ARGS(ca, cb); break;                   \
    default: cblas_z##cname ARGS(za, zb); break;                  \
  }
/* like RC, but the complex routine takes a REAL alpha (her, hpr) */
#define RCR(t, rname, cname, ARGS)                                \
  switch (t) {                                                    \
    case 0: cblas_s##rname ARGS(fa, fb); break;                   \
    case 1: cblas_d##rname ARGS(da, db); break;                   \
    case 2: cblas_c##cname ARGS(fa, fb); break;                   \
    default: cblas_z##cname ARGS(da, db); break;                  \
  }

#define A_GEMV(al, be) (o, tr, m, n, al, A, lda, X, incx, be, Y, incy)
#define A_GBMV(al, be) (o, tr, m, n, kl, ku, al, A, lda, X, incx, be, Y, incy)
#define A_TRMV(al, be) (o, uplo, tr, diag, n, A, lda, X, incx)
#define A_TBMV(al, be) (o, uplo, tr, diag, n, kl, A, lda, X, incx)
#define A_TPMV(al, be) (o, uplo, tr, diag, n, A, X, incx)
#define A_SYMV(al, be) (o, uplo, n, al, A, lda, X, incx, be, Y, incy)
#define A_SBMV(al, be) (o, uplo, n, kl, al, A, lda, X, incx, be, Y, incy)
#define A_SPMV(al, be) (o, uplo, n, al, A, X, incx, be, Y, incy)
#define A_GER(al, be) (o, m, n, al, X, incx, Y, incy, A, lda)
#define A_SYR(al, be) (o, uplo, n, al, X, incx, A, lda)
#define A_SPR(al, be) (o, uplo, n, al, X, incx, A)
#define A_SYR2(al, be) (o, uplo, n, al, X, incx, Y, incy, A, lda)
#define A_SPR2(al, be) (o, uplo, n, al, X, incx, Y, incy, A)

static const enum CBLAS_TRANSPOSE TR[3] = {CblasNoTrans, CblasTrans, CblasConjTrans};

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int r = fz_int(&f, 17);
  int t = fz_int(&f, 4);
  size_t esz = fz_esz(t);
  int isf = fz_isf(t);
  enum CBLAS_ORDER o = fz_u8(&f) & 1 ? CblasRowMajor : CblasColMajor;
  enum CBLAS_UPLO uplo = fz_u8(&f) & 1 ? CblasLower : CblasUpper;
  enum CBLAS_DIAG diag = fz_u8(&f) & 1 ? CblasUnit : CblasNonUnit;
  enum CBLAS_TRANSPOSE tr = TR[fz_int(&f, 3)];
  int m = fz_int(&f, MAXD + 1), n = fz_int(&f, MAXD + 1);
  int kl = fz_int(&f, 6), ku = fz_int(&f, 6);
  int incx = fz_int(&f, 7) - 3, incy = fz_int(&f, 7) - 3;
  double da = fz_dbl(&f), db = fz_dbl(&f), za[2] = {da, fz_dbl(&f)}, zb[2] = {db, fz_dbl(&f)};
  float fa = (float)da, fb = (float)db, ca[2] = {fa, (float)za[1]}, cb[2] = {fb, (float)zb[1]};
  int extra = fz_int(&f, 3);
  int lda = 1;
  size_t na = 0, nx = 0, ny = 0;
  int ntr = (tr == CblasNoTrans);

  switch (r) {
    case 0: /* gemv */
      lda = (o == CblasColMajor ? m : n); lda = (lda ? lda : 1) + extra;
      na = o == CblasColMajor ? (size_t)lda * n : (size_t)m * lda;
      nx = vlen(ntr ? n : m, incx); ny = vlen(ntr ? m : n, incy); break;
    case 1: /* gbmv: band rows kl+ku+1 over the other extent */
      lda = kl + ku + 1 + extra;
      na = (size_t)lda * (o == CblasColMajor ? n : m);
      nx = vlen(ntr ? n : m, incx); ny = vlen(ntr ? m : n, incy); break;
    case 2: case 3: case 9: case 13: case 15: /* trmv trsv symv/hemv syr/her syr2/her2 */
      lda = (n ? n : 1) + extra; na = (size_t)lda * n;
      nx = vlen(n, incx); ny = vlen(n, incy); break;
    case 4: case 5: case 10: /* tbmv tbsv sbmv/hbmv: band k = kl */
      lda = kl + 1 + extra; na = (size_t)lda * n;
      nx = vlen(n, incx); ny = vlen(n, incy); break;
    case 6: case 7: case 11: case 14: case 16: /* tpmv tpsv spmv/hpmv spr/hpr spr2/hpr2 */
      na = (size_t)n * (n + 1) / 2;
      nx = vlen(n, incx); ny = vlen(n, incy); break;
    default: /* 8, 12: ger / geru / gerc */
      lda = (o == CblasColMajor ? m : n); lda = (lda ? lda : 1) + extra;
      na = o == CblasColMajor ? (size_t)lda * n : (size_t)m * lda;
      nx = vlen(m, incx); ny = vlen(n, incy); break;
  }
  void *A = fz_arr(&f, na, esz, isf), *X = fz_arr(&f, nx, esz, isf), *Y = fz_arr(&f, ny, esz, isf);

  switch (r) {
    case 0: ALL4(t, gemv, A_GEMV); break;
    case 1: ALL4(t, gbmv, A_GBMV); break;
    case 2: ALL4(t, trmv, A_TRMV); break;
    case 3: ALL4(t, trsv, A_TRMV); break;
    case 4: ALL4(t, tbmv, A_TBMV); break;
    case 5: ALL4(t, tbsv, A_TBMV); break;
    case 6: ALL4(t, tpmv, A_TPMV); break;
    case 7: ALL4(t, tpsv, A_TPMV); break;
    case 8: RC(t, ger, geru, A_GER); break;
    case 9: RC(t, symv, hemv, A_SYMV); break;
    case 10: RC(t, sbmv, hbmv, A_SBMV); break;
    case 11: RC(t, spmv, hpmv, A_SPMV); break;
    case 12: RC(t, ger, gerc, A_GER); break;
    case 13: RCR(t, syr, her, A_SYR); break;
    case 14: RCR(t, spr, hpr, A_SPR); break;
    case 15: RC(t, syr2, her2, A_SYR2); break;
    default: RC(t, spr2, hpr2, A_SPR2); break;
  }
  free(A); free(X); free(Y);
  return 0;
}
