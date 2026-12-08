/* LAPACKE least squares and orthogonal factorizations: LAPACKE_?{gels,gelsd,gelss,gelsy,geqrf,
 * gelqf} and LAPACKE_{s,d}ormqr / LAPACKE_{c,z}unmqr. Reaches the LAPACKE nanchecks, the
 * row-major transposes, the workspace queries LAPACKE sizes its own work arrays from, and the
 * C LAPACK QR/LQ/SVD/complete-orthogonal solvers.
 * geqrf/gelqf use the _work interface with a contract-sized WORK (see the call).
 * Buffers follow the LAPACKE contract for the chosen layout exactly:
 *   A (m x n): col-major lda >= max(1,m), lda*n elements; row-major lda >= max(1,n), m*lda;
 *   B (max(m,n) x nrhs): col-major ldb >= max(1,m,n), ldb*nrhs; row-major ldb >= max(1,nrhs),
 *     max(m,n)*ldb;
 *   s: min(m,n) reals; jpvt: n ints; tau (geqrf/gelqf): min(m,n);
 *   ormqr/unmqr: C (m x n) like A; the reflectors are r x k with r = m (side L) or n (side R),
 *     0 <= k <= r, col-major lda >= max(1,r), lda*k; row-major lda >= max(1,k), r*lda; tau k. */
#include <lapacke.h>
#include "fuzz_common.h"

#define MAXN 40
#define MAXR 6

#define CALL4(t, name, ...)                                   \
  switch (t) {                                                \
    case 0: LAPACKE_s##name(__VA_ARGS__); break;              \
    case 1: LAPACKE_d##name(__VA_ARGS__); break;              \
    case 2: LAPACKE_c##name(__VA_ARGS__); break;              \
    default: LAPACKE_z##name(__VA_ARGS__); break;             \
  }

static lapack_int mx(lapack_int a, lapack_int b) { return a > b ? a : b; }
static lapack_int mn(lapack_int a, lapack_int b) { return a < b ? a : b; }

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int r = fz_int(&f, 7);
  int t = fz_int(&f, 4);
  size_t esz = fz_esz(t), rsz = fz_isf(t) ? 4 : 8;
  int isf = fz_isf(t);
  int col = !(fz_u8(&f) & 1);
  int layout = col ? LAPACK_COL_MAJOR : LAPACK_ROW_MAJOR;
  lapack_int m = fz_int(&f, MAXN + 1), n = fz_int(&f, MAXN + 1), nrhs = fz_int(&f, MAXR + 1);
  /* gels: 'T' for real types, 'C' for complex ones (LAPACKE ?gels contract) */
  char trans = fz_u8(&f) & 1 ? (t < 2 ? 'T' : 'C') : 'N';
  double rcond = fz_dbl(&f);
  lapack_int rank = 0;
  void *A = NULL, *B = NULL, *S = NULL, *T = NULL;
  lapack_int *jpvt = NULL;

  if (r <= 5) {
    lapack_int lda = (col ? mx(1, m) : mx(1, n)) + fz_int(&f, 3);
    A = fz_arr(&f, col ? (size_t)lda * n : (size_t)m * lda, esz, isf);
    lapack_int brows = mx(m, n);
    lapack_int ldb = (col ? mx(1, brows) : mx(1, nrhs)) + fz_int(&f, 3);
    switch (r) {
      case 0:
        B = fz_arr(&f, col ? (size_t)ldb * nrhs : (size_t)brows * ldb, esz, isf);
        CALL4(t, gels, layout, trans, m, n, nrhs, A, lda, B, ldb);
        break;
      case 1: case 2:
        B = fz_arr(&f, col ? (size_t)ldb * nrhs : (size_t)brows * ldb, esz, isf);
        S = fz_arr(&f, mn(m, n), rsz, isf);
        if (r == 1) { CALL4(t, gelsd, layout, m, n, nrhs, A, lda, B, ldb, S, rcond, &rank); }
        else { CALL4(t, gelss, layout, m, n, nrhs, A, lda, B, ldb, S, rcond, &rank); }
        break;
      case 3:
        B = fz_arr(&f, col ? (size_t)ldb * nrhs : (size_t)brows * ldb, esz, isf);
        jpvt = calloc(n ? n : 1, sizeof(lapack_int));
        /* jpvt on entry: nonzero marks a leading column (any value is legal) */
        for (lapack_int i = 0; i < n; i++) jpvt[i] = fz_u8(&f) & 1;
        CALL4(t, gelsy, layout, m, n, nrhs, A, lda, B, ldb, jpvt, rcond, &rank);
        break;
      default: {
        T = fz_arr(&f, mn(m, n), esz, isf);
        /* geqrf/gelqf go through the middle-level LAPACKE_?geqrf_work/?gelqf_work with a
         * caller-sized WORK. LAPACK contract (?GEQRF / ?GELQF): "LWORK >= max(1,N)" for geqrf and
         * "LWORK >= max(1,M)" for gelqf, WORK of dimension max(1,LWORK). The high-level
         * LAPACKE_?geqrf/?gelqf wrappers size WORK from the routine's own workspace query, which
         * returns 0 for geqrf with n=0 / gelqf with m=0; they then allocate 0 elements and the
         * routine writes WORK(1) (an upstream bug, dgeqrf.c:431 / zgelqf.c:455), which aborts every
         * libFuzzer run at once. m=0 and n=0 stay valid inputs here. */
        lapack_int lwork = r == 4 ? mx(1, n) : mx(1, m);
        void *W = fz_arr(&f, lwork, esz, isf);
        if (r == 4) { CALL4(t, geqrf_work, layout, m, n, A, lda, T, W, lwork); }
        else { CALL4(t, gelqf_work, layout, m, n, A, lda, T, W, lwork); }
        free(W);
        break;
      }
    }
  } else {
    char side = fz_u8(&f) & 1 ? 'R' : 'L';
    /* ormqr: trans 'T' (real); unmqr: trans 'C' (complex) */
    char tq = fz_u8(&f) & 1 ? (t < 2 ? 'T' : 'C') : 'N';
    lapack_int rr = side == 'L' ? m : n;
    lapack_int k = fz_int(&f, rr + 1);
    lapack_int lda = (col ? mx(1, rr) : mx(1, k)) + fz_int(&f, 3);
    lapack_int ldc = (col ? mx(1, m) : mx(1, n)) + fz_int(&f, 3);
    A = fz_arr(&f, col ? (size_t)lda * k : (size_t)rr * lda, esz, isf);
    T = fz_arr(&f, k, esz, isf);
    B = fz_arr(&f, col ? (size_t)ldc * n : (size_t)m * ldc, esz, isf);
    switch (t) {
      case 0: LAPACKE_sormqr(layout, side, tq, m, n, k, A, lda, T, B, ldc); break;
      case 1: LAPACKE_dormqr(layout, side, tq, m, n, k, A, lda, T, B, ldc); break;
      case 2: LAPACKE_cunmqr(layout, side, tq, m, n, k, A, lda, T, B, ldc); break;
      default: LAPACKE_zunmqr(layout, side, tq, m, n, k, A, lda, T, B, ldc); break;
    }
  }
  free(A); free(B); free(S); free(T); free(jpvt);
  return 0;
}
