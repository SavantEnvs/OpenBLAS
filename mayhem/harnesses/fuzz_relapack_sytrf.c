/* ReLAPACK symmetric/Hermitian indefinite factorizations (relapack/src/*sytrf*.c, *hetrf*.c and
 * their *_rec2 kernels): RELAPACK_{s,d,c,z}sytrf, RELAPACK_{c,z}hetrf and the _rook variants.
 * Contract (LAPACK ?SYTRF): A is lda x n with lda >= max(1,n), ipiv has n entries, Work has
 * lWork elements; lWork == -1 is a workspace query returning the size in Work[0]. The harness
 * either sizes Work from the routine's own query answer, or passes a fuzzed lWork with a buffer
 * of exactly that many elements. */
#include <relapack.h>
#include "fuzz_common.h"

#define MAXN 64

typedef void (*trf_fn)(const char *, const blasint *, void *, const blasint *, blasint *, void *,
                       const blasint *, blasint *);
static const struct { trf_fn fn; int t; } FN[] = {
  {(trf_fn)RELAPACK_ssytrf, 0}, {(trf_fn)RELAPACK_dsytrf, 1}, {(trf_fn)RELAPACK_csytrf, 2},
  {(trf_fn)RELAPACK_zsytrf, 3}, {(trf_fn)RELAPACK_chetrf, 2}, {(trf_fn)RELAPACK_zhetrf, 3},
  {(trf_fn)RELAPACK_ssytrf_rook, 0}, {(trf_fn)RELAPACK_dsytrf_rook, 1},
  {(trf_fn)RELAPACK_csytrf_rook, 2}, {(trf_fn)RELAPACK_zsytrf_rook, 3},
  {(trf_fn)RELAPACK_chetrf_rook, 2}, {(trf_fn)RELAPACK_zhetrf_rook, 3},
};

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int r = fz_int(&f, sizeof FN / sizeof FN[0]);
  int t = FN[r].t;
  size_t esz = fz_esz(t);
  char uplo = fz_u8(&f) & 1 ? 'U' : 'L';
  blasint n = fz_int(&f, MAXN + 1);
  blasint lda = (n ? n : 1) + fz_int(&f, 3);
  int wmode = fz_int(&f, 4);
  blasint info = 0;
  blasint lwork;
  if (wmode == 0) {
    /* workspace query, then exactly the size the routine asked for */
    double q[2] = {0, 0};
    blasint m1 = -1;
    FN[r].fn(&uplo, &n, q, &lda, NULL, q, &m1, &info);
    double v = fz_isf(t) ? (double)((float *)q)[0] : q[0];
    if (info != 0 || !(v >= 1) || v > 1e7) return 0;
    lwork = (blasint)v;
  } else if (wmode == 1) {
    lwork = 1;
  } else if (wmode == 2) {
    lwork = n ? n : 1;
  } else {
    lwork = (n ? n : 1) * (1 + fz_int(&f, 33));
  }
  void *A = fz_arr(&f, (size_t)lda * n, esz, fz_isf(t));
  blasint *ipiv = calloc(n ? n : 1, sizeof(blasint));
  void *W = fz_arr(&f, (size_t)lwork, esz, fz_isf(t));
  info = 0;
  FN[r].fn(&uplo, &n, A, &lda, ipiv, W, &lwork, &info);
  free(A); free(ipiv); free(W);
  return 0;
}
