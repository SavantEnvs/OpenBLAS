/* LAPACKE packed and rectangular-full-packed (RFP) storage routines:
 *   packed:  LAPACKE_?{pptrf,pptri,pptrs,ppsv,sptrf,spsv,tptri}, LAPACKE_{c,z}hpsv;
 *   RFP:     LAPACKE_?{pftrf,pftri,pftrs};
 *   format conversions: LAPACKE_?{tpttf,tfttp,tfttr,trttf}.
 * Reaches the LAPACKE packed/RFP nanchecks and row-major conversions (?pp_trans, ?tp_trans,
 * ?pf_trans/?tf_trans) and the C LAPACK packed/RFP kernels.
 * Contract: a packed (AP) or RFP (ARF) array of order n holds exactly n(n+1)/2 elements in both
 * layouts; ipiv n entries; B: col-major ldb >= max(1,n), ldb*nrhs, row-major ldb >= max(1,nrhs),
 * n*ldb; a full n x n A: lda >= max(1,n), lda*n. Every buffer is allocated at exactly that size. */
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

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int r = fz_int(&f, 15);
  int t = fz_int(&f, 4);
  if (r == 7 && t < 2) t += 2; /* hpsv: complex only */
  size_t esz = fz_esz(t);
  int isf = fz_isf(t);
  int col = !(fz_u8(&f) & 1);
  int layout = col ? LAPACK_COL_MAJOR : LAPACK_ROW_MAJOR;
  char uplo = fz_u8(&f) & 1 ? 'U' : 'L';
  char diag = fz_u8(&f) & 1 ? 'U' : 'N';
  /* RFP transr: 'N', or 'T' for real / 'C' for complex types */
  char transr = fz_u8(&f) & 1 ? (t < 2 ? 'T' : 'C') : 'N';
  lapack_int n = fz_int(&f, MAXN + 1), nrhs = fz_int(&f, MAXR + 1);
  lapack_int n1 = n ? n : 1;
  size_t np = (size_t)n * (n + 1) / 2;
  lapack_int ldb = (col ? n1 : (nrhs ? nrhs : 1)) + fz_int(&f, 3);
  size_t nb = col ? (size_t)ldb * nrhs : (size_t)n * ldb;
  lapack_int lda = n1 + fz_int(&f, 3);
  void *P = fz_arr(&f, np, esz, isf), *B = NULL, *A = NULL, *Q = NULL;
  lapack_int *ipiv = calloc(n1, sizeof(lapack_int));

  switch (r) {
    case 0: CALL4(t, pptrf, layout, uplo, n, P); break;
    case 1: CALL4(t, pptri, layout, uplo, n, P); break;
    case 2: B = fz_arr(&f, nb, esz, isf); CALL4(t, pptrs, layout, uplo, n, nrhs, P, B, ldb); break;
    case 3: B = fz_arr(&f, nb, esz, isf); CALL4(t, ppsv, layout, uplo, n, nrhs, P, B, ldb); break;
    case 4: CALL4(t, sptrf, layout, uplo, n, P, ipiv); break;
    case 5: B = fz_arr(&f, nb, esz, isf); CALL4(t, spsv, layout, uplo, n, nrhs, P, ipiv, B, ldb); break;
    case 6: CALL4(t, tptri, layout, uplo, diag, n, P); break;
    case 7:
      B = fz_arr(&f, nb, esz, isf);
      if (t == 2) LAPACKE_chpsv(layout, uplo, n, nrhs, P, ipiv, B, ldb);
      else LAPACKE_zhpsv(layout, uplo, n, nrhs, P, ipiv, B, ldb);
      break;
    case 8: CALL4(t, pftrf, layout, transr, uplo, n, P); break;
    case 9: CALL4(t, pftri, layout, transr, uplo, n, P); break;
    case 10: B = fz_arr(&f, nb, esz, isf); CALL4(t, pftrs, layout, transr, uplo, n, nrhs, P, B, ldb); break;
    case 11: Q = fz_arr(&f, np, esz, isf); CALL4(t, tpttf, layout, transr, uplo, n, P, Q); break;
    case 12: Q = fz_arr(&f, np, esz, isf); CALL4(t, tfttp, layout, transr, uplo, n, P, Q); break;
    case 13: A = fz_arr(&f, (size_t)lda * n, esz, isf); CALL4(t, tfttr, layout, transr, uplo, n, P, A, lda); break;
    default: A = fz_arr(&f, (size_t)lda * n, esz, isf); CALL4(t, trttf, layout, transr, uplo, n, A, lda, P); break;
  }
  free(P); free(B); free(A); free(Q); free(ipiv);
  return 0;
}
