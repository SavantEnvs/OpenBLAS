/* LAPACKE linear-system drivers: LAPACKE_?{gesv,posv,sysv,hesv,trtrs,gbsv,pbsv,gtsv,ptsv}.
 * Reaches lapack-netlib/LAPACKE (the *_nancheck input checks and the row-major *_trans
 * conversions), the C LAPACK solvers, and OpenBLAS's native getrf/getrs/potrf.
 * Buffers follow the LAPACKE contract for the chosen layout exactly:
 *   square A: lda >= max(1,n), lda*n elements (both layouts);
 *   B: col-major ldb >= max(1,n), ldb*nrhs; row-major ldb >= max(1,nrhs), n*ldb;
 *   band (gbsv, rows = 2kl+ku+1; pbsv, rows = kd+1): col-major ldab >= rows, ldab*n;
 *     row-major ldab >= max(1,n), rows*ldab. */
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
  int r = fz_int(&f, 9);
  int t = fz_int(&f, 4);
  if (r == 3 && t < 2) t += 2; /* hesv: complex only */
  size_t esz = fz_esz(t), rsz = fz_isf(t) ? 4 : 8;
  int isf = fz_isf(t);
  int layout = fz_u8(&f) & 1 ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
  char uplo = fz_u8(&f) & 1 ? 'U' : 'L';
  static const char TRS[3] = {'N', 'T', 'C'};
  char trans = TRS[fz_int(&f, 3)];
  char diag = fz_u8(&f) & 1 ? 'U' : 'N';
  lapack_int n = fz_int(&f, MAXN + 1), nrhs = fz_int(&f, MAXR + 1);
  lapack_int n1 = n ? n : 1;
  lapack_int lda = n1 + fz_int(&f, 3);
  lapack_int ldb = (layout == LAPACK_COL_MAJOR ? n1 : (nrhs ? nrhs : 1)) + fz_int(&f, 3);
  size_t nb = layout == LAPACK_COL_MAJOR ? (size_t)ldb * nrhs : (size_t)n * ldb;
  lapack_int *ipiv = calloc(n1, sizeof(lapack_int));
  void *B, *A = NULL, *D = NULL, *E = NULL, *F = NULL;

  switch (r) {
    case 0: case 1: case 2: case 3: case 4:
      A = fz_arr(&f, (size_t)lda * n, esz, isf);
      B = fz_arr(&f, nb, esz, isf);
      if (r == 0) { CALL4(t, gesv, layout, n, nrhs, A, lda, ipiv, B, ldb); }
      else if (r == 1) { CALL4(t, posv, layout, uplo, n, nrhs, A, lda, B, ldb); }
      else if (r == 2) { CALL4(t, sysv, layout, uplo, n, nrhs, A, lda, ipiv, B, ldb); }
      else if (r == 3) {
        if (t == 2) LAPACKE_chesv(layout, uplo, n, nrhs, A, lda, ipiv, B, ldb);
        else LAPACKE_zhesv(layout, uplo, n, nrhs, A, lda, ipiv, B, ldb);
      } else { CALL4(t, trtrs, layout, uplo, trans, diag, n, nrhs, A, lda, B, ldb); }
      break;
    case 5: case 6: {
      lapack_int kl = fz_int(&f, 5), ku = fz_int(&f, 5);
      lapack_int rows = (r == 5) ? 2 * kl + ku + 1 : kl + 1; /* pbsv: kd = kl */
      lapack_int ldab = (layout == LAPACK_COL_MAJOR ? rows : n1) + fz_int(&f, 3);
      size_t nab = layout == LAPACK_COL_MAJOR ? (size_t)ldab * n : (size_t)rows * ldab;
      A = fz_arr(&f, nab, esz, isf);
      B = fz_arr(&f, nb, esz, isf);
      if (r == 5) { CALL4(t, gbsv, layout, n, kl, ku, nrhs, A, ldab, ipiv, B, ldb); }
      else { CALL4(t, pbsv, layout, uplo, n, kl, nrhs, A, ldab, B, ldb); }
      break;
    }
    case 7: /* gtsv: dl (n-1), d (n), du (n-1) */
      D = fz_arr(&f, n > 1 ? n - 1 : 0, esz, isf);
      E = fz_arr(&f, n, esz, isf);
      F = fz_arr(&f, n > 1 ? n - 1 : 0, esz, isf);
      B = fz_arr(&f, nb, esz, isf);
      CALL4(t, gtsv, layout, n, nrhs, D, E, F, B, ldb);
      break;
    default: /* ptsv: d real (n), e (n-1) */
      D = fz_arr(&f, n, rsz, isf);
      E = fz_arr(&f, n > 1 ? n - 1 : 0, esz, isf);
      B = fz_arr(&f, nb, esz, isf);
      CALL4(t, ptsv, layout, n, nrhs, D, E, B, ldb);
      break;
  }
  free(A); free(B); free(D); free(E); free(F); free(ipiv);
  return 0;
}
