/* LAPACKE eigenvalue / SVD drivers: LAPACKE_{s,d}{syev,syevd,geev,gesvd,gesdd},
 * LAPACKE_{c,z}{heev,heevd,geev,gesvd,gesdd}. Reaches the netlib symmetric (steqr, sterf,
 * stedc), nonsymmetric (gehrd, hseqr, laqr0-5, trevc) and SVD (gebrd, bdsqr, bdsdc) code plus
 * the LAPACKE nancheck / row-major transposition wrappers.
 * Contract: A is m x n, lda >= max(1, m) col-major / >= max(1, n) row-major; eigen/singular
 * value arrays have n / min(m,n) entries; gesvd superb min(m,n)-1. Output vector matrices
 * (vl/vr/u/vt) are allocated as ld x ld with ld = max(1, m, n), and that ld is passed, which
 * satisfies every job/layout combination. */
#include <lapacke.h>
#include "fuzz_common.h"

#define MAXD 32

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int r = fz_int(&f, 5);
  int t = fz_int(&f, 4);
  int cplx = t >= 2;
  size_t esz = fz_esz(t), rsz = fz_isf(t) ? 4 : 8;
  int isf = fz_isf(t);
  int layout = fz_u8(&f) & 1 ? LAPACK_ROW_MAJOR : LAPACK_COL_MAJOR;
  char jobz = fz_u8(&f) & 1 ? 'V' : 'N';
  char uplo = fz_u8(&f) & 1 ? 'U' : 'L';
  char jobl = fz_u8(&f) & 1 ? 'V' : 'N', jobr = fz_u8(&f) & 1 ? 'V' : 'N';
  static const char JU[4] = {'A', 'S', 'O', 'N'};
  char jobu = JU[fz_int(&f, 4)], jobvt = JU[fz_int(&f, 4)];
  if (jobu == 'O' && jobvt == 'O') jobvt = 'N'; /* not both 'O' (contract) */
  lapack_int n = fz_int(&f, MAXD + 1);
  lapack_int m = (r >= 3) ? fz_int(&f, MAXD + 1) : n;
  lapack_int lead = layout == LAPACK_COL_MAJOR ? m : n, other = layout == LAPACK_COL_MAJOR ? n : m;
  lapack_int lda = (lead ? lead : 1) + fz_int(&f, 3);
  lapack_int big = m > n ? m : n, mn = m < n ? m : n;
  lapack_int ld = big ? big : 1;
  void *A = fz_arr(&f, (size_t)lda * other, esz, isf);
  void *W = calloc(ld, esz), *W2 = calloc(ld, esz);
  void *V1 = calloc((size_t)ld * ld, esz), *V2 = calloc((size_t)ld * ld, esz);
  void *S = calloc(ld, rsz), *SB = calloc(mn > 1 ? mn - 1 : 1, rsz);

  switch (r) {
    case 0: /* syev / heev */
      if (t == 0) LAPACKE_ssyev(layout, jobz, uplo, n, A, lda, W);
      else if (t == 1) LAPACKE_dsyev(layout, jobz, uplo, n, A, lda, W);
      else if (t == 2) LAPACKE_cheev(layout, jobz, uplo, n, A, lda, S);
      else LAPACKE_zheev(layout, jobz, uplo, n, A, lda, S);
      break;
    case 1: /* syevd / heevd */
      if (t == 0) LAPACKE_ssyevd(layout, jobz, uplo, n, A, lda, W);
      else if (t == 1) LAPACKE_dsyevd(layout, jobz, uplo, n, A, lda, W);
      else if (t == 2) LAPACKE_cheevd(layout, jobz, uplo, n, A, lda, S);
      else LAPACKE_zheevd(layout, jobz, uplo, n, A, lda, S);
      break;
    case 2: /* geev */
      if (t == 0) LAPACKE_sgeev(layout, jobl, jobr, n, A, lda, W, W2, V1, ld, V2, ld);
      else if (t == 1) LAPACKE_dgeev(layout, jobl, jobr, n, A, lda, W, W2, V1, ld, V2, ld);
      else if (t == 2) LAPACKE_cgeev(layout, jobl, jobr, n, A, lda, W, V1, ld, V2, ld);
      else LAPACKE_zgeev(layout, jobl, jobr, n, A, lda, W, V1, ld, V2, ld);
      break;
    case 3: /* gesvd */
      if (t == 0) LAPACKE_sgesvd(layout, jobu, jobvt, m, n, A, lda, S, V1, ld, V2, ld, SB);
      else if (t == 1) LAPACKE_dgesvd(layout, jobu, jobvt, m, n, A, lda, S, V1, ld, V2, ld, SB);
      else if (t == 2) LAPACKE_cgesvd(layout, jobu, jobvt, m, n, A, lda, S, V1, ld, V2, ld, SB);
      else LAPACKE_zgesvd(layout, jobu, jobvt, m, n, A, lda, S, V1, ld, V2, ld, SB);
      break;
    default: /* gesdd */
      if (t == 0) LAPACKE_sgesdd(layout, jobu, m, n, A, lda, S, V1, ld, V2, ld);
      else if (t == 1) LAPACKE_dgesdd(layout, jobu, m, n, A, lda, S, V1, ld, V2, ld);
      else if (t == 2) LAPACKE_cgesdd(layout, jobu, m, n, A, lda, S, V1, ld, V2, ld);
      else LAPACKE_zgesdd(layout, jobu, m, n, A, lda, S, V1, ld, V2, ld);
      break;
  }
  (void)cplx;
  free(A); free(W); free(W2); free(V1); free(V2); free(S); free(SB);
  return 0;
}
