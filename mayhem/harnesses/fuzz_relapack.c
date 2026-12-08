/* ReLAPACK recursive factorizations and solvers other than sytrf (that one is fuzz_relapack_sytrf):
 * RELAPACK_?{getrf,gbtrf,pbtrf,potrf,trtri,lauum}, ?sygst / ?hegst, {s,d}trsyl and ?tgsyl
 * (relapack/src/*.c and their recursive kernels).
 * Contract (the matching LAPACK routine's): every array is column-major with the documented
 * leading dimension; the harness allocates exactly ld*cols elements on the heap:
 *   getrf: A m x n, lda >= max(1,m), ipiv min(m,n);
 *   gbtrf: AB ldab x n, ldab >= 2kl+ku+1, ipiv min(m,n);
 *   pbtrf: AB ldab x n, ldab >= kd+1;
 *   potrf/trtri/lauum: A n x n, lda >= max(1,n);
 *   sygst/hegst: itype 1..3, A and B n x n (B is the Cholesky factor: only its triangle is read);
 *   trsyl: A m x m and B n x n upper quasi-triangular in Schur canonical form (DTRSYL: "A must
 *     be in Schur canonical form"), so 2x2 diagonal blocks never overlap — an input with two
 *     consecutive nonzero subdiagonal entries breaks the caller's contract and is rejected (-1);
 *     C m x n;
 *   tgsyl: (A,D) m x m and (B,E) n x n in generalized Schur form (A, B quasi-triangular as above,
 *     D, E upper triangular), C and F m x n, Work lWork elements (exactly the routine's own
 *     workspace-query answer, or a fuzzed size), iWork m+n+6 entries.
 * Not included: RELAPACK_{c,z}trsyl. With OpenBLAS's C LAPACK (NOFORTRAN) build,
 * relapack/relapack_config.h sets COMPLEX_FUNCTIONS_AS_ROUTINES 0, so relapack/src/{c,z}trsyl_rec2.c
 * call {c,z}ladiv_ as `doublecomplex zladiv_(x, y)` while lapack-netlib/SRC/zladiv.c defines
 * `void zladiv_(ret_val, x, y)`: the third argument is garbage and every call with m,n >= 1
 * crashes in zladiv (an ABI mismatch in the build, not a fuzzable code path). */
#include <relapack.h>
#include "fuzz_common.h"

#define MAXN 48

#define T4(t, s, d, c, z, ...)               \
  switch (t) {                               \
    case 0: s(__VA_ARGS__); break;           \
    case 1: d(__VA_ARGS__); break;           \
    case 2: c(__VA_ARGS__); break;           \
    default: z(__VA_ARGS__); break;          \
  }
#define R4(t, name, ...) \
  T4(t, RELAPACK_s##name, RELAPACK_d##name, RELAPACK_c##name, RELAPACK_z##name, __VA_ARGS__)

static blasint mx(blasint a, blasint b) { return a > b ? a : b; }
static blasint mn(blasint a, blasint b) { return a < b ? a : b; }

/* Schur canonical form check for a real k x k matrix: no two consecutive nonzero
 * subdiagonal entries (2x2 blocks cannot overlap). */
static int quasi_ok(const void *M, blasint ld, blasint k, int t) {
  for (blasint i = 0; i + 2 < k; i++) {
    double a, b;
    if (t == 0) { a = ((const float *)M)[(i + 1) + ld * i]; b = ((const float *)M)[(i + 2) + ld * (i + 1)]; }
    else { a = ((const double *)M)[(i + 1) + ld * i]; b = ((const double *)M)[(i + 2) + ld * (i + 1)]; }
    if (a != 0 && b != 0) return 0;
  }
  return 1;
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int r = fz_int(&f, 9);
  int t = fz_int(&f, 4);
  if (r == 7) t &= 1; /* trsyl: real types only (see header) */
  size_t esz = fz_esz(t);
  int isf = fz_isf(t), cplx = t >= 2;
  char uplo = fz_u8(&f) & 1 ? 'U' : 'L';
  char diag = fz_u8(&f) & 1 ? 'U' : 'N';
  blasint m = fz_int(&f, MAXN + 1), n = fz_int(&f, MAXN + 1);
  blasint info = 0;
  void *A = NULL, *B = NULL, *C = NULL, *D = NULL, *E = NULL, *F = NULL, *W = NULL;
  blasint *ip = NULL;
  int ret = 0;

  switch (r) {
    case 0: { /* getrf */
      blasint lda = mx(1, m) + fz_int(&f, 3);
      A = fz_arr(&f, (size_t)lda * n, esz, isf);
      ip = calloc(mx(1, mn(m, n)), sizeof(blasint));
      R4(t, getrf, &m, &n, A, &lda, ip, &info);
      break;
    }
    case 1: { /* gbtrf */
      blasint kl = fz_int(&f, 9), ku = fz_int(&f, 9);
      blasint ldab = 2 * kl + ku + 1 + fz_int(&f, 3);
      A = fz_arr(&f, (size_t)ldab * n, esz, isf);
      ip = calloc(mx(1, mn(m, n)), sizeof(blasint));
      R4(t, gbtrf, &m, &n, &kl, &ku, A, &ldab, ip, &info);
      break;
    }
    case 2: { /* pbtrf */
      blasint kd = fz_int(&f, 9);
      blasint ldab = kd + 1 + fz_int(&f, 3);
      A = fz_arr(&f, (size_t)ldab * n, esz, isf);
      R4(t, pbtrf, &uplo, &n, &kd, A, &ldab, &info);
      break;
    }
    case 3: case 4: case 5: { /* potrf, trtri, lauum */
      blasint lda = mx(1, n) + fz_int(&f, 3);
      A = fz_arr(&f, (size_t)lda * n, esz, isf);
      if (r == 3) { R4(t, potrf, &uplo, &n, A, &lda, &info); }
      else if (r == 4) { R4(t, trtri, &uplo, &diag, &n, A, &lda, &info); }
      else { R4(t, lauum, &uplo, &n, A, &lda, &info); }
      break;
    }
    case 6: { /* sygst / hegst */
      blasint itype = 1 + fz_int(&f, 3);
      blasint lda = mx(1, n) + fz_int(&f, 3), ldb = mx(1, n) + fz_int(&f, 3);
      A = fz_arr(&f, (size_t)lda * n, esz, isf);
      B = fz_arr(&f, (size_t)ldb * n, esz, isf);
      T4(t, RELAPACK_ssygst, RELAPACK_dsygst, RELAPACK_chegst, RELAPACK_zhegst,
         &itype, &uplo, &n, A, &lda, B, &ldb, &info);
      break;
    }
    case 7: { /* trsyl (real) */
      char ta = fz_u8(&f) & 1 ? 'T' : 'N', tb = fz_u8(&f) & 1 ? 'T' : 'N';
      blasint isgn = fz_u8(&f) & 1 ? 1 : -1;
      blasint lda = mx(1, m) + fz_int(&f, 3), ldb = mx(1, n) + fz_int(&f, 3);
      blasint ldc = mx(1, m) + fz_int(&f, 3);
      A = fz_arr(&f, (size_t)lda * m, esz, isf);
      B = fz_arr(&f, (size_t)ldb * n, esz, isf);
      C = fz_arr(&f, (size_t)ldc * n, esz, isf);
      if (!quasi_ok(A, lda, m, t) || !quasi_ok(B, ldb, n, t)) { ret = -1; break; }
      double scale[2] = {0, 0};
      if (t == 0) RELAPACK_strsyl(&ta, &tb, &isgn, &m, &n, A, &lda, B, &ldb, C, &ldc, (float *)scale, &info);
      else RELAPACK_dtrsyl(&ta, &tb, &isgn, &m, &n, A, &lda, B, &ldb, C, &ldc, scale, &info);
      break;
    }
    default: { /* tgsyl */
      char tr = fz_u8(&f) & 1 ? (cplx ? 'C' : 'T') : 'N';
      blasint ijob = fz_int(&f, 5);
      blasint lda = mx(1, m) + fz_int(&f, 2), ldb = mx(1, n) + fz_int(&f, 2);
      blasint ldc = mx(1, m) + fz_int(&f, 2), ldd = mx(1, m) + fz_int(&f, 2);
      blasint lde = mx(1, n) + fz_int(&f, 2), ldf = mx(1, m) + fz_int(&f, 2);
      int wmode = fz_int(&f, 3);
      A = fz_arr(&f, (size_t)lda * m, esz, isf);
      B = fz_arr(&f, (size_t)ldb * n, esz, isf);
      C = fz_arr(&f, (size_t)ldc * n, esz, isf);
      D = fz_arr(&f, (size_t)ldd * m, esz, isf);
      E = fz_arr(&f, (size_t)lde * n, esz, isf);
      F = fz_arr(&f, (size_t)ldf * n, esz, isf);
      if (!cplx && (!quasi_ok(A, lda, m, t) || !quasi_ok(B, ldb, n, t))) { ret = -1; break; }
      ip = calloc((size_t)m + n + 6, sizeof(blasint));
      double scale[2] = {0, 0}, dif[2] = {0, 0}, q[4] = {0, 0, 0, 0};
      blasint lwork;
      if (wmode == 0) {
        blasint m1 = -1;
        T4(t, RELAPACK_stgsyl, RELAPACK_dtgsyl, RELAPACK_ctgsyl, RELAPACK_ztgsyl, &tr, &ijob, &m,
           &n, A, &lda, B, &ldb, C, &ldc, D, &ldd, E, &lde, F, &ldf, (void *)scale, (void *)dif,
           (void *)q, &m1, ip, &info);
        double v = isf ? (double)((float *)q)[0] : q[0];
        if (info != 0 || !(v >= 1) || v > 1e7) break;
        lwork = (blasint)v;
      } else if (wmode == 1) {
        lwork = 1;
      } else {
        lwork = mx(1, 2 * m * n) + fz_int(&f, 4);
      }
      W = fz_arr(&f, (size_t)lwork, esz, isf);
      info = 0;
      T4(t, RELAPACK_stgsyl, RELAPACK_dtgsyl, RELAPACK_ctgsyl, RELAPACK_ztgsyl, &tr, &ijob, &m, &n,
         A, &lda, B, &ldb, C, &ldc, D, &ldd, E, &lde, F, &ldf, (void *)scale, (void *)dif, W,
         &lwork, ip, &info);
      break;
    }
  }
  free(A); free(B); free(C); free(D); free(E); free(F); free(W); free(ip);
  return ret;
}
