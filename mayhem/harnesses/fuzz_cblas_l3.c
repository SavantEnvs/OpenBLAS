/* CBLAS level 3: cblas_?{gemm,symm,syrk,syr2k,trmm,trsm,gemmt} and cblas_{c,z}{hemm,herk,her2k}
 * (interface/*.c, driver/level3, kernel/generic packing + kernels).
 * Every matrix is allocated exactly per the CBLAS contract for the chosen order: for a stored
 * matrix of R rows x C cols, col-major needs ld >= max(1,R) and ld*C elements, row-major
 * ld >= max(1,C) and R*ld elements. Stored shape of op(X)=r x c is (c x r) when transposed. */
#include <cblas.h>
#include "fuzz_common.h"

#define MAXD 48

typedef struct { int ld; size_t cnt; } shape_t;

static shape_t mat(fz_t *f, enum CBLAS_ORDER o, int tr, int r, int c) {
  int R = tr ? c : r, C = tr ? r : c;
  shape_t s;
  int lead = (o == CblasColMajor) ? R : C;
  s.ld = (lead ? lead : 1) + fz_int(f, 3);
  s.cnt = (o == CblasColMajor) ? (size_t)s.ld * C : (size_t)R * s.ld;
  return s;
}

#define L3(t, name, ARGS)                                         \
  switch (t) {                                                    \
    case 0: cblas_s##name ARGS(fa, fb); break;                    \
    case 1: cblas_d##name ARGS(da, db); break;                    \
    case 2: cblas_c##name ARGS(ca, cb); break;                    \
    default: cblas_z##name ARGS(za, zb); break;                   \
  }
#define A_GEMM(al, be) (o, ta, tb, m, n, k, al, A, sa.ld, B, sb.ld, be, C, sc.ld)
#define A_SYMM(al, be) (o, side, uplo, m, n, al, A, sa.ld, B, sb.ld, be, C, sc.ld)
#define A_SYRK(al, be) (o, uplo, ta, n, k, al, A, sa.ld, be, C, sc.ld)
#define A_SYR2K(al, be) (o, uplo, ta, n, k, al, A, sa.ld, B, sb.ld, be, C, sc.ld)
#define A_TRMM(al, be) (o, side, uplo, ta, diag, m, n, al, A, sa.ld, B, sb.ld)
#define A_GEMMT(al, be) (o, uplo, ta, tb, n, k, al, A, sa.ld, B, sb.ld, be, C, sc.ld)

static const enum CBLAS_TRANSPOSE TR[4] = {CblasNoTrans, CblasTrans, CblasConjTrans, CblasConjNoTrans};
static int is_tr(enum CBLAS_TRANSPOSE t) { return t == CblasTrans || t == CblasConjTrans; }

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  int r = fz_int(&f, 10);
  int t = fz_int(&f, 4);
  if (r >= 7 && t < 2) t += 2; /* hemm/herk/her2k: complex only */
  size_t esz = fz_esz(t);
  int isf = fz_isf(t);
  enum CBLAS_ORDER o = fz_u8(&f) & 1 ? CblasRowMajor : CblasColMajor;
  enum CBLAS_SIDE side = fz_u8(&f) & 1 ? CblasRight : CblasLeft;
  enum CBLAS_UPLO uplo = fz_u8(&f) & 1 ? CblasLower : CblasUpper;
  enum CBLAS_DIAG diag = fz_u8(&f) & 1 ? CblasUnit : CblasNonUnit;
  enum CBLAS_TRANSPOSE ta = TR[fz_int(&f, t >= 2 ? 4 : 3)], tb = TR[fz_int(&f, t >= 2 ? 4 : 3)];
  int m = fz_int(&f, MAXD + 1), n = fz_int(&f, MAXD + 1), k = fz_int(&f, MAXD + 1);
  double da = fz_dbl(&f), db = fz_dbl(&f), za[2] = {da, fz_dbl(&f)}, zb[2] = {db, fz_dbl(&f)};
  float fa = (float)da, fb = (float)db, ca[2] = {fa, (float)za[1]}, cb[2] = {fb, (float)zb[1]};
  shape_t sa = {1, 0}, sb = {1, 0}, sc = {1, 0};
  int ka = side == CblasLeft ? m : n;

  switch (r) {
    case 0: sa = mat(&f, o, is_tr(ta), m, k); sb = mat(&f, o, is_tr(tb), k, n); sc = mat(&f, o, 0, m, n); break;
    case 1: case 7: sa = mat(&f, o, 0, ka, ka); sb = mat(&f, o, 0, m, n); sc = mat(&f, o, 0, m, n); break;
    case 2: case 8: sa = mat(&f, o, is_tr(ta), n, k); sc = mat(&f, o, 0, n, n); break;
    case 3: case 9: sa = mat(&f, o, is_tr(ta), n, k); sb = mat(&f, o, is_tr(ta), n, k); sc = mat(&f, o, 0, n, n); break;
    case 4: case 5: sa = mat(&f, o, 0, ka, ka); sb = mat(&f, o, 0, m, n); break;
    default: sa = mat(&f, o, is_tr(ta), n, k); sb = mat(&f, o, is_tr(tb), k, n); sc = mat(&f, o, 0, n, n); break;
  }
  void *A = fz_arr(&f, sa.cnt, esz, isf), *B = fz_arr(&f, sb.cnt, esz, isf), *C = fz_arr(&f, sc.cnt, esz, isf);

  switch (r) {
    case 0: L3(t, gemm, A_GEMM); break;
    case 1: L3(t, symm, A_SYMM); break;
    case 2: L3(t, syrk, A_SYRK); break;
    case 3: L3(t, syr2k, A_SYR2K); break;
    case 4: L3(t, trmm, A_TRMM); break;
    case 5: L3(t, trsm, A_TRMM); break;
    case 6: L3(t, gemmt, A_GEMMT); break;
    case 7:
      if (t == 2) cblas_chemm A_SYMM(ca, cb); else cblas_zhemm A_SYMM(za, zb);
      break;
    case 8:
      if (t == 2) cblas_cherk A_SYRK(fa, fb); else cblas_zherk A_SYRK(da, db);
      break;
    default:
      if (t == 2) cblas_cher2k A_SYR2K(ca, fb); else cblas_zher2k A_SYR2K(za, db);
      break;
  }
  free(A); free(B); free(C);
  return 0;
}
