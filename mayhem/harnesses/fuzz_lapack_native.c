/* OpenBLAS's own LAPACK re-implementations (interface/lapack/*.c, lapack/{getrf,getf2,getrs,
 * potrf,potf2,lauum,lauu2,trtri,trti2,trtrs,laswp}), called through their exported Fortran-ABI
 * symbols ?getrf_, ?getrs_, ?potrf_, ?potri_, ?trtri_, ?lauum_, ?trtrs_, ?laswp_.
 * Contract (LAPACK): A is lda x n with lda >= max(1,m) (m = n for square routines); B is
 * ldb x nrhs with ldb >= max(1,n); ipiv has min(m,n) entries. getrs gets the pivots produced
 * by getrf on the same matrix; laswp gets pivots in [1, lda] for rows k1..k2 (incx = +-1).
 * Sizes go up to 200 so the recursive/blocked paths (not only the unblocked kernels) run; the
 * fuzz bytes are stretched by a xorshift stream once exhausted. */
#include "fuzz_common.h"

typedef int bi;
#define DECL(p, T)                                                                         \
  extern void p##getrf_(bi *, bi *, T *, bi *, bi *, bi *);                                \
  extern void p##getrs_(char *, bi *, bi *, T *, bi *, bi *, T *, bi *, bi *);             \
  extern void p##potrf_(char *, bi *, T *, bi *, bi *);                                    \
  extern void p##potri_(char *, bi *, T *, bi *, bi *);                                    \
  extern void p##trtri_(char *, char *, bi *, T *, bi *, bi *);                            \
  extern void p##lauum_(char *, bi *, T *, bi *, bi *);                                    \
  extern void p##trtrs_(char *, char *, char *, bi *, bi *, T *, bi *, T *, bi *, bi *);   \
  extern void p##laswp_(bi *, T *, bi *, bi *, bi *, bi *, bi *);
DECL(s, float)
DECL(d, double)
DECL(c, float)
DECL(z, double)

#define MAXN 200
#define MAXR 8

static uint64_t g_seed;
static double next_val(fz_t *f) {
  if (f->n) return fz_dbl(f);
  g_seed ^= g_seed << 13; g_seed ^= g_seed >> 7; g_seed ^= g_seed << 17;
  return (double)((int64_t)(g_seed % 2001) - 1000) / 100.0;
}
static void *arr(fz_t *f, size_t n, int t) {
  size_t cnt = (n ? n : 1) * (t >= 2 ? 2 : 1);
  void *b = malloc(cnt * (fz_isf(t) ? 4 : 8));
  for (size_t i = 0; i < cnt; i++) {
    double v = next_val(f);
    if (fz_isf(t)) ((float *)b)[i] = (float)v; else ((double *)b)[i] = v;
  }
  return b;
}

#define CALL(t, name, ...)                                       \
  switch (t) {                                                   \
    case 0: s##name(__VA_ARGS__); break;                         \
    case 1: d##name(__VA_ARGS__); break;                         \
    case 2: c##name(__VA_ARGS__); break;                         \
    default: z##name(__VA_ARGS__); break;                        \
  }

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  fz_t f = {data, size};
  g_seed = 0x2545F4914F6CDD1Dull ^ size;
  for (size_t i = 0; i < size && i < 16; i++) g_seed = g_seed * 131 + data[i];
  if (!g_seed) g_seed = 1;
  int r = fz_int(&f, 7);
  int t = fz_int(&f, 4);
  char uplo = fz_u8(&f) & 1 ? 'U' : 'L';
  char diag = fz_u8(&f) & 1 ? 'U' : 'N';
  static const char TRS[3] = {'N', 'T', 'C'};
  char trans = TRS[fz_int(&f, 3)];
  bi n = fz_u8(&f); n = (n | (fz_u8(&f) << 8)) % (MAXN + 1);
  bi m = (r == 0 || r == 6) ? (bi)(fz_int(&f, 2) ? n : fz_u8(&f) % (MAXN + 1)) : n;
  bi nrhs = fz_int(&f, MAXR + 1);
  bi lda = (m ? m : 1) + fz_int(&f, 3), ldb = (n ? n : 1) + fz_int(&f, 3);
  bi info = 0;
  bi mn = m < n ? m : n;
  void *A = arr(&f, (size_t)lda * n, t);
  bi *ipiv = calloc(mn ? mn : 1, sizeof(bi));
  void *B = NULL;

  switch (r) {
    case 0: /* getrf, then getrs with its pivots when square */
      CALL(t, getrf_, &m, &n, A, &lda, ipiv, &info);
      if (m == n && info >= 0) {
        B = arr(&f, (size_t)ldb * nrhs, t);
        CALL(t, getrs_, &trans, &n, &nrhs, A, &lda, ipiv, B, &ldb, &info);
      }
      break;
    case 1: CALL(t, potrf_, &uplo, &n, A, &lda, &info); break;
    case 2:
      CALL(t, potrf_, &uplo, &n, A, &lda, &info);
      if (info == 0) CALL(t, potri_, &uplo, &n, A, &lda, &info);
      break;
    case 3: CALL(t, trtri_, &uplo, &diag, &n, A, &lda, &info); break;
    case 4: CALL(t, lauum_, &uplo, &n, A, &lda, &info); break;
    case 5:
      B = arr(&f, (size_t)ldb * nrhs, t);
      CALL(t, trtrs_, &uplo, &trans, &diag, &n, &nrhs, A, &lda, B, &ldb, &info);
      break;
    default: { /* laswp over the lda rows of A */
      bi rows = lda;
      bi k1 = 1 + fz_int(&f, rows), k2 = k1 + fz_int(&f, rows - k1 + 1);
      bi incx = fz_u8(&f) & 1 ? 1 : -1;
      free(ipiv);
      ipiv = malloc(sizeof(bi) * k2);
      for (bi i = 0; i < k2; i++) ipiv[i] = 1 + fz_int(&f, rows);
      CALL(t, laswp_, &n, A, &lda, &k1, &k2, ipiv, &incx);
      break;
    }
  }
  free(A); free(B); free(ipiv);
  return 0;
}
