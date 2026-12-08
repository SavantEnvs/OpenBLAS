/* Shared helpers for the OpenBLAS API harnesses.
 *
 * BLAS/LAPACK trust their caller for buffer sizes, so every harness allocates each array with
 * EXACTLY the size the routine's documented contract requires (on the heap, so ASan's redzones
 * sit right after the last legal element) and fills it from the fuzz bytes. Scalar arguments
 * (flags, dimensions, leading dimensions) are fuzzed freely within the contract: an invalid one
 * is reported through xerbla, which in OpenBLAS prints and returns. */
#ifndef FUZZ_COMMON_H
#define FUZZ_COMMON_H
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  const uint8_t *p;
  size_t n;
} fz_t;

static inline uint8_t fz_u8(fz_t *f) {
  if (f->n == 0) return 0;
  f->n--;
  return *f->p++;
}
/* integer in [0, mod) */
static inline int fz_int(fz_t *f, int mod) { return mod <= 0 ? 0 : (int)(fz_u8(f) % mod); }
/* a double built from the bytes: mostly small values, sometimes NaN/Inf/denormals/zeros */
static inline double fz_dbl(fz_t *f) {
  uint8_t k = fz_u8(f);
  switch (k & 15) {
    case 0: return 0.0;
    case 1: return 1.0;
    case 2: return -1.0;
    case 3: {
      double d; uint64_t u = 0;
      for (int i = 0; i < 8; i++) u = (u << 8) | fz_u8(f);
      memcpy(&d, &u, sizeof d);
      return d; /* any bit pattern: NaN, Inf, denormal */
    }
    default: return ((double)(int8_t)fz_u8(f)) / ((k >> 4) + 1);
  }
}
static inline float fz_flt(fz_t *f) { return (float)fz_dbl(f); }

/* heap array of n elements of size esz, filled with fuzz values; n==0 -> 1 element so the
 * pointer is valid (routines may read nothing from it). */
static inline void *fz_arr(fz_t *f, size_t n, size_t esz, int is_float) {
  size_t cnt = n ? n : 1;
  void *b = malloc(cnt * esz);
  if (!b) abort();
  size_t reals = cnt * esz / (is_float ? sizeof(float) : sizeof(double));
  for (size_t i = 0; i < reals; i++) {
    if (is_float) ((float *)b)[i] = fz_flt(f);
    else ((double *)b)[i] = fz_dbl(f);
  }
  return b;
}
/* element size and "is single precision" for type code 0=s 1=d 2=c 3=z */
static inline size_t fz_esz(int t) { return t == 0 ? 4 : t == 1 ? 8 : t == 2 ? 8 : 16; }
static inline int fz_isf(int t) { return t == 0 || t == 2; }
#endif
