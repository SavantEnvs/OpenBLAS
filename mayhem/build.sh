#!/usr/bin/env bash
#
# mayhem/build.sh — build OpenBLAS's fuzz harnesses and its own unit-test suite.
#
# 1) The library itself (BLAS + f2c-translated C LAPACK + LAPACKE + ReLAPACK), in-tree, with
#    $SANITIZER_FLAGS $DEBUG_FLAGS, portable C kernels (TARGET=GENERIC: instrumentable and
#    deterministic across hosts), single-threaded, static, no Fortran compiler needed.
#    Installed (headers + static lib) into mayhem/out/fuzz.
# 2) Each mayhem/harnesses/fuzz_*.c linked twice: libFuzzer binary + -standalone reproducer.
# 3) The upstream test suites (utest/openblas_utest, utest/openblas_utest_ext and the ctest CBLAS
#    testers x?cblat{1,2,3}) against a SEPARATE library build with
#    upstream's NORMAL flags, in mayhem/out/test-src (a copy of the working tree).
# All outputs live under mayhem/out/ (gitignored by mayhem/.gitignore). Re-running is
# incremental (make) and needs no network.
set -euo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH

: "${SANITIZER_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer}"
: "${DEBUG_FLAGS:=-g -gdwarf-3}"
: "${CC:=clang}" ; : "${CXX:=clang++}" ; : "${LIB_FUZZING_ENGINE:=-fsanitize=fuzzer}"
: "${MAYHEM_JOBS:=$(nproc)}"
: "${COVERAGE_FLAGS=}"
export SANITIZER_FLAGS DEBUG_FLAGS CC CXX LIB_FUZZING_ENGINE MAYHEM_JOBS COVERAGE_FLAGS

cd "$SRC"
OUT="$SRC/mayhem/out"
mkdir -p "$OUT"

# Common OpenBLAS make options (must be identical for build and install).
OPTS=(CC="$CC" HOSTCC="$CC" NOFORTRAN=1 NO_SHARED=1 USE_THREAD=0 USE_LOCKING=0
      TARGET=GENERIC DYNAMIC_ARCH=0 NO_AVX512=1 BUILD_RELAPACK=1)

# 1) sanitized library --------------------------------------------------------------------
# Coverage instrumentation for the library too (so the fuzzer sees its edges), when fuzzing.
COV="${LIB_FUZZING_ENGINE:+-fsanitize=fuzzer-no-link}"
# UBSan's -fsanitize=function is relaxed (only that check): OpenBLAS dispatches every level-3
# driver through function-pointer tables whose entries differ in pointer parameter types
# (e.g. cgemm_cc called as int(*)(blas_arg_t*, void*, void*, float*, float*, long) in
# driver/level3/gemm_batch_thread.c), which trips it on every call — benign by ABI.
# UBSan's pointer-overflow check is relaxed too: the f2c-translated LAPACK (lapack-netlib/SRC)
# rebases every array argument in its prologue (`a -= a_offset; --w;`), including the NULL
# pointers LAPACKE passes for arrays a job flag leaves unreferenced (e.g. vl in zgeev.c:531).
# ASan still checks every actual access; all other UBSan checks stay on and halting.
RELAX="-fno-sanitize=function,pointer-overflow"
LFLAGS="$SANITIZER_FLAGS $DEBUG_FLAGS $COV $RELAX"
# The three parts each append to the SAME archive (libopenblas_*.a); run them one after the
# other — in parallel their `ar` calls race and drop members.
for part in libs netlib re_lapack; do
  make -j"$MAYHEM_JOBS" "${OPTS[@]}" COMMON_OPT="-O1" CFLAGS="$LFLAGS" "$part"
done
make "${OPTS[@]}" COMMON_OPT="-O1" CFLAGS="$LFLAGS" PREFIX="$OUT/fuzz" install >/dev/null

# 2) harnesses ----------------------------------------------------------------------------
HFLAGS=(-I"$OUT/fuzz/include" -I"$SRC/relapack/inc" -I"$SRC/mayhem/harnesses")
LIB=("$OUT/fuzz/lib/libopenblas.a" -lm)
HS="$SANITIZER_FLAGS $DEBUG_FLAGS $RELAX"
$CXX $HS -c "$SRC/mayhem/lsan_off.cc" -o "$OUT/lsan_off.o"
$CC $HS -c "$STANDALONE_FUZZ_MAIN" -o "$OUT/standalone_main.o"
for h in "$SRC"/mayhem/harnesses/fuzz_*.c; do
  n="$(basename "$h" .c)"
  $CC $HS $COV -c "$h" "${HFLAGS[@]}" -o "$OUT/$n.o"
  $CXX $HS $LIB_FUZZING_ENGINE "$OUT/$n.o" "$OUT/lsan_off.o" "${LIB[@]}" -o "$SRC/$n"
  $CXX $HS $COV "$OUT/standalone_main.o" "$OUT/$n.o" "$OUT/lsan_off.o" "${LIB[@]}" \
       -o "$SRC/$n-standalone"
done

# 3) unit tests, normal flags, separate tree ----------------------------------------------
T="$OUT/test-src"
mkdir -p "$T"
# Copy the CURRENT working tree (incl. uncommitted edits, e.g. a PATCH) — tar keeps mtimes, so
# an unchanged file does not trigger a rebuild on re-run.
git ls-files -z --cached --others --exclude-standard -- . ':!mayhem' ':!.github' \
  | tar --null -cf - -T - | tar -xf - -C "$T"
# Same configuration as the fuzz build (incl. LAPACKE: utest's test_kernel_regress needs it).
TOPTS=(CC="$CC" HOSTCC="$CC" NOFORTRAN=1 NO_SHARED=1 USE_THREAD=0 TARGET=GENERIC DYNAMIC_ARCH=0
       NO_AVX512=1 CFLAGS="$COVERAGE_FLAGS")
for part in libs netlib; do
  make -C "$T" -j"$MAYHEM_JOBS" "${TOPTS[@]}" "$part"
done
# Upstream's `make tests` (root Makefile) without Fortran = utest (run_test: openblas_utest +
# openblas_utest_ext) and ctest (the C CBLAS testers x?cblat{1,2,3}). Build only; test.sh runs them.
make -C "$T/utest" "${TOPTS[@]}" openblas_utest openblas_utest_ext
make -C "$T/ctest" -j"$MAYHEM_JOBS" "${TOPTS[@]}" \
     xscblat1 xdcblat1 xccblat1 xzcblat1 xscblat2 xdcblat2 xccblat2 xzcblat2 \
     xscblat3 xdcblat3 xccblat3 xzcblat3
