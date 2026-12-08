#!/usr/bin/env bash
#
# mayhem/test.sh — RUN this repo's OWN functional test suite (already built by mayhem/build.sh).
# exit 0 = pass. EDIT per repo. PATCH-grade oracle: after an agent patches the source, the grader
# rebuilds (build.sh) then runs this. DELETE this file if the repo has no meaningful tests.
#
# IMPORTANT:
#  * Must assert BEHAVIOR/OUTPUT, not just exit status. The oracle has to check asserted values /
#    golden-output diffs / known-answer results — so a PATCH that "fixes" a bug by making the program
#    exit(0) (or any no-op) FAILS here. Running inputs and checking only "exit 0 / didn't crash" is
#    NOT a functional test (it's trivially reward-hackable) — use the project's real assertion suite.
#  * Do NOT build here — mayhem/build.sh already compiled the test suite (with the project's normal
#    flags). This script only RUNS the pre-built tests and reports counts. If the test runner is
#    missing, that's a build.sh bug — fail loudly rather than silently rebuilding.
#  * REQUIRED OUTPUT — a CTRF (https://ctrf.io) summary so Mayhem/the PATCH grader reads the counts:
#      - writes a CTRF JSON report to ${CTRF_REPORT:-$SRC/ctrf-report.json}, and
#      - prints a one-line `CTRF {...}` marker to stdout (same JSON, compact).
#    Only `results.summary` (with tests/passed/failed/pending/skipped/other) is required.
#    Use the emit_ctrf helper below; it computes tests = passed+failed+skipped and sets the exit
#    code (0 iff failed==0). Map your framework's output to passed/failed/skipped.
set -uo pipefail
[ -n "${SOURCE_DATE_EPOCH:-}" ] || unset SOURCE_DATE_EPOCH
: "${MAYHEM_JOBS:=$(nproc)}"   # build parallelism; env-overridable, falls back to nproc (use -j"$MAYHEM_JOBS")
cd "$SRC"

# emit_ctrf <tool> <passed> <failed> [skipped] [pending] [other]
# Writes a CTRF report (file + stdout `CTRF {...}` marker) and returns non-zero iff failed>0.
emit_ctrf() {
  local tool="$1" passed="$2" failed="$3" skipped="${4:-0}" pending="${5:-0}" other="${6:-0}"
  local tests=$(( passed + failed + skipped + pending + other ))
  cat > "${CTRF_REPORT:-$SRC/ctrf-report.json}" <<JSON
{
  "results": {
    "tool": { "name": "$tool" },
    "summary": {
      "tests": $tests,
      "passed": $passed,
      "failed": $failed,
      "pending": $pending,
      "skipped": $skipped,
      "other": $other
    }
  }
}
JSON
  printf 'CTRF {"results":{"tool":{"name":"%s"},"summary":{"tests":%d,"passed":%d,"failed":%d,"pending":%d,"skipped":%d,"other":%d}}}\n' \
    "$tool" "$tests" "$passed" "$failed" "$pending" "$skipped" "$other"
  [ "$failed" -eq 0 ]
}

# Upstream's `make tests` in this (NOFORTRAN) configuration, all built by build.sh with normal
# flags against a separate, unsanitized library in mayhem/out/test-src:
#  * utest/openblas_utest and utest/openblas_utest_ext (ctest.h framework: known-answer asserts on
#    BLAS/LAPACK results; each prints `RESULTS: N tests (P ok, F failed, S skipped)`), and
#  * ctest/x?cblat{1,2,3}, the CBLAS testers: level 1 prints `----- PASS -----` / `FAIL` per
#    routine; levels 2/3 (driven by ctest/?in2, ?in3) print `<routine> PASSED THE ...` per
#    routine and storage order, `FAILED`/`FATAL ERROR` on a wrong result, `END OF TESTS` at the end.
# Every missing binary, non-zero exit, missing summary line or FAIL line counts as a failure.
T="$SRC/mayhem/out/test-src"
export OPENBLAS_NUM_THREADS=1
passed=0 failed=0 skipped=0
fail() { echo "test.sh: $*" >&2; failed=$((failed + 1)); }

for ut in openblas_utest openblas_utest_ext; do
  bin="$T/utest/$ut"
  if [ ! -x "$bin" ]; then fail "$bin missing — mayhem/build.sh must build it"; continue; fi
  log="$(mktemp)"
  ( cd "$T/utest" && "./$ut" ) 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  line="$(grep -E '^RESULTS: [0-9]+ tests' "$log" | tail -1 || true)"
  rm -f "$log"
  if [ -z "$line" ]; then fail "no RESULTS line from $ut (rc=$rc)"; continue; fi
  ok=$(sed -E 's/.*\(([0-9]+) ok.*/\1/' <<<"$line")
  f=$(sed -E 's/.* ([0-9]+) failed.*/\1/' <<<"$line")
  sk=$(sed -E 's/.* ([0-9]+) skipped.*/\1/' <<<"$line")
  passed=$((passed + ok)) failed=$((failed + f)) skipped=$((skipped + sk))
  [ "$rc" -eq 0 ] || [ "$f" -gt 0 ] || fail "$ut exited $rc"
done

for p in s d c z; do
  for lvl in 1 2 3; do
    drv="x${p}cblat$lvl" bin="$T/ctest/x${p}cblat$lvl"
    if [ ! -x "$bin" ]; then fail "$bin missing — mayhem/build.sh must build it"; continue; fi
    log="$(mktemp)"
    if [ "$lvl" = 1 ]; then
      ( cd "$T/ctest" && "./$drv" ) 2>&1 | tee "$log"
    else
      ( cd "$T/ctest" && "./$drv" < "${p}in$lvl" ) 2>&1 | tee "$log"
    fi
    rc=${PIPESTATUS[0]}
    if [ "$lvl" = 1 ]; then
      ok=$(grep -c -- '----- PASS -----' "$log")
      bad=$(grep -cE '^ +FAIL$' "$log")
      done_ok=1   # level 1 has no end marker; a crash shows in rc
    else
      ok=$(grep -c ' PASSED THE ' "$log")
      bad=$(grep -cE 'FAILED|FATAL ERROR' "$log")
      done_ok=$(grep -c '^END OF TESTS' "$log")
    fi
    rm -f "$log"
    passed=$((passed + ok)) failed=$((failed + bad))
    [ "$ok" -gt 0 ] || fail "$drv: no passing routine reported"
    [ "$done_ok" -gt 0 ] || fail "$drv: did not run to completion"
    [ "$rc" -eq 0 ] || [ "$bad" -gt 0 ] || fail "$drv exited $rc"
  done
done

emit_ctrf "openblas-utest+ctest" "$passed" "$failed" "$skipped"
