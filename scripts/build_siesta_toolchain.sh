#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
#
# Build the native compilation toolchain required by SIESTA-QCOMP/EmbASI
# without root and without a package manager.
#
# The script installs, under a dedicated prefix:
#
#   OpenMPI 4.1.6      mpicc/mpicxx/mpifort/mpirun with the mpi_f08 module
#                      (SIESTA_MPI_INTERFACES=f08, used by SIESTA and the
#                      parallel-NetCDF probe)
#   OpenBLAS 0.3.28    shared BLAS + LAPACK
#   ScaLAPACK 2.2.0    shared, linked against OpenMPI + OpenBLAS
#   FFTW 3.3.10        double precision, shared, threads
#   zlib 1.3.1         only when the host zlib is missing or not linkable
#
# The C, C++ and Fortran compilers and the base build tools are expected from
# the host; they are verified (not built).  This matches the prerequisites in
# BUILD_SIESTA_NATIVE.md: the toolchain script fills in the parts that a
# compute node usually does not have (MPI and the math libraries).
#
# Everything is installed under --prefix and a stamp per component makes
# reruns cache hits.  On success the script writes <prefix>/env.sh, which
# configures scripts/build_siesta_native.sh --parallel-netcdf:
#
#   source <prefix>/env.sh
#   scripts/build_siesta_native.sh --parallel-netcdf
#
# See scripts/BUILD_SIESTA_NATIVE.md for the SIESTA build itself.

set -euo pipefail

trap 'printf "ERROR: %s failed at line %s: %s\n" "${0##*/}" "$LINENO" "$BASH_COMMAND" >&2' ERR

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/.." && pwd)

DEFAULT_OPENMPI_VERSION=4.1.6
DEFAULT_OPENMPI_SHA256=44da277b8cdc234e71c62473305a09d63f4dcca292ca40335aab7c4bf0e6a566
DEFAULT_OPENBLAS_VERSION=0.3.28
DEFAULT_OPENBLAS_SHA256=f1003466ad074e9b0c8d421a204121100b0751c96fc6fcf3d1456bd12f8a00a1
DEFAULT_SCALAPACK_VERSION=2.2.0
DEFAULT_SCALAPACK_SHA256=40b9406c20735a9a3009d863318cb8d3e496fb073d201c5463df810e01ab2a57
DEFAULT_FFTW_VERSION=3.3.10
DEFAULT_FFTW_SHA256=56c932549852cddcfafdab3820b0200c7742675be92179e59e6215b340e26467
DEFAULT_ZLIB_VERSION=1.3.1
DEFAULT_ZLIB_SHA256=9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23

# Compilers older than this are known to fail on SIESTA's Fortran 2008 and on
# the bundled libint 1.x C++ sources.
MIN_GCC_MAJOR=9
MIN_CMAKE_VERSION=3.20

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: scripts/build_siesta_toolchain.sh [options]

Build the native toolchain SIESTA-QCOMP needs (OpenMPI, OpenBLAS, ScaLAPACK,
FFTW and, when required, zlib) under a dedicated prefix, without root, sudo or
a package manager.  C, C++ and Fortran compilers plus the base build tools are
verified but not built; missing ones are reported with distro package names.

Layout:
  --prefix DIR          Toolchain install prefix.  Must be dedicated to this
                        stack.  Default: $SIESTA_TOOLCHAIN_ROOT, else
                        <repo>/build/siesta-toolchain/install.
  --work-dir DIR        Downloads, sources, build trees, logs and probes.
                        Default: $SIESTA_TOOLCHAIN_WORK, else <prefix>.work.
  --jobs N              Parallel jobs (default: $JOBS, else CPU count).

Behaviour:
  --clean               Remove the install and build trees, keep downloads and
                        extracted sources, then rebuild.
  --force               Alias for --clean.
  --cleanup             After success, remove --work-dir (install and stamps
                        remain; useful for baking a node image).
  --check-only          Verify host compilers/tools and report component
                        status; change nothing.  Exits non-zero when the
                        build prerequisites are not met.
  --no-probe            Compile the probes but do not execute them (not
                        recommended: it skips the MPI/BLAS/ScaLAPACK/FFTW
                        runtime checks).

System components (skip the source build, verify and use what is on the host):
  --system-mpi          Use MPICC/MPICXX/MPIFC or mpicc/mpicxx/mpifort from PATH.
  --system-blas         Use an existing OpenBLAS (BLAS + LAPACK).
  --system-scalapack    Use an existing ScaLAPACK.  A system ScaLAPACK must be
                        linked against the selected MPI (--system-mpi or the
                        default OpenMPI build).
  --system-fftw         Use an existing double-precision FFTW 3.
  --build-zlib          Build zlib even when the host copy links.
  --openblas-dynamic-arch
                        Build OpenBLAS with DYNAMIC_ARCH=1 (one binary for
                        several x86-64 micro-architectures; slower build).

Compilers:
  --cc CMD, --cxx CMD, --fc CMD
                        Host compilers (default: $CC/$CXX/$FC, else gcc, g++,
                        gfortran).  These must be the real compilers, not MPI
                        wrappers; the MPI wrappers are generated from them.

Pinned versions (source URL and SHA-256 can be overridden; when changing a
version, set the matching checksum):
  --openmpi-version V, --openblas-version V, --scalapack-version V,
  --fftw-version V, --zlib-version V
  --openmpi-url URL, --openblas-url URL, --scalapack-url URL,
  --fftw-url URL, --zlib-url URL
  --openmpi-sha256 H, --openblas-sha256 H, --scalapack-sha256 H,
  --fftw-sha256 H, --zlib-sha256 H

Environment equivalents:
  SIESTA_TOOLCHAIN_ROOT, SIESTA_TOOLCHAIN_WORK, JOBS, CC, CXX, FC,
  OPENMPI_VERSION, OPENBLAS_VERSION, SCALAPACK_VERSION, FFTW_VERSION,
  ZLIB_VERSION, OPENMPI_SOURCE_URL, OPENBLAS_SOURCE_URL,
  SCALAPACK_SOURCE_URL, FFTW_SOURCE_URL, ZLIB_SOURCE_URL, OPENMPI_SHA256,
  OPENBLAS_SHA256, SCALAPACK_SHA256, FFTW_SHA256, ZLIB_SHA256.

On success the script writes <prefix>/env.sh.  Use it for the SIESTA build:

  source <prefix>/env.sh
  scripts/build_siesta_native.sh --parallel-netcdf

This script supports Linux.  On macOS use the Homebrew prerequisites in
scripts/BUILD_SIESTA_NATIVE.md instead.
EOF
}

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
PREFIX=${SIESTA_TOOLCHAIN_ROOT:-"$REPO_ROOT/build/siesta-toolchain/install"}
WORK_DIR=${SIESTA_TOOLCHAIN_WORK:-""}
JOBS=${JOBS:-}
CC_OPT=${CC:-}
CXX_OPT=${CXX:-}
FC_OPT=${FC:-}
OPENMPI_VERSION_OPT=${OPENMPI_VERSION:-}
OPENBLAS_VERSION_OPT=${OPENBLAS_VERSION:-}
SCALAPACK_VERSION_OPT=${SCALAPACK_VERSION:-}
FFTW_VERSION_OPT=${FFTW_VERSION:-}
ZLIB_VERSION_OPT=${ZLIB_VERSION:-}
OPENMPI_URL_OPT=${OPENMPI_SOURCE_URL:-}
OPENBLAS_URL_OPT=${OPENBLAS_SOURCE_URL:-}
SCALAPACK_URL_OPT=${SCALAPACK_SOURCE_URL:-}
FFTW_URL_OPT=${FFTW_SOURCE_URL:-}
ZLIB_URL_OPT=${ZLIB_SOURCE_URL:-}
OPENMPI_SHA_OPT=${OPENMPI_SHA256:-}
OPENBLAS_SHA_OPT=${OPENBLAS_SHA256:-}
SCALAPACK_SHA_OPT=${SCALAPACK_SHA256:-}
FFTW_SHA_OPT=${FFTW_SHA256:-}
ZLIB_SHA_OPT=${ZLIB_SHA256:-}
SYSTEM_MPI=0
SYSTEM_BLAS=0
SYSTEM_SCALAPACK=0
SYSTEM_FFTW=0
BUILD_ZLIB=0
DYNAMIC_ARCH=0
CHECK_ONLY=0
DO_PROBE=1
CLEAN=0
CLEANUP=0

while [ $# -gt 0 ]; do
    case "$1" in
        --prefix)         [ $# -ge 2 ] || die "--prefix needs a directory"; PREFIX=$2; shift 2 ;;
        --prefix=*)       PREFIX=${1#*=}; shift ;;
        --work-dir)       [ $# -ge 2 ] || die "--work-dir needs a directory"; WORK_DIR=$2; shift 2 ;;
        --work-dir=*)     WORK_DIR=${1#*=}; shift ;;
        --jobs)           [ $# -ge 2 ] || die "--jobs needs a number"; JOBS=$2; shift 2 ;;
        --jobs=*)         JOBS=${1#*=}; shift ;;
        --cc)             [ $# -ge 2 ] || die "--cc needs a command"; CC_OPT=$2; shift 2 ;;
        --cc=*)           CC_OPT=${1#*=}; shift ;;
        --cxx)            [ $# -ge 2 ] || die "--cxx needs a command"; CXX_OPT=$2; shift 2 ;;
        --cxx=*)          CXX_OPT=${1#*=}; shift ;;
        --fc)             [ $# -ge 2 ] || die "--fc needs a command"; FC_OPT=$2; shift 2 ;;
        --fc=*)           FC_OPT=${1#*=}; shift ;;
        --system-mpi)     SYSTEM_MPI=1; shift ;;
        --system-blas)    SYSTEM_BLAS=1; shift ;;
        --system-scalapack) SYSTEM_SCALAPACK=1; shift ;;
        --system-fftw)    SYSTEM_FFTW=1; shift ;;
        --build-zlib)     BUILD_ZLIB=1; shift ;;
        --openblas-dynamic-arch) DYNAMIC_ARCH=1; shift ;;
        --clean|--force)  CLEAN=1; shift ;;
        --cleanup)        CLEANUP=1; shift ;;
        --check-only)     CHECK_ONLY=1; shift ;;
        --no-probe)       DO_PROBE=0; shift ;;
        --openmpi-version)    [ $# -ge 2 ] || die "--openmpi-version needs a value"; OPENMPI_VERSION_OPT=$2; shift 2 ;;
        --openmpi-version=*)  OPENMPI_VERSION_OPT=${1#*=}; shift ;;
        --openblas-version)   [ $# -ge 2 ] || die "--openblas-version needs a value"; OPENBLAS_VERSION_OPT=$2; shift 2 ;;
        --openblas-version=*) OPENBLAS_VERSION_OPT=${1#*=}; shift ;;
        --scalapack-version)  [ $# -ge 2 ] || die "--scalapack-version needs a value"; SCALAPACK_VERSION_OPT=$2; shift 2 ;;
        --scalapack-version=*) SCALAPACK_VERSION_OPT=${1#*=}; shift ;;
        --fftw-version)       [ $# -ge 2 ] || die "--fftw-version needs a value"; FFTW_VERSION_OPT=$2; shift 2 ;;
        --fftw-version=*)     FFTW_VERSION_OPT=${1#*=}; shift ;;
        --zlib-version)       [ $# -ge 2 ] || die "--zlib-version needs a value"; ZLIB_VERSION_OPT=$2; shift 2 ;;
        --zlib-version=*)     ZLIB_VERSION_OPT=${1#*=}; shift ;;
        --openmpi-url)        [ $# -ge 2 ] || die "--openmpi-url needs a value"; OPENMPI_URL_OPT=$2; shift 2 ;;
        --openmpi-url=*)      OPENMPI_URL_OPT=${1#*=}; shift ;;
        --openblas-url)       [ $# -ge 2 ] || die "--openblas-url needs a value"; OPENBLAS_URL_OPT=$2; shift 2 ;;
        --openblas-url=*)     OPENBLAS_URL_OPT=${1#*=}; shift ;;
        --scalapack-url)      [ $# -ge 2 ] || die "--scalapack-url needs a value"; SCALAPACK_URL_OPT=$2; shift 2 ;;
        --scalapack-url=*)    SCALAPACK_URL_OPT=${1#*=}; shift ;;
        --fftw-url)           [ $# -ge 2 ] || die "--fftw-url needs a value"; FFTW_URL_OPT=$2; shift 2 ;;
        --fftw-url=*)         FFTW_URL_OPT=${1#*=}; shift ;;
        --zlib-url)           [ $# -ge 2 ] || die "--zlib-url needs a value"; ZLIB_URL_OPT=$2; shift 2 ;;
        --zlib-url=*)         ZLIB_URL_OPT=${1#*=}; shift ;;
        --openmpi-sha256)     [ $# -ge 2 ] || die "--openmpi-sha256 needs a value"; OPENMPI_SHA_OPT=$2; shift 2 ;;
        --openmpi-sha256=*)   OPENMPI_SHA_OPT=${1#*=}; shift ;;
        --openblas-sha256)    [ $# -ge 2 ] || die "--openblas-sha256 needs a value"; OPENBLAS_SHA_OPT=$2; shift 2 ;;
        --openblas-sha256=*)  OPENBLAS_SHA_OPT=${1#*=}; shift ;;
        --scalapack-sha256)   [ $# -ge 2 ] || die "--scalapack-sha256 needs a value"; SCALAPACK_SHA_OPT=$2; shift 2 ;;
        --scalapack-sha256=*) SCALAPACK_SHA_OPT=${1#*=}; shift ;;
        --fftw-sha256)        [ $# -ge 2 ] || die "--fftw-sha256 needs a value"; FFTW_SHA_OPT=$2; shift 2 ;;
        --fftw-sha256=*)      FFTW_SHA_OPT=${1#*=}; shift ;;
        --zlib-sha256)        [ $# -ge 2 ] || die "--zlib-sha256 needs a value"; ZLIB_SHA_OPT=$2; shift 2 ;;
        --zlib-sha256=*)      ZLIB_SHA_OPT=${1#*=}; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                die "unknown argument: $1 (try --help)" ;;
    esac
done

[ "$(uname -s)" = Linux ] || die "this script supports Linux; on macOS use the Homebrew prerequisites in scripts/BUILD_SIESTA_NATIVE.md"

abspath() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *)  printf '%s/%s\n' "$PWD" "$1" ;;
    esac
}

PREFIX=$(abspath "$PREFIX")
[ -n "$WORK_DIR" ] || WORK_DIR="$PREFIX.work"
WORK_DIR=$(abspath "$WORK_DIR")

case "$PREFIX" in /|"$HOME"|""|/usr|/usr/local|/opt|/var|/tmp) die "refusing unsafe --prefix: '$PREFIX'" ;; esac
case "$WORK_DIR" in /|"$HOME"|""|/usr|/usr/local|/opt|/var|/tmp) die "refusing unsafe --work-dir: '$WORK_DIR'" ;; esac
[ "$PREFIX" != "$WORK_DIR" ] || die "--prefix and --work-dir must differ"
case "$PREFIX" in "$WORK_DIR"/*) die "--work-dir must not contain --prefix: $WORK_DIR / $PREFIX" ;; esac
case "$WORK_DIR" in "$PREFIX"/*) die "--work-dir must not be inside --prefix: $WORK_DIR / $PREFIX" ;; esac

PLATFORM="Linux/$(uname -m)"
DOWNLOADS="$WORK_DIR/downloads"
SRC_DIR="$WORK_DIR/src"
BUILD_DIR="$WORK_DIR/build"
LOGS="$WORK_DIR/logs"
PROBE_DIR="$WORK_DIR/probe"
PREFIX_MARKER="$PREFIX/.embasi-siesta-toolchain-prefix"

if [ -z "$JOBS" ]; then
    JOBS=$(nproc 2>/dev/null || echo 4)
fi
case "$JOBS" in *[!0-9]*|0) die "--jobs must be a positive integer" ;; esac

if command -v sha256sum >/dev/null 2>&1; then
    HASH_CMD="sha256sum"
elif command -v shasum >/dev/null 2>&1; then
    HASH_CMD="shasum -a 256"
else
    die "need sha256sum or shasum"
fi
hash_file() { $HASH_CMD "$1" | awk '{print $1}'; }

resolve_exec() {
    case "$1" in
        */*) [ -x "$1" ] && printf '%s\n' "$1" ;;
        *)   command -v "$1" 2>/dev/null || true ;;
    esac
}

pick_exec() {
    # pick_exec VAR-name candidate...
    local var=$1; shift
    local candidate resolved
    for candidate in "$@"; do
        [ -n "$candidate" ] || continue
        resolved=$(resolve_exec "$candidate")
        if [ -n "$resolved" ]; then
            printf -v "$var" '%s' "$resolved"
            return 0
        fi
    done
    printf -v "$var" '%s' ''
    return 1
}

# ---------------------------------------------------------------------------
# Host compilers and tools
# ---------------------------------------------------------------------------
REQUIRED_HOST_TOOLS="make curl tar gzip pkg-config"
OPTIONAL_HOST_TOOLS="git autoconf automake libtool m4 bison flex perl ninja"

missing_host_tools() {
    local tool
    for tool in $REQUIRED_HOST_TOOLS; do
        command -v "$tool" >/dev/null 2>&1 || printf '%s\n' "$tool"
    done
}

distro_hint() {
    cat <<'EOF'
Install the host prerequisites with your package manager (root is required):

  RHEL/Rocky/Alma 9:
    sudo dnf groupinstall "Development Tools"
    sudo dnf install gcc-gfortran cmake ninja-build pkgconf-pkg-config git
    sudo dnf install curl tar gzip zlib-devel autoconf automake libtool m4 bison flex perl

  Debian/Ubuntu:
    sudo apt install build-essential cmake ninja-build gfortran g++ gcc make
    sudo apt install pkg-config git curl autoconf automake libtool m4 bison flex perl
    sudo apt install zlib1g-dev

The toolchain script builds MPI and the math libraries itself, so the MPI and
OpenBLAS/ScaLAPACK/FFTW packages are not needed.
EOF
}

check_cmake() {
    local cmake_version cmake_major cmake_minor
    if [ -z "${CMAKE_BIN:-}" ]; then
        printf 'cmake\n'
        return
    fi
    cmake_version=$("$CMAKE_BIN" --version | awk 'NR == 1 { print $3 }')
    cmake_major=${cmake_version%%.*}
    cmake_minor=${cmake_version#*.}
    cmake_minor=${cmake_minor%%.*}
    if [ "${cmake_major:-0}" -lt 3 ] 2>/dev/null \
       || { [ "${cmake_major:-0}" -eq 3 ] && [ "${cmake_minor:-0}" -lt 20 ]; } 2>/dev/null; then
        printf 'cmake>=%s (found %s)\n' "$MIN_CMAKE_VERSION" "$cmake_version"
    fi
}

compiler_version() {
    "$1" --version 2>/dev/null | awk 'NR == 1 { print; exit }' || true
}

compiler_major() {
    # Only GNU compilers are held to MIN_GCC_MAJOR; others are accepted as-is.
    case "$1" in
        *gcc*|*g++*|*gfortran*)
            "$1" -dumpfullversion 2>/dev/null | awk -F. '{ print $1 }' ;;
        *) printf '0\n' ;;
    esac
}

compiler_is_usable() {
    # compiler_is_usable KIND CMD   (KIND: c, cxx, fortran)
    local kind=$1 cmd=$2 workdir src bin
    workdir=$(mktemp -d "$COMPILER_CHECK_ROOT/.embasi-compiler-check.XXXXXX")
    bin="$workdir/probe"
    case "$kind" in
        c)     printf 'int main(void) { return 0; }\n' > "$workdir/probe.c"
               src="$workdir/probe.c" ;;
        cxx)   printf 'int main() { return 0; }\n' > "$workdir/probe.cpp"
               src="$workdir/probe.cpp" ;;
        fortran) printf 'program p\nend program p\n' > "$workdir/probe.f90"
               src="$workdir/probe.f90" ;;
        *)     die "internal error: unknown compiler kind $kind" ;;
    esac
    "$cmd" "$src" -o "$bin" >"$workdir/compile.log" 2>&1 || {
        tail -20 "$workdir/compile.log" >&2 || true
        rm -rf "$workdir"
        return 1
    }
    rm -rf "$workdir"
    return 0
}

# --check-only must not create the work directory; run compiler/zlib probes in
# the system temp directory in that mode.
COMPILER_CHECK_ROOT=$WORK_DIR
if [ "$CHECK_ONLY" -eq 1 ]; then
    COMPILER_CHECK_ROOT=${TMPDIR:-/tmp}
else
    mkdir -p "$WORK_DIR" "$LOGS"
fi

pick_exec CC_BIN "$CC_OPT" gcc cc || CC_BIN=""
pick_exec CXX_BIN "$CXX_OPT" g++ c++ || CXX_BIN=""
pick_exec FC_BIN "$FC_OPT" gfortran || FC_BIN=""
pick_exec CMAKE_BIN "${CMAKE:-}" cmake || CMAKE_BIN=""

HOST_PROBLEMS=""
if [ -z "$CC_BIN" ]; then
    HOST_PROBLEMS="${HOST_PROBLEMS}C compiler not found (set --cc or CC; e.g. gcc)
"
elif ! compiler_is_usable c "$CC_BIN"; then
    HOST_PROBLEMS="${HOST_PROBLEMS}C compiler cannot build a trivial program: $CC_BIN
"
fi
if [ -z "$CXX_BIN" ]; then
    HOST_PROBLEMS="${HOST_PROBLEMS}C++ compiler not found (set --cxx or CXX; e.g. g++; required by libint)
"
elif ! compiler_is_usable cxx "$CXX_BIN"; then
    HOST_PROBLEMS="${HOST_PROBLEMS}C++ compiler cannot build a trivial program: $CXX_BIN
"
fi
if [ -z "$FC_BIN" ]; then
    HOST_PROBLEMS="${HOST_PROBLEMS}Fortran compiler not found (set --fc or FC; e.g. gfortran)
"
elif ! compiler_is_usable fortran "$FC_BIN"; then
    HOST_PROBLEMS="${HOST_PROBLEMS}Fortran compiler cannot build a trivial program: $FC_BIN
"
fi

if [ -n "$CC_BIN" ] && [ -n "$FC_BIN" ]; then
    case "$(basename "$CC_BIN")$(basename "$FC_BIN")" in
        *mpicc*|*mpif*|*mpi*) warn "the selected compilers look like MPI wrappers; use the underlying compilers (the script generates MPI wrappers itself)" ;;
    esac
fi

MISSING_HOST_TOOLS=$(missing_host_tools)
if [ -n "$MISSING_HOST_TOOLS" ]; then
    HOST_PROBLEMS="${HOST_PROBLEMS}missing host tools: $(printf '%s' "$MISSING_HOST_TOOLS" | tr '\n' ' ')
"
fi
CMAKE_PROBLEM=$(check_cmake)
if [ -n "$CMAKE_PROBLEM" ]; then
    HOST_PROBLEMS="${HOST_PROBLEMS}unsupported CMake: $CMAKE_PROBLEM
"
fi
for tool in $OPTIONAL_HOST_TOOLS; do
    command -v "$tool" >/dev/null 2>&1 || warn "optional host tool missing: $tool (needed later by parts of the SIESTA workflow)"
done

CC_VERSION=$( [ -n "$CC_BIN" ] && compiler_version "$CC_BIN" || true )
CXX_VERSION=$( [ -n "$CXX_BIN" ] && compiler_version "$CXX_BIN" || true )
FC_VERSION=$( [ -n "$FC_BIN" ] && compiler_version "$FC_BIN" || true )
CC_MAJOR=$( [ -n "$CC_BIN" ] && compiler_major "$CC_BIN" || true )
FC_MAJOR=$( [ -n "$FC_BIN" ] && compiler_major "$FC_BIN" || true )
if [ -n "${CC_MAJOR:-}" ] && [ "${CC_MAJOR:-0}" -gt 0 ] 2>/dev/null \
   && [ "${CC_MAJOR:-0}" -lt "$MIN_GCC_MAJOR" ]; then
    HOST_PROBLEMS="${HOST_PROBLEMS}C compiler is GCC ${CC_MAJOR}, need >= ${MIN_GCC_MAJOR}: $CC_VERSION
"
fi
if [ -n "${FC_MAJOR:-}" ] && [ "${FC_MAJOR:-0}" -gt 0 ] 2>/dev/null \
   && [ "${FC_MAJOR:-0}" -lt "$MIN_GCC_MAJOR" ]; then
    HOST_PROBLEMS="${HOST_PROBLEMS}Fortran compiler is GCC ${FC_MAJOR}, need >= ${MIN_GCC_MAJOR}: $FC_VERSION
"
fi

# CMake 4 removed compatibility with cmake_minimum_required(<3.5); ScaLAPACK
# 2.2.0 still declares 3.2.  Export the policy floor as build_siesta_native.sh
# does for libint.
CMAKE_POLICY_VERSION_MINIMUM=3.5
export CMAKE_POLICY_VERSION_MINIMUM

# ---------------------------------------------------------------------------
# Pinned versions and URLs
# ---------------------------------------------------------------------------
OPENMPI_VERSION=${OPENMPI_VERSION_OPT:-$DEFAULT_OPENMPI_VERSION}
OPENBLAS_VERSION=${OPENBLAS_VERSION_OPT:-$DEFAULT_OPENBLAS_VERSION}
SCALAPACK_VERSION=${SCALAPACK_VERSION_OPT:-$DEFAULT_SCALAPACK_VERSION}
FFTW_VERSION=${FFTW_VERSION_OPT:-$DEFAULT_FFTW_VERSION}
ZLIB_VERSION=${ZLIB_VERSION_OPT:-$DEFAULT_ZLIB_VERSION}
OPENMPI_SHA256=${OPENMPI_SHA_OPT:-$DEFAULT_OPENMPI_SHA256}
OPENBLAS_SHA256=${OPENBLAS_SHA_OPT:-$DEFAULT_OPENBLAS_SHA256}
SCALAPACK_SHA256=${SCALAPACK_SHA_OPT:-$DEFAULT_SCALAPACK_SHA256}
FFTW_SHA256=${FFTW_SHA_OPT:-$DEFAULT_FFTW_SHA256}
ZLIB_SHA256=${ZLIB_SHA_OPT:-$DEFAULT_ZLIB_SHA256}
OPENMPI_URL=${OPENMPI_URL_OPT:-"https://download.open-mpi.org/release/open-mpi/v${OPENMPI_VERSION%.*}/openmpi-${OPENMPI_VERSION}.tar.gz"}
OPENBLAS_URL=${OPENBLAS_URL_OPT:-"https://github.com/OpenMathLib/OpenBLAS/releases/download/v${OPENBLAS_VERSION}/OpenBLAS-${OPENBLAS_VERSION}.tar.gz"}
SCALAPACK_URL=${SCALAPACK_URL_OPT:-"https://netlib.org/scalapack/scalapack-${SCALAPACK_VERSION}.tgz"}
FFTW_URL=${FFTW_URL_OPT:-"https://fftw.org/pub/fftw/fftw-${FFTW_VERSION}.tar.gz"}
ZLIB_URL=${ZLIB_URL_OPT:-"https://zlib.net/fossils/zlib-${ZLIB_VERSION}.tar.gz"}

if [ "$OPENMPI_VERSION" != "$DEFAULT_OPENMPI_VERSION" ] && [ "$OPENMPI_SHA256" = "$DEFAULT_OPENMPI_SHA256" ]; then
    die "OPENMPI_VERSION=$OPENMPI_VERSION but OPENMPI_SHA256 is the default ${DEFAULT_OPENMPI_VERSION} checksum; set OPENMPI_SHA256"
fi
if [ "$OPENBLAS_VERSION" != "$DEFAULT_OPENBLAS_VERSION" ] && [ "$OPENBLAS_SHA256" = "$DEFAULT_OPENBLAS_SHA256" ]; then
    die "OPENBLAS_VERSION=$OPENBLAS_VERSION but OPENBLAS_SHA256 is the default ${DEFAULT_OPENBLAS_VERSION} checksum; set OPENBLAS_SHA256"
fi
if [ "$SCALAPACK_VERSION" != "$DEFAULT_SCALAPACK_VERSION" ] && [ "$SCALAPACK_SHA256" = "$DEFAULT_SCALAPACK_SHA256" ]; then
    die "SCALAPACK_VERSION=$SCALAPACK_VERSION but SCALAPACK_SHA256 is the default ${DEFAULT_SCALAPACK_VERSION} checksum; set SCALAPACK_SHA256"
fi
if [ "$FFTW_VERSION" != "$DEFAULT_FFTW_VERSION" ] && [ "$FFTW_SHA256" = "$DEFAULT_FFTW_SHA256" ]; then
    die "FFTW_VERSION=$FFTW_VERSION but FFTW_SHA256 is the default ${DEFAULT_FFTW_VERSION} checksum; set FFTW_SHA256"
fi
if [ "$ZLIB_VERSION" != "$DEFAULT_ZLIB_VERSION" ] && [ "$ZLIB_SHA256" = "$DEFAULT_ZLIB_SHA256" ]; then
    die "ZLIB_VERSION=$ZLIB_VERSION but ZLIB_SHA256 is the default ${DEFAULT_ZLIB_VERSION} checksum; set ZLIB_SHA256"
fi

HOST_OK=1
if [ -n "$HOST_PROBLEMS" ]; then
    HOST_OK=0
    printf '%s\n' "$HOST_PROBLEMS" >&2
fi

# ---------------------------------------------------------------------------
# --check-only: report host and component status without touching anything
# ---------------------------------------------------------------------------
find_lib_in_dirs() {
    # find_lib_in_dirs NAME DIRS...  -> first lib<NAME>.so* found
    local name=$1; shift
    local dir candidate
    for dir in "$@"; do
        [ -n "$dir" ] || continue
        [ -d "$dir" ] || continue
        for candidate in "$dir/lib$name.so" "$dir/lib$name".so.*; do
            [ -f "$candidate" ] && { printf '%s\n' "$candidate"; return 0; }
        done
    done
    return 1
}

ldflag_dirs() {
    local flag_dir
    for flag_dir in $1; do
        case "$flag_dir" in
            -L*) printf '%s\n' "${flag_dir#-L}" ;;
        esac
    done
}

system_lib_dirs() {
    local multiarch
    multiarch=$("$CC_BIN" -print-multiarch 2>/dev/null || true)
    printf '%s\n' "$PREFIX/lib" "$PREFIX/lib64"
    [ -n "$multiarch" ] && printf '%s\n' "/usr/lib/$multiarch"
    printf '%s\n' /usr/lib64 /usr/lib /usr/local/lib
}

find_system_openblas() {
    local dir libdir
    if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists openblas 2>/dev/null; then
        libdir=$(pkg-config --variable=libdir openblas 2>/dev/null || true)
        for dir in $(ldflag_dirs "$(pkg-config --libs-only-L openblas 2>/dev/null || true)"); do
            [ -n "$dir" ] && libdir="$libdir $dir"
        done
        # shellcheck disable=SC2086
        find_lib_in_dirs openblas $libdir && return 0
    fi
    # shellcheck disable=SC2046
    find_lib_in_dirs openblas $(system_lib_dirs) && return 0
    return 1
}

find_system_scalapack() {
    local dir libdir name
    if command -v pkg-config >/dev/null 2>&1; then
        for name in scalapack scalapack-openmpi; do
            pkg-config --exists "$name" 2>/dev/null || continue
            libdir=$(pkg-config --variable=libdir "$name" 2>/dev/null || true)
            # shellcheck disable=SC2086
            find_lib_in_dirs scalapack $libdir && return 0
        done
    fi
    for name in scalapack scalapack-openmpi scalapack-mpi; do
        # shellcheck disable=SC2046
        find_lib_in_dirs "$name" $(system_lib_dirs) && return 0
    done
    return 1
}

find_system_fftw() {
    local libdir
    if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists fftw3 2>/dev/null; then
        libdir=$(pkg-config --variable=libdir fftw3 2>/dev/null || true)
        [ -n "$libdir" ] && { find_lib_in_dirs fftw3 "$libdir" && return 0; }
    fi
    # shellcheck disable=SC2046
    find_lib_in_dirs fftw3 $(system_lib_dirs) && return 0
    return 1
}

find_system_mpi() {
    local mpi_cc mpi_fc
    mpi_cc=$(resolve_exec "${MPICC:-}" mpicc || true)
    mpi_fc=$(resolve_exec "${MPIFC:-${MPIF90:-}}" mpifort mpif90 || true)
    [ -n "$mpi_cc" ] && [ -n "$mpi_fc" ] || return 1
    printf '%s\n' "$mpi_cc"
}

zlib_links() {
    local workdir bin
    [ -n "$CC_BIN" ] || return 1
    workdir=$(mktemp -d "$COMPILER_CHECK_ROOT/.embasi-zlib-check.XXXXXX")
    bin="$workdir/probe"
    cat > "$workdir/probe.c" <<'EOF'
#include <string.h>
#include <zlib.h>
int main(void) { return strcmp(zlibVersion(), ZLIB_VERSION) == 0 ? 0 : 1; }
EOF
    if "$CC_BIN" "$workdir/probe.c" -lz -o "$bin" >"$workdir/compile.log" 2>&1 \
       && "$bin" >/dev/null 2>&1; then
        rm -rf "$workdir"
        return 0
    fi
    rm -rf "$workdir"
    return 1
}

component_state() {
    # component_state NAME -> "built", "system", or "missing"
    case "$1" in
        mpi)
            if [ -x "$PREFIX/bin/mpicc" ] && [ -x "$PREFIX/bin/mpifort" ]; then
                echo built
            elif find_system_mpi >/dev/null; then
                echo system
            else
                echo missing
            fi ;;
        openblas)
            if [ -f "$PREFIX/lib/libopenblas.so" ]; then
                echo built
            elif find_system_openblas >/dev/null; then
                echo system
            else
                echo missing
            fi ;;
        scalapack)
            if find_lib_in_dirs scalapack "$PREFIX/lib" >/dev/null; then
                echo built
            elif find_system_scalapack >/dev/null; then
                echo system
            else
                echo missing
            fi ;;
        fftw)
            if [ -f "$PREFIX/lib/libfftw3.so" ]; then
                echo built
            elif find_system_fftw >/dev/null; then
                echo system
            else
                echo missing
            fi ;;
        zlib)
            if [ -f "$PREFIX/lib/libz.so" ]; then
                echo built
            elif zlib_links; then
                echo system
            else
                echo missing
            fi ;;
    esac
}

if [ "$CHECK_ONLY" -eq 1 ]; then
    printf 'Host prerequisites\n'
    [ -n "$CC_BIN" ] && printf '  cc          : %s\n' "$CC_VERSION" || printf '  cc          : MISSING\n'
    [ -n "$CXX_BIN" ] && printf '  cxx         : %s\n' "$CXX_VERSION" || printf '  cxx         : MISSING\n'
    [ -n "$FC_BIN" ] && printf '  fc          : %s\n' "$FC_VERSION" || printf '  fc          : MISSING\n'
    if [ -n "${CMAKE_BIN:-}" ]; then
        printf '  cmake       : %s\n' "$("$CMAKE_BIN" --version | awk 'NR == 1 { print $3 }')"
    else
        printf '  cmake       : MISSING\n'
    fi
    if [ -n "$MISSING_HOST_TOOLS" ]; then
        printf '  tools       : missing %s\n' "$(printf '%s' "$MISSING_HOST_TOOLS" | tr '\n' ' ')"
    else
        printf '  tools       : ok (%s)\n' "$REQUIRED_HOST_TOOLS"
    fi
    printf '\nComponents requested by the current flags\n'
    if [ "$SYSTEM_MPI" -eq 1 ]; then
        printf '  mpi         : system (--system-mpi)\n'
    else
        printf '  mpi         : %s\n' "$(component_state mpi)"
    fi
    if [ "$SYSTEM_BLAS" -eq 1 ]; then
        printf '  openblas    : system (--system-blas)\n'
    else
        printf '  openblas    : %s\n' "$(component_state openblas)"
    fi
    if [ "$SYSTEM_SCALAPACK" -eq 1 ]; then
        printf '  scalapack   : system (--system-scalapack)\n'
    else
        printf '  scalapack   : %s\n' "$(component_state scalapack)"
    fi
    if [ "$SYSTEM_FFTW" -eq 1 ]; then
        printf '  fftw        : system (--system-fftw)\n'
    else
        printf '  fftw        : %s\n' "$(component_state fftw)"
    fi
    printf '  zlib        : %s\n' "$(component_state zlib)"
    printf '\nprefix        : %s\nwork dir      : %s\n' "$PREFIX" "$WORK_DIR"
    if [ "$HOST_OK" -eq 1 ]; then
        printf '\nHost prerequisites are satisfied.\n'
        exit 0
    fi
    printf '\nHost prerequisites are NOT satisfied; fix them first.\n' >&2
    distro_hint >&2
    exit 1
fi

if [ "$HOST_OK" -ne 1 ]; then
    printf '\nThe toolchain cannot be built on this host.\n' >&2
    distro_hint >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Prefix handling
# ---------------------------------------------------------------------------
mkdir -p "$WORK_DIR" "$DOWNLOADS" "$SRC_DIR" "$BUILD_DIR" "$LOGS" "$PROBE_DIR"
mkdir -p "$PREFIX"
if [ -e "$PREFIX" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ] && [ ! -f "$PREFIX_MARKER" ]; then
    die "prefix is not empty and was not created by this script: $PREFIX (choose a dedicated --prefix)"
fi
touch "$PREFIX_MARKER"

if [ "$CLEAN" -eq 1 ]; then
    log "Cleaning toolchain install and build trees (downloads/sources kept)"
    rm -rf "$PREFIX" "$BUILD_DIR"
    mkdir -p "$PREFIX" "$BUILD_DIR"
    touch "$PREFIX_MARKER"
fi

cmake_bin=$CMAKE_BIN
CMAKE_VERSION=$("$cmake_bin" --version | awk 'NR == 1 { print $3 }')
CMAKE_POLICY_ARG=""
if [ "${CMAKE_VERSION%%.*}" -ge 4 ] 2>/dev/null; then
    CMAKE_POLICY_ARG="-DCMAKE_POLICY_VERSION_MINIMUM=3.5"
fi
if command -v ninja >/dev/null 2>&1; then
    GENERATOR=Ninja
else
    GENERATOR="Unix Makefiles"
fi

# ---------------------------------------------------------------------------
# Component identities (stable inputs, no stamp-file reads)
# ---------------------------------------------------------------------------
# ScaLAPACK 2.2.0 calls IGAMX2D with both array and scalar arguments through an
# implicit interface; GCC >= 10 rejects the rank mismatch without this flag.
SCALAPACK_FCFLAGS="-O2 -fPIC"
if [ "${FC_MAJOR:-0}" -ge 10 ] 2>/dev/null; then
    SCALAPACK_FCFLAGS="-fallow-argument-mismatch $SCALAPACK_FCFLAGS"
fi

ZLIB_OPTIONS="--shared"
# --without-gpfs: OpenMPI 4.1.x's GPFS component does not compile against the
# newer IBM Spectrum Scale headers (gpfsSetReplication_t lost 'reserved'), and
# automatic detection picks them up on IBM-managed nodes.  SIESTA does not use
# the GPFS MCA component.
OPENMPI_OPTIONS="--enable-shared --disable-static --disable-man-pages --without-gpfs --enable-mpi-fortran=all --enable-mpi-cxx --disable-oshmem"
OPENBLAS_OPTIONS="NO_LAPACKE=1 NO_SHARED=0 DYNAMIC_ARCH=$DYNAMIC_ARCH"
SCALAPACK_OPTIONS="BUILD_SHARED_LIBS=ON;SCALAPACK_BUILD_TESTS=OFF;fcflags=$SCALAPACK_FCFLAGS"
FFTW_OPTIONS="--enable-shared --disable-static --enable-threads --disable-fortran --disable-doc"

ZLIB_IDENTITY="version=$ZLIB_VERSION;sha256=$ZLIB_SHA256;platform=$PLATFORM;cc=$CC_BIN $CC_VERSION;options=$ZLIB_OPTIONS"
OPENMPI_IDENTITY="version=$OPENMPI_VERSION;sha256=$OPENMPI_SHA256;platform=$PLATFORM;cc=$CC_BIN $CC_VERSION;cxx=$CXX_BIN $CXX_VERSION;fc=$FC_BIN $FC_VERSION;options=$OPENMPI_OPTIONS"
OPENBLAS_IDENTITY="version=$OPENBLAS_VERSION;sha256=$OPENBLAS_SHA256;platform=$PLATFORM;cc=$CC_BIN $CC_VERSION;fc=$FC_BIN $FC_VERSION;options=$OPENBLAS_OPTIONS"
SCALAPACK_IDENTITY="version=$SCALAPACK_VERSION;sha256=$SCALAPACK_SHA256;platform=$PLATFORM;fc=$FC_BIN $FC_VERSION;mpi={$OPENMPI_IDENTITY};openblas={$OPENBLAS_IDENTITY};options=$SCALAPACK_OPTIONS"
FFTW_IDENTITY="version=$FFTW_VERSION;sha256=$FFTW_SHA256;platform=$PLATFORM;cc=$CC_BIN $CC_VERSION;options=$FFTW_OPTIONS"

# ---------------------------------------------------------------------------
# Component resolution (built, system, or build now)
# ---------------------------------------------------------------------------
MPI_MODE=build
# MPI_HOME may come from the environment for --system-mpi; do not clear it.
MPI_HOME=${MPI_HOME:-}
MPICC_BIN=""
MPICXX_BIN=""
MPIFC_BIN=""
MPIRUN_BIN=""
OPENBLAS_LIB=""
SCALAPACK_LIB=""
FFTW_LIB=""
ZLIB_LIB=""
ZLIB_MODE=system

if [ "$SYSTEM_MPI" -eq 1 ]; then
    MPI_MODE=system
    pick_exec MPICC_BIN "${MPICC:-}" mpicc || die "--system-mpi: mpicc not found (set MPICC or put it on PATH)"
    pick_exec MPICXX_BIN "${MPICXX:-}" mpicxx || die "--system-mpi: mpicxx not found (set MPICXX or put it on PATH)"
    pick_exec MPIFC_BIN "${MPIFC:-}" "${MPIF90:-}" mpifort mpif90 || die "--system-mpi: mpifort not found (set MPIFC or put it on PATH)"
    pick_exec MPIRUN_BIN "${MPIRUN:-}" mpirun mpiexec || die "--system-mpi: mpirun/mpiexec not found"
    MPI_HOME=${MPI_HOME:-}
    if [ -z "$MPI_HOME" ]; then
        MPI_HOME=$("$MPICC_BIN" -showme:prefix 2>/dev/null || true)
    fi
    if [ -z "$MPI_HOME" ]; then
        MPI_HOME=$(cd "$(dirname "$(dirname "$MPICC_BIN")")" && pwd)
    fi
    log "Using system MPI: $MPICC_BIN (MPI_HOME=$MPI_HOME)"
else
    MPI_MODE=build
    MPICC_BIN="$PREFIX/bin/mpicc"
    MPICXX_BIN="$PREFIX/bin/mpicxx"
    MPIFC_BIN="$PREFIX/bin/mpifort"
    MPIRUN_BIN="$PREFIX/bin/mpirun"
    MPI_HOME="$PREFIX"
fi
if [ "$SYSTEM_BLAS" -eq 1 ]; then
    OPENBLAS_LIB=$(find_system_openblas) || die "--system-blas: OpenBLAS not found (install openblas or omit --system-blas)"
    log "Using system OpenBLAS: $OPENBLAS_LIB"
fi
if [ "$SYSTEM_SCALAPACK" -eq 1 ]; then
    SCALAPACK_LIB=$(find_system_scalapack) || die "--system-scalapack: ScaLAPACK not found (install scalapack or omit --system-scalapack)"
    log "Using system ScaLAPACK: $SCALAPACK_LIB"
fi
if [ "$SYSTEM_FFTW" -eq 1 ]; then
    FFTW_LIB=$(find_system_fftw) || die "--system-fftw: FFTW 3 not found (install fftw or omit --system-fftw)"
    log "Using system FFTW: $FFTW_LIB"
fi
if [ "$BUILD_ZLIB" -eq 1 ]; then
    ZLIB_MODE=build
elif zlib_links; then
    ZLIB_MODE=system
else
    ZLIB_MODE=build
    log "Host zlib is not linkable; building zlib $ZLIB_VERSION"
fi

# Configure steps below (OpenBLAS link checks, ScaLAPACK try_run) execute
# freshly linked programs, so the runtime paths must already be in place.
if [ "$MPI_MODE" = build ]; then
    PATH="$PREFIX/bin:$PATH"
    export PATH
fi
RUNTIME_LIB_DIRS="$PREFIX/lib"
if [ -n "${MPI_HOME:-}" ] && [ -d "$MPI_HOME/lib" ] && [ "$MPI_HOME/lib" != "$PREFIX/lib" ]; then
    RUNTIME_LIB_DIRS="$RUNTIME_LIB_DIRS:$MPI_HOME/lib"
fi
export LD_LIBRARY_PATH="$RUNTIME_LIB_DIRS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ---------------------------------------------------------------------------
# Download / extract helpers
# ---------------------------------------------------------------------------
download() {
    # download NAME URL SHA DEST
    local name=$1 url=$2 sha=$3 dest=$4 got
    if [ -f "$dest" ] && [ "$(hash_file "$dest")" = "$sha" ]; then
        log "$name source cache HIT ($(basename "$dest"))"
        return 0
    fi
    log "Downloading $name: $url"
    rm -f "$dest.part"
    curl -L --fail --retry 3 --max-time 1800 -sS -o "$dest.part" "$url" \
        || die "download failed: $url"
    got=$(hash_file "$dest.part")
    [ "$got" = "$sha" ] || die "$name checksum mismatch: got $got expected $sha"
    mv "$dest.part" "$dest"
}

extract_tgz() {
    # extract_tgz TARBALL DEST
    local tarball=$1 dest=$2
    if [ -f "$dest/.embasi-extracted" ]; then
        log "source cache HIT: $(basename "$dest")"
        return 0
    fi
    log "Extracting $(basename "$tarball")"
    rm -rf "$dest"
    tar -xzf "$tarball" -C "$SRC_DIR" || die "cannot extract $tarball"
    [ -d "$dest" ] || die "extracted source is missing: $dest"
    touch "$dest/.embasi-extracted"
}

run_log() {
    # run_log LOG DESCRIPTION COMMAND...
    local logfile=$1 description=$2; shift 2
    log "$description (log: $logfile)"
    if ! "$@" >"$logfile" 2>&1; then
        tail -80 "$logfile" >&2 || true
        die "$description failed"
    fi
}

# ---------------------------------------------------------------------------
# zlib
# ---------------------------------------------------------------------------
ZLIB_TAR="$DOWNLOADS/zlib-$ZLIB_VERSION.tar.gz"
ZLIB_SRC="$SRC_DIR/zlib-$ZLIB_VERSION"
ZLIB_BUILD="$BUILD_DIR/zlib"
ZLIB_STAMP="$PREFIX/.embasi-toolchain-zlib-stamp"

if [ "$ZLIB_MODE" = build ]; then
    if [ "$CLEAN" -eq 0 ] && [ -f "$ZLIB_STAMP" ] \
       && [ "$(cat "$ZLIB_STAMP")" = "$ZLIB_IDENTITY" ] \
       && [ -f "$PREFIX/lib/libz.so" ] && [ -f "$PREFIX/include/zlib.h" ]; then
        log "zlib cache HIT ($ZLIB_VERSION)"
    else
        log "Building zlib $ZLIB_VERSION"
        rm -f "$ZLIB_STAMP"
        download zlib "$ZLIB_URL" "$ZLIB_SHA256" "$ZLIB_TAR"
        extract_tgz "$ZLIB_TAR" "$ZLIB_SRC"
        rm -rf "$ZLIB_BUILD"
        mkdir -p "$ZLIB_BUILD"
        (
            cd "$ZLIB_BUILD"
            CC="$CC_BIN" CFLAGS="-O2 -fPIC" "$ZLIB_SRC/configure" --prefix="$PREFIX" $ZLIB_OPTIONS
        ) >"$LOGS/zlib-configure.log" 2>&1 || {
            tail -80 "$LOGS/zlib-configure.log" >&2 || true
            die "zlib configure failed"
        }
        run_log "$LOGS/zlib-build.log" "Building zlib" make -C "$ZLIB_BUILD" -j "$JOBS"
        run_log "$LOGS/zlib-install.log" "Installing zlib" make -C "$ZLIB_BUILD" install
        [ -f "$PREFIX/lib/libz.so" ] || die "zlib install is missing lib/libz.so"
        [ -f "$PREFIX/include/zlib.h" ] || die "zlib install is missing include/zlib.h"
        printf '%s\n' "$ZLIB_IDENTITY" > "$ZLIB_STAMP"
        log "zlib build complete"
    fi
    ZLIB_LIB="$PREFIX/lib/libz.so"
else
    log "Using host zlib"
fi

# ---------------------------------------------------------------------------
# OpenMPI
# ---------------------------------------------------------------------------
OPENMPI_TAR="$DOWNLOADS/openmpi-$OPENMPI_VERSION.tar.gz"
OPENMPI_SRC="$SRC_DIR/openmpi-$OPENMPI_VERSION"
OPENMPI_BUILD="$BUILD_DIR/openmpi"
OPENMPI_STAMP="$PREFIX/.embasi-toolchain-mpi-stamp"

mpi_f08_module_file() {
    # OpenMPI installs mpi_f08.mod in <prefix>/lib (mpifort adds -I<prefix>/lib);
    # other MPI builds use <prefix>/include.  Accept both layouts.
    local dir
    for dir in "$PREFIX/lib" "$PREFIX/lib64" "$PREFIX/include"; do
        if [ -f "$dir/mpi_f08.mod" ]; then
            printf '%s\n' "$dir/mpi_f08.mod"
            return 0
        fi
    done
    return 1
}

mpi_valid() {
    [ -f "$OPENMPI_STAMP" ] && [ "$(cat "$OPENMPI_STAMP")" = "$OPENMPI_IDENTITY" ] \
        && [ -x "$PREFIX/bin/mpicc" ] && [ -x "$PREFIX/bin/mpicxx" ] \
        && [ -x "$PREFIX/bin/mpifort" ] && [ -x "$PREFIX/bin/mpirun" ] \
        && [ -n "$(mpi_f08_module_file || true)" ]
}

if [ "$MPI_MODE" = build ]; then
    if [ "$CLEAN" -eq 0 ] && mpi_valid; then
        log "OpenMPI cache HIT ($OPENMPI_VERSION)"
    else
        log "Building OpenMPI $OPENMPI_VERSION"
        rm -f "$OPENMPI_STAMP"
        download OpenMPI "$OPENMPI_URL" "$OPENMPI_SHA256" "$OPENMPI_TAR"
        extract_tgz "$OPENMPI_TAR" "$OPENMPI_SRC"
        rm -rf "$OPENMPI_BUILD"
        mkdir -p "$OPENMPI_BUILD"
        (
            cd "$OPENMPI_BUILD"
            CC="$CC_BIN" CXX="$CXX_BIN" FC="$FC_BIN" F77="$FC_BIN" \
                CFLAGS="-O2" CXXFLAGS="-O2" FCFLAGS="-O2" \
                "$OPENMPI_SRC/configure" --prefix="$PREFIX" $OPENMPI_OPTIONS
        ) >"$LOGS/openmpi-configure.log" 2>&1 || {
            tail -80 "$LOGS/openmpi-configure.log" >&2 || true
            die "OpenMPI configure failed"
        }
        run_log "$LOGS/openmpi-build.log" "Building OpenMPI" make -C "$OPENMPI_BUILD" -j "$JOBS"
        run_log "$LOGS/openmpi-install.log" "Installing OpenMPI" make -C "$OPENMPI_BUILD" install
        for artifact in bin/mpicc bin/mpicxx bin/mpifort bin/mpirun; do
            [ -e "$PREFIX/$artifact" ] || die "OpenMPI install is missing $artifact"
        done
        [ -n "$(mpi_f08_module_file || true)" ] \
            || die "OpenMPI install is missing mpi_f08.mod (Fortran 2008 bindings)"
        find_lib_in_dirs mpi "$PREFIX/lib" >/dev/null || die "OpenMPI install is missing libmpi.so"
        printf '%s\n' "$OPENMPI_IDENTITY" > "$OPENMPI_STAMP"
        log "OpenMPI build complete"
    fi
fi

# ---------------------------------------------------------------------------
# OpenBLAS
# ---------------------------------------------------------------------------
OPENBLAS_TAR="$DOWNLOADS/OpenBLAS-$OPENBLAS_VERSION.tar.gz"
OPENBLAS_SRC="$SRC_DIR/OpenBLAS-$OPENBLAS_VERSION"
OPENBLAS_STAMP="$PREFIX/.embasi-toolchain-openblas-stamp"

openblas_valid() {
    [ -f "$OPENBLAS_STAMP" ] && [ "$(cat "$OPENBLAS_STAMP")" = "$OPENBLAS_IDENTITY" ] \
        && [ -f "$PREFIX/lib/libopenblas.so" ] \
        && [ -f "$PREFIX/lib/pkgconfig/openblas.pc" ]
}

if [ "$SYSTEM_BLAS" -eq 0 ]; then
    if [ "$CLEAN" -eq 0 ] && openblas_valid; then
        log "OpenBLAS cache HIT ($OPENBLAS_VERSION)"
    else
        log "Building OpenBLAS $OPENBLAS_VERSION"
        rm -f "$OPENBLAS_STAMP"
        download OpenBLAS "$OPENBLAS_URL" "$OPENBLAS_SHA256" "$OPENBLAS_TAR"
        # OpenBLAS builds in-source; start from a pristine tree on every
        # rebuild so objects from a failed or different-compiler build cannot
        # be reused.
        rm -rf "$OPENBLAS_SRC"
        extract_tgz "$OPENBLAS_TAR" "$OPENBLAS_SRC"
        run_log "$LOGS/openblas-build.log" "Building OpenBLAS" \
            make -C "$OPENBLAS_SRC" -j "$JOBS" \
                CC="$CC_BIN" FC="$FC_BIN" PREFIX="$PREFIX" \
                NO_LAPACKE=1 NO_SHARED=0 DYNAMIC_ARCH="$DYNAMIC_ARCH"
        run_log "$LOGS/openblas-install.log" "Installing OpenBLAS" \
            make -C "$OPENBLAS_SRC" install \
                PREFIX="$PREFIX" NO_LAPACKE=1 NO_SHARED=0 DYNAMIC_ARCH="$DYNAMIC_ARCH"
        [ -f "$PREFIX/lib/libopenblas.so" ] || die "OpenBLAS install is missing lib/libopenblas.so"
        [ -f "$PREFIX/lib/pkgconfig/openblas.pc" ] || die "OpenBLAS install is missing openblas.pc"
        printf '%s\n' "$OPENBLAS_IDENTITY" > "$OPENBLAS_STAMP"
        log "OpenBLAS build complete"
    fi
    OPENBLAS_LIB="$PREFIX/lib/libopenblas.so"
fi

# ---------------------------------------------------------------------------
# ScaLAPACK
# ---------------------------------------------------------------------------
SCALAPACK_TAR="$DOWNLOADS/scalapack-$SCALAPACK_VERSION.tgz"
SCALAPACK_SRC="$SRC_DIR/scalapack-$SCALAPACK_VERSION"
SCALAPACK_BUILD="$BUILD_DIR/scalapack"
SCALAPACK_STAMP="$PREFIX/.embasi-toolchain-scalapack-stamp"

scalapack_valid() {
    [ -f "$SCALAPACK_STAMP" ] && [ "$(cat "$SCALAPACK_STAMP")" = "$SCALAPACK_IDENTITY" ] \
        && [ -n "$(find_lib_in_dirs scalapack "$PREFIX/lib" || true)" ]
}

if [ "$SYSTEM_SCALAPACK" -eq 0 ]; then
    if [ "$CLEAN" -eq 0 ] && scalapack_valid; then
        log "ScaLAPACK cache HIT ($SCALAPACK_VERSION)"
    else
        log "Building ScaLAPACK $SCALAPACK_VERSION"
        rm -f "$SCALAPACK_STAMP"
        download ScaLAPACK "$SCALAPACK_URL" "$SCALAPACK_SHA256" "$SCALAPACK_TAR"
        extract_tgz "$SCALAPACK_TAR" "$SCALAPACK_SRC"
        rm -rf "$SCALAPACK_BUILD"
        mkdir -p "$SCALAPACK_BUILD"
        (
            "$cmake_bin" -S "$SCALAPACK_SRC" -B "$SCALAPACK_BUILD" -G "$GENERATOR" \
                -DCMAKE_BUILD_TYPE=Release \
                -DCMAKE_INSTALL_PREFIX="$PREFIX" \
                -DBUILD_SHARED_LIBS=ON \
                -DSCALAPACK_BUILD_TESTS=OFF \
                -DCMAKE_C_COMPILER="$MPICC_BIN" \
                -DCMAKE_Fortran_COMPILER="$MPIFC_BIN" \
                -DMPI_C_COMPILER="$MPICC_BIN" \
                -DMPI_Fortran_COMPILER="$MPIFC_BIN" \
                -DMPIEXEC_EXECUTABLE="$MPIRUN_BIN" \
                -DCMAKE_Fortran_FLAGS="$SCALAPACK_FCFLAGS" \
                -DBLAS_LIBRARIES="$OPENBLAS_LIB" \
                -DLAPACK_LIBRARIES="$OPENBLAS_LIB" \
                ${CMAKE_POLICY_ARG:+"$CMAKE_POLICY_ARG"}
        ) >"$LOGS/scalapack-configure.log" 2>&1 || {
            tail -80 "$LOGS/scalapack-configure.log" >&2 || true
            die "ScaLAPACK CMake configure failed"
        }
        run_log "$LOGS/scalapack-build.log" "Building ScaLAPACK" \
            "$cmake_bin" --build "$SCALAPACK_BUILD" --target install --parallel "$JOBS"
        SCALAPACK_LIB=$(find_lib_in_dirs scalapack "$PREFIX/lib") \
            || die "ScaLAPACK install is missing lib/libscalapack.so"
        printf '%s\n' "$SCALAPACK_IDENTITY" > "$SCALAPACK_STAMP"
        log "ScaLAPACK build complete"
    fi
    SCALAPACK_LIB=$(find_lib_in_dirs scalapack "$PREFIX/lib") \
        || die "ScaLAPACK install is missing lib/libscalapack.so"
fi

# ---------------------------------------------------------------------------
# FFTW
# ---------------------------------------------------------------------------
FFTW_TAR="$DOWNLOADS/fftw-$FFTW_VERSION.tar.gz"
FFTW_SRC="$SRC_DIR/fftw-$FFTW_VERSION"
FFTW_BUILD="$BUILD_DIR/fftw"
FFTW_STAMP="$PREFIX/.embasi-toolchain-fftw-stamp"

fftw_valid() {
    [ -f "$FFTW_STAMP" ] && [ "$(cat "$FFTW_STAMP")" = "$FFTW_IDENTITY" ] \
        && [ -f "$PREFIX/lib/libfftw3.so" ] && [ -f "$PREFIX/include/fftw3.h" ] \
        && [ -f "$PREFIX/lib/libfftw3_threads.so" ]
}

if [ "$SYSTEM_FFTW" -eq 0 ]; then
    if [ "$CLEAN" -eq 0 ] && fftw_valid; then
        log "FFTW cache HIT ($FFTW_VERSION)"
    else
        log "Building FFTW $FFTW_VERSION"
        rm -f "$FFTW_STAMP"
        download FFTW "$FFTW_URL" "$FFTW_SHA256" "$FFTW_TAR"
        extract_tgz "$FFTW_TAR" "$FFTW_SRC"
        rm -rf "$FFTW_BUILD"
        mkdir -p "$FFTW_BUILD"
        (
            cd "$FFTW_BUILD"
            CC="$CC_BIN" CFLAGS="-O2 -fPIC" \
                "$FFTW_SRC/configure" --prefix="$PREFIX" $FFTW_OPTIONS
        ) >"$LOGS/fftw-configure.log" 2>&1 || {
            tail -80 "$LOGS/fftw-configure.log" >&2 || true
            die "FFTW configure failed"
        }
        run_log "$LOGS/fftw-build.log" "Building FFTW" make -C "$FFTW_BUILD" -j "$JOBS"
        run_log "$LOGS/fftw-install.log" "Installing FFTW" make -C "$FFTW_BUILD" install
        [ -f "$PREFIX/lib/libfftw3.so" ] || die "FFTW install is missing lib/libfftw3.so"
        [ -f "$PREFIX/lib/libfftw3_threads.so" ] || die "FFTW install is missing lib/libfftw3_threads.so"
        [ -f "$PREFIX/include/fftw3.h" ] || die "FFTW install is missing include/fftw3.h"
        printf '%s\n' "$FFTW_IDENTITY" > "$FFTW_STAMP"
        log "FFTW build complete"
    fi
    FFTW_LIB="$PREFIX/lib/libfftw3.so"
fi

# ---------------------------------------------------------------------------
# pkg-config aliases
# ---------------------------------------------------------------------------
# ScaLAPACK's scalapack.pc uses "Requires: mpi lapack blas".  OpenMPI only
# ships ompi.pc and OpenBLAS only openblas.pc, so the ScaLAPACK metadata is
# unresolvable in a standalone prefix without these aliases.
write_pkgconfig_aliases() {
    local pcdir="$PREFIX/lib/pkgconfig"
    [ -d "$pcdir" ] || return 0
    if [ "$MPI_MODE" = build ] && [ -f "$pcdir/ompi.pc" ]; then
        cat > "$pcdir/mpi.pc" <<EOF
prefix=$PREFIX
Name: mpi
Description: MPI implementation (OpenMPI compatibility alias)
Version: $OPENMPI_VERSION
Requires: ompi
EOF
    fi
    if [ "$SYSTEM_BLAS" -eq 0 ] && [ -n "$OPENBLAS_LIB" ]; then
        cat > "$pcdir/blas.pc" <<EOF
prefix=$PREFIX
Name: blas
Description: BLAS provided by OpenBLAS
Version: $OPENBLAS_VERSION
Libs: $OPENBLAS_LIB
Cflags: -I\${prefix}/include
EOF
        cat > "$pcdir/lapack.pc" <<EOF
prefix=$PREFIX
Name: lapack
Description: LAPACK provided by OpenBLAS
Version: $OPENBLAS_VERSION
Libs: $OPENBLAS_LIB
Cflags: -I\${prefix}/include
EOF
    fi
}

write_pkgconfig_aliases

# ---------------------------------------------------------------------------
# Runtime probes
# ---------------------------------------------------------------------------
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
MPIFC_BIN=${MPIFC_BIN:-$FC_BIN}
MPICC_BIN=${MPICC_BIN:-$CC_BIN}
MPIRUN_BIN=${MPIRUN_BIN:-}

probe_compile() {
    # probe_compile NAME COMPILER SOURCE LINK-ARGS...
    local name=$1 compiler=$2 source=$3; shift 3
    local bin="$PROBE_DIR/$name"
    rm -f "$bin"
    if ! "$compiler" "$source" "$@" -o "$bin" >"$LOGS/$name-compile.log" 2>&1; then
        tail -60 "$LOGS/$name-compile.log" >&2 || true
        die "probe $name failed to compile"
    fi
}

probe_ok() {
    local name=$1
    grep -q -i "${name%_probe}_PROBE_OK" "$LOGS/$name-run.log" \
        || die "probe $name did not report success (see $LOGS/$name-run.log)"
    log "probe $name OK"
}

probe_run() {
    # Run a serial probe binary.
    local name=$1
    [ "$DO_PROBE" -eq 1 ] || return 0
    ( cd "$PROBE_DIR" && "./$name" ) >"$LOGS/$name-run.log" 2>&1 || {
        tail -60 "$LOGS/$name-run.log" >&2 || true
        die "probe $name failed to run"
    }
    probe_ok "$name"
}

mpi_probe_run() {
    # Run an MPI probe with one rank; a working runtime is part of the check.
    local name=$1
    [ "$DO_PROBE" -eq 1 ] || return 0
    ( cd "$PROBE_DIR" && "$MPIRUN_BIN" -n 1 "./$name" ) >"$LOGS/$name-run.log" 2>&1 || {
        tail -60 "$LOGS/$name-run.log" >&2 || true
        die "probe $name failed to run under $MPIRUN_BIN"
    }
    probe_ok "$name"
}

cat > "$PROBE_DIR/mpi_c_probe.c" <<'EOF'
#include <mpi.h>
#include <stdio.h>
int main(int argc, char **argv) {
    int rank = -1, size = 0;
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    printf("MPI_C_PROBE_OK rank=%d size=%d\n", rank, size);
    MPI_Finalize();
    return 0;
}
EOF

cat > "$PROBE_DIR/mpi_f08_probe.f90" <<'EOF'
program probe
  use mpi_f08
  implicit none
  integer :: rank, nprocs, ierr
  call MPI_Init(ierr)
  call MPI_Comm_rank(MPI_COMM_WORLD, rank, ierr)
  call MPI_Comm_size(MPI_COMM_WORLD, nprocs, ierr)
  print '(A,I0,A,I0)', 'MPI_F08_PROBE_OK rank=', rank, ' size=', nprocs
  call MPI_Finalize(ierr)
end program probe
EOF

cat > "$PROBE_DIR/openblas_probe.f90" <<'EOF'
program probe
  implicit none
  external dgemm, dsyev
  double precision :: a(2,2), b(2,2), c(2,2), w(2), work(32)
  double precision :: err
  integer :: info, lwork
  a = reshape([1d0, 3d0, 2d0, 4d0], [2,2])
  b = 0d0
  b(1,1) = 1d0
  b(2,2) = 1d0
  call dgemm('N', 'N', 2, 2, 2, 1d0, a, 2, b, 2, 0d0, c, 2)
  err = maxval(abs(c - a))
  if (err > 1d-12) then
     print '(A,ES12.4)', 'OPENBLAS_PROBE_BAD_DGEMM ', err
     stop 1
  end if
  a = reshape([2d0, 1d0, 1d0, 2d0], [2,2])
  lwork = 32
  call dsyev('N', 'U', 2, a, 2, w, work, lwork, info)
  if (info /= 0) then
     print '(A,I0)', 'OPENBLAS_PROBE_BAD_DSYEV info=', info
     stop 2
  end if
  if (abs(w(1) - 1d0) > 1d-10 .or. abs(w(2) - 3d0) > 1d-10) then
     print '(A,2ES12.4)', 'OPENBLAS_PROBE_BAD_EIG ', w(1), w(2)
     stop 3
  end if
  print '(A)', 'OPENBLAS_PROBE_OK'
end program probe
EOF

cat > "$PROBE_DIR/scalapack_probe.f90" <<'EOF'
program probe
  use mpi_f08
  implicit none
  integer :: ierr, n, numroc
  external numroc
  call MPI_Init(ierr)
  n = numroc(10, 2, 0, 0, 1)
  if (n /= 10) then
     print '(A,I0)', 'SCALAPACK_PROBE_BAD_NUMROC ', n
     stop 1
  end if
  print '(A,I0)', 'SCALAPACK_PROBE_OK nrows=', n
  call MPI_Finalize(ierr)
end program probe
EOF

cat > "$PROBE_DIR/fftw_probe.c" <<'EOF'
#include <fftw3.h>
#include <stdio.h>
int main(void) {
    const int n = 8;
    int i;
    fftw_complex *in = fftw_malloc(sizeof(fftw_complex) * n);
    fftw_complex *out = fftw_malloc(sizeof(fftw_complex) * n);
    fftw_plan plan;
    if (in == NULL || out == NULL) return 2;
    for (i = 0; i < n; i++) {
        in[i][0] = (double)i;
        in[i][1] = 0.0;
    }
    plan = fftw_plan_dft_1d(n, in, out, FFTW_FORWARD, FFTW_ESTIMATE);
    if (plan == NULL) return 3;
    fftw_execute(plan);
    fftw_destroy_plan(plan);
    fftw_free(in);
    fftw_free(out);
    printf("FFTW_PROBE_OK\n");
    return 0;
}
EOF

probe_compile mpi_c_probe "$MPICC_BIN" "$PROBE_DIR/mpi_c_probe.c"
mpi_probe_run mpi_c_probe

probe_compile mpi_f08_probe "$MPIFC_BIN" "$PROBE_DIR/mpi_f08_probe.f90"
mpi_probe_run mpi_f08_probe

OPENBLAS_LIB_DIR=$(dirname "$OPENBLAS_LIB")
probe_compile openblas_probe "$FC_BIN" "$PROBE_DIR/openblas_probe.f90" \
    -L"$OPENBLAS_LIB_DIR" -lopenblas -Wl,-rpath,"$OPENBLAS_LIB_DIR"
probe_run openblas_probe

SCALAPACK_LIB_DIR=$(dirname "$SCALAPACK_LIB")
probe_compile scalapack_probe "$MPIFC_BIN" "$PROBE_DIR/scalapack_probe.f90" \
    -L"$SCALAPACK_LIB_DIR" -lscalapack \
    -L"$OPENBLAS_LIB_DIR" -lopenblas \
    -Wl,-rpath,"$SCALAPACK_LIB_DIR" -Wl,-rpath,"$OPENBLAS_LIB_DIR"
mpi_probe_run scalapack_probe

FFTW_LIB_DIR=$(dirname "$FFTW_LIB")
probe_compile fftw_probe "$CC_BIN" "$PROBE_DIR/fftw_probe.c" \
    -I"$PREFIX/include" -L"$FFTW_LIB_DIR" -lfftw3 -lm -Wl,-rpath,"$FFTW_LIB_DIR"
probe_run fftw_probe

# ---------------------------------------------------------------------------
# Summary stamp and env.sh
# ---------------------------------------------------------------------------
SUMMARY_STAMP="$PREFIX/.embasi-siesta-toolchain-stamp"
SUMMARY_STAMP_TEXT="platform=$PLATFORM
prefix=$PREFIX
mpi=$MPI_MODE:$MPICC_BIN
openblas=$([ "$SYSTEM_BLAS" -eq 1 ] && echo system || echo built):$OPENBLAS_LIB
scalapack=$([ "$SYSTEM_SCALAPACK" -eq 1 ] && echo system || echo built):$SCALAPACK_LIB
fftw=$([ "$SYSTEM_FFTW" -eq 1 ] && echo system || echo built):$FFTW_LIB
zlib=$ZLIB_MODE${ZLIB_LIB:+:$ZLIB_LIB}
openmpi_version=$OPENMPI_VERSION
openblas_version=$OPENBLAS_VERSION
scalapack_version=$SCALAPACK_VERSION
fftw_version=$FFTW_VERSION
zlib_version=$ZLIB_VERSION
cc=$CC_VERSION
cxx=$CXX_VERSION
fc=$FC_VERSION
probe=$([ "$DO_PROBE" -eq 1 ] && echo ok || echo compiled-only)"
printf '%s\n' "$SUMMARY_STAMP_TEXT" > "$SUMMARY_STAMP"

ENV_FILE="$PREFIX/env.sh"
{
    printf '# Generated by scripts/build_siesta_toolchain.sh -- source this file.\n'
    printf '# It configures scripts/build_siesta_native.sh --parallel-netcdf.\n'
    printf "export SIESTA_TOOLCHAIN_ROOT='%s'\n" "$PREFIX"
    if [ -n "${MPI_HOME:-}" ]; then
        printf "export MPI_HOME='%s'\n" "$MPI_HOME"
    fi
    printf "export MPICC='%s'\n" "$MPICC_BIN"
    printf "export MPICXX='%s'\n" "$MPICXX_BIN"
    printf "export MPIFC='%s'\n" "$MPIFC_BIN"
    printf "export MPIF90='%s'\n" "$MPIFC_BIN"
    if [ "$MPI_MODE" = build ]; then
        printf "export PATH='%s/bin'\${PATH:+:\$PATH}\n" "$PREFIX"
    fi
    printf "export LD_LIBRARY_PATH='%s'\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}\n" "$RUNTIME_LIB_DIRS"
    printf "export CMAKE_PREFIX_PATH='%s'\${CMAKE_PREFIX_PATH:+:\$CMAKE_PREFIX_PATH}\n" "$PREFIX"
    printf "export PKG_CONFIG_PATH='%s/lib/pkgconfig'\${PKG_CONFIG_PATH:+:\$PKG_CONFIG_PATH}\n" "$PREFIX"
    if [ "$ZLIB_MODE" = build ]; then
        # HDF5 works with autotools here and finds zlib through the compiler
        # driver, not through build_siesta_native.sh's explicit LDFLAGS.
        printf "export CPATH='%s/include'\${CPATH:+:\$CPATH}\n" "$PREFIX"
        printf "export LIBRARY_PATH='%s/lib'\${LIBRARY_PATH:+:\$LIBRARY_PATH}\n" "$PREFIX"
    fi
    printf "export BLAS_LIBRARY='%s'\n" "$OPENBLAS_LIB"
    printf "export LAPACK_LIBRARY=NONE\n"
    printf "export SCALAPACK_LIBRARY='%s'\n" "$SCALAPACK_LIB"
    printf 'export OMP_NUM_THREADS=1\n'
    printf 'export OPENBLAS_NUM_THREADS=1\n'
} > "$ENV_FILE.tmp"
mv "$ENV_FILE.tmp" "$ENV_FILE"

if [ "$CLEANUP" -eq 1 ]; then
    case "$WORK_DIR" in
        /|"$HOME"|"$PREFIX") die "refusing to clean unsafe work dir: $WORK_DIR" ;;
    esac
    log "Removing work directory $WORK_DIR (install/stamps kept)"
    rm -rf "$WORK_DIR"
fi

cat <<EOF

============================================================================
SIESTA native toolchain ready
  platform      : $PLATFORM
  prefix        : $PREFIX
  MPI           : $MPI_MODE ($MPICC_BIN)
  OpenBLAS      : $OPENBLAS_LIB
  ScaLAPACK     : $SCALAPACK_LIB
  FFTW          : $FFTW_LIB
  zlib          : $ZLIB_MODE${ZLIB_LIB:+ ($ZLIB_LIB)}
  probes        : $([ "$DO_PROBE" -eq 1 ] && echo ok || echo compiled-only)
  env file      : $ENV_FILE

Build SIESTA against this toolchain (parallel NetCDF is built in the cache):
  source "$ENV_FILE"
  scripts/build_siesta_native.sh --parallel-netcdf

The native build prints the environment and test command when it finishes.
EOF
