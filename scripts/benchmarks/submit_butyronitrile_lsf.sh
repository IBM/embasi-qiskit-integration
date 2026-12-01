#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
#
# Submit the butyronitrile C-CN structural scan as an LSF job array.
#
# One array element per geometry (all geometries are independent), one CPU and
# a small memory limit each.  A dependent job merges the per-geometry summaries
# and, when both backends were run, produces the comparison report.
#
# The default protocol is the AO-defined CAS(4,4) fixed-space comparison from
# benchmarks/README.md (PySCF def2-SVP, SIESTA DZP), which is small enough for
# CPU-only nodes.

set -euo pipefail

trap 'printf "ERROR: %s failed at line %s: %s\n" "${0##*/}" "$LINENO" "$BASH_COMMAND" >&2' ERR

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "$HERE/../.." && pwd)

DATA_DIR="$REPO_ROOT/benchmarks/data/butyronitrile"
RUN_DIR="$REPO_ROOT/analysis/butyronitrile-lsf-$(date -u +%Y%m%dT%H%M%SZ)"
QUEUE=normal
WALLTIME=2:00
MEMORY=8G
POST_WALLTIME=0:30
POST_MEMORY=4G
BACKEND=both
RANKS_PER_GEOMETRY=2
SELECTOR=ao-avas
CAS_NELEC=4
CAS_NORB=4
N_FROZEN_OCC=0
SIESTA_BASIS=DZP
PYSCF_BASIS=def2-svp
DRY_RUN=0
GEOMETRIES=()

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

usage() {
    cat <<'EOF'
Usage: scripts/benchmarks/submit_butyronitrile_lsf.sh [options]

Submit the bundled 18-point butyronitrile C-CN scan as an LSF job array, one
CPU-only task per geometry, then a dependent merge/comparison job.

Options:
  --backend both|siesta|pyscf  Backends to run (default: both).
  --ranks-per-geometry N       SIESTA only: run each geometry's workflow over N
                               MPI ranks (default 2; use 1 for a single-rank
                               runtime or an external stock library).  Each
                               SIESTA array task reserves N+1
                               slots (the scan driver itself is serial); PySCF
                               tasks stay at one slot.  Requires the patched
                               multi-rank libsiesta.
  --run-dir DIR                Run directory (default:
                               analysis/butyronitrile-lsf-<UTC timestamp>).
  --queue NAME                 LSF queue (default: normal).
  --walltime H:MM              Wall time per geometry task (default: 2:00).
  --memory SIZE                Memory limit per geometry task (default: 8G).
  --post-walltime H:MM         Wall time for the merge/compare job (default: 0:30).
  --post-memory SIZE           Memory limit for the merge/compare job (default: 4G).
  --data-dir DIR               Geometry directory (default: benchmarks/data/butyronitrile).
  --geometry STEM              Geometry stem to include (repeatable; default: every
                               *.inp in --data-dir, e.g. 08 ... 25).
  --selector NAME              Active-space selector (default: ao-avas).
  --cas-size NELEC NORB        Active-space size (default: 4 4).
  --n-frozen-occ N             Frozen occupied orbitals (default: 0).
  --siesta-basis NAME          SIESTA basis (default: DZP).
  --pyscf-basis NAME           PySCF basis (default: def2-svp).
  --dry-run                    Write the job scripts and print the bsub commands
                               without submitting.
  -h, --help                   Show this help.

The jobs source build/siesta-toolchain/install/env.sh,
build/siesta-native/env.sh and .venv/bin/activate.  Build them with
scripts/build_siesta_toolchain.sh and scripts/build_siesta_native.sh first
(see scripts/BUILD_SIESTA_FROM_SCRATCH.md).

On a cluster whose compute nodes have a different CPU from the build host,
build the toolchain with --openblas-dynamic-arch so OpenBLAS selects its
kernel at run time instead of using the build host's target.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --backend)       [ $# -ge 2 ] || die "--backend needs a value"; BACKEND=$2; shift 2 ;;
        --backend=*)     BACKEND=${1#*=}; shift ;;
        --ranks-per-geometry) [ $# -ge 2 ] || die "--ranks-per-geometry needs a number"; RANKS_PER_GEOMETRY=$2; shift 2 ;;
        --ranks-per-geometry=*) RANKS_PER_GEOMETRY=${1#*=}; shift ;;
        --run-dir)       [ $# -ge 2 ] || die "--run-dir needs a directory"; RUN_DIR=$2; shift 2 ;;
        --run-dir=*)     RUN_DIR=${1#*=}; shift ;;
        --queue)         [ $# -ge 2 ] || die "--queue needs a name"; QUEUE=$2; shift 2 ;;
        --queue=*)       QUEUE=${1#*=}; shift ;;
        --walltime)      [ $# -ge 2 ] || die "--walltime needs a value"; WALLTIME=$2; shift 2 ;;
        --walltime=*)    WALLTIME=${1#*=}; shift ;;
        --memory)        [ $# -ge 2 ] || die "--memory needs a value"; MEMORY=$2; shift 2 ;;
        --memory=*)      MEMORY=${1#*=}; shift ;;
        --post-walltime) [ $# -ge 2 ] || die "--post-walltime needs a value"; POST_WALLTIME=$2; shift 2 ;;
        --post-walltime=*) POST_WALLTIME=${1#*=}; shift ;;
        --post-memory)   [ $# -ge 2 ] || die "--post-memory needs a value"; POST_MEMORY=$2; shift 2 ;;
        --post-memory=*) POST_MEMORY=${1#*=}; shift ;;
        --data-dir)      [ $# -ge 2 ] || die "--data-dir needs a directory"; DATA_DIR=$2; shift 2 ;;
        --data-dir=*)    DATA_DIR=${1#*=}; shift ;;
        --geometry)      [ $# -ge 2 ] || die "--geometry needs a stem"; GEOMETRIES+=("$2"); shift 2 ;;
        --geometry=*)    GEOMETRIES+=("${1#*=}"); shift ;;
        --selector)      [ $# -ge 2 ] || die "--selector needs a value"; SELECTOR=$2; shift 2 ;;
        --selector=*)    SELECTOR=${1#*=}; shift ;;
        --cas-size)      [ $# -ge 3 ] || die "--cas-size needs NELEC NORB"; CAS_NELEC=$2; CAS_NORB=$3; shift 3 ;;
        --cas-size=*)    die "--cas-size= is not supported; use: --cas-size NELEC NORB" ;;
        --n-frozen-occ)  [ $# -ge 2 ] || die "--n-frozen-occ needs a number"; N_FROZEN_OCC=$2; shift 2 ;;
        --n-frozen-occ=*) N_FROZEN_OCC=${1#*=}; shift ;;
        --siesta-basis)  [ $# -ge 2 ] || die "--siesta-basis needs a value"; SIESTA_BASIS=$2; shift 2 ;;
        --siesta-basis=*) SIESTA_BASIS=${1#*=}; shift ;;
        --pyscf-basis)   [ $# -ge 2 ] || die "--pyscf-basis needs a value"; PYSCF_BASIS=$2; shift 2 ;;
        --pyscf-basis=*) PYSCF_BASIS=${1#*=}; shift ;;
        --dry-run)       DRY_RUN=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               die "unknown argument: $1 (try --help)" ;;
    esac
done

case "$BACKEND" in
    both|siesta|pyscf) ;;
    *) die "--backend must be both, siesta or pyscf (got '$BACKEND')" ;;
esac
case "$RANKS_PER_GEOMETRY" in
    ''|*[!0-9]*|0) die "--ranks-per-geometry must be a positive integer" ;;
esac
if [ "$RANKS_PER_GEOMETRY" -gt 1 ] && [ "$BACKEND" = pyscf ]; then
    die "--ranks-per-geometry is supported only for the SIESTA backend"
fi
case "$BACKEND" in
    both) BACKENDS=(siesta pyscf) ;;
    *)    BACKENDS=("$BACKEND") ;;
esac

abspath() {
    case "$1" in
        /*) printf '%s\n' "$1" ;;
        *)  printf '%s/%s\n' "$PWD" "$1" ;;
    esac
}
DATA_DIR=$(abspath "$DATA_DIR")
RUN_DIR=$(abspath "$RUN_DIR")

case "$DATA_DIR$RUN_DIR$REPO_ROOT" in
    *" "*|*"@"*) die "paths must not contain spaces or '@': $DATA_DIR / $RUN_DIR" ;;
esac
[ -d "$DATA_DIR" ] || die "geometry directory does not exist: $DATA_DIR"
[ -f "$REPO_ROOT/build/siesta-toolchain/install/env.sh" ] \
    || die "missing build/siesta-toolchain/install/env.sh; run scripts/build_siesta_toolchain.sh first"
[ -f "$REPO_ROOT/build/siesta-native/env.sh" ] \
    || die "missing build/siesta-native/env.sh; run scripts/build_siesta_native.sh --parallel-netcdf first"
[ -x "$REPO_ROOT/.venv/bin/python" ] \
    || die "missing .venv; create it as described in scripts/BUILD_SIESTA_FROM_SCRATCH.md"
command -v bsub >/dev/null 2>&1 || die "bsub not found (this script targets LSF)"

if [ "${#GEOMETRIES[@]}" -eq 0 ]; then
    mapfile -t GEOMETRIES < <(
        find "$DATA_DIR" -maxdepth 1 -type f -name '*.inp' -printf '%f\n' \
            | sed 's/\.inp$//' | sort
    )
fi
[ "${#GEOMETRIES[@]}" -gt 0 ] || die "no geometries found under $DATA_DIR"
NORMALIZED=()
for geometry in "${GEOMETRIES[@]}"; do
    stem=${geometry%.inp}
    [ -f "$DATA_DIR/$stem.inp" ] || die "geometry not found: $DATA_DIR/$stem.inp"
    NORMALIZED+=("$stem")
done
mapfile -t GEOMETRIES < <(printf '%s\n' "${NORMALIZED[@]}" | awk '!seen[$0]++')
N=${#GEOMETRIES[@]}

if [ -e "$RUN_DIR" ] && [ -n "$(ls -A "$RUN_DIR" 2>/dev/null)" ]; then
    die "run directory is not empty: $RUN_DIR (choose another --run-dir)"
fi
mkdir -p "$RUN_DIR/lsf" "$RUN_DIR/.cache" "$RUN_DIR/.matplotlib"
for backend in "${BACKENDS[@]}"; do
    mkdir -p "$RUN_DIR/$backend/parts" "$RUN_DIR/$backend/logs"
done
printf '%s\n' "${GEOMETRIES[@]}" > "$RUN_DIR/stems.txt"

if [ "$DRY_RUN" -eq 0 ]; then
    log "checking the Python environment"
    (
        # shellcheck disable=SC1090
        source "$REPO_ROOT/build/siesta-toolchain/install/env.sh"
        # shellcheck disable=SC1090
        source "$REPO_ROOT/build/siesta-native/env.sh"
        "$REPO_ROOT/.venv/bin/python" - <<'PY'
import asi4py, embasi, ffsim, h5py, matplotlib, mpi4py, numpy, pyscf
import qiskit, qiskit_fermions, scalapack4py
print("python environment OK")
PY
    ) || die "Python environment check failed (see the import error above); the benchmark needs the project's quantum/fermions/relabel extras"
fi

ARRAY_TEMPLATE=$(cat <<'TEMPLATE'
#!/bin/bash
#BSUB -q @QUEUE@
#BSUB -n @SLOTS@
#BSUB -M @MEMORY@
#BSUB -R "span[hosts=1]"
#BSUB -W @WALLTIME@
#BSUB -J "buty-@BACKEND@[1-@N@]"
#BSUB -o @RUN_DIR@/lsf/%J_%I.out
#BSUB -e @RUN_DIR@/lsf/%J_%I.err

set -euo pipefail
REPO_ROOT=@REPO_ROOT@
RUN_DIR=@RUN_DIR@
BACKEND=@BACKEND@
DATA_DIR=@DATA_DIR@
SELECTOR=@SELECTOR@
CAS_NELEC=@CAS_NELEC@
CAS_NORB=@CAS_NORB@
N_FROZEN_OCC=@N_FROZEN_OCC@
SIESTA_BASIS=@SIESTA_BASIS@
PYSCF_BASIS=@PYSCF_BASIS@
export XDG_CACHE_HOME="$RUN_DIR/.cache"

STEM=$(sed -n "${LSB_JOBINDEX}p" "$RUN_DIR/stems.txt")
if [ -z "$STEM" ]; then
    echo "no geometry for array index ${LSB_JOBINDEX}" >&2
    exit 2
fi
OUT="$RUN_DIR/$BACKEND/parts/$STEM"

source "$REPO_ROOT/build/siesta-toolchain/install/env.sh"
source "$REPO_ROOT/build/siesta-native/env.sh"
export VIRTUAL_ENV="$REPO_ROOT/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
@MULTIRANK_EXPORT@

echo "[$BACKEND/$STEM] start $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(hostname)"
common=(--backend "$BACKEND" --data-dir "$DATA_DIR" --out-dir "$OUT"
        --geometries "$STEM" --selector "$SELECTOR"
        --cas-size "$CAS_NELEC" "$CAS_NORB" --n-frozen-occ "$N_FROZEN_OCC"
        --solver fci --max-cycles 1 --mpi-ranks @MPI_RANKS@)
case "$BACKEND" in
    siesta)
        python "$REPO_ROOT/scripts/benchmarks/run_structural_scan.py" "${common[@]}" \
            --siesta-basis "$SIESTA_BASIS" \
            --siesta-energy-shift 0.1 --siesta-mesh-cutoff 200
        ;;
    pyscf)
        python "$REPO_ROOT/scripts/benchmarks/run_structural_scan.py" "${common[@]}" \
            --basis "$PYSCF_BASIS" --avas-ao-labels "N 2p" "C 2p" \
            --scf-max-cycle 200 --scf-newton
        ;;
    *)
        echo "unknown backend: $BACKEND" >&2
        exit 2
        ;;
esac
echo "[$BACKEND/$STEM] done $(date -u +%Y-%m-%dT%H:%M:%SZ)"
TEMPLATE
)

POST_TEMPLATE=$(cat <<'TEMPLATE'
#!/bin/bash
#BSUB -q @QUEUE@
#BSUB -n 1
#BSUB -M @POST_MEMORY@
#BSUB -W @POST_WALLTIME@
#BSUB -J "buty-post"
#BSUB -o @RUN_DIR@/lsf/%J.out
#BSUB -e @RUN_DIR@/lsf/%J.err

set -euo pipefail
REPO_ROOT=@REPO_ROOT@
RUN_DIR=@RUN_DIR@
N=@N@
BACKENDS="@BACKENDS_LIST@"
export XDG_CACHE_HOME="$RUN_DIR/.cache"
export MPLCONFIGDIR="$RUN_DIR/.matplotlib"

export VIRTUAL_ENV="$REPO_ROOT/.venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"

for backend in $BACKENDS; do
    echo "== merging $backend =="
    python "$REPO_ROOT/scripts/benchmarks/merge_structural_scan.py" \
        --parts-dir "$RUN_DIR/$backend/parts" \
        --out-dir "$RUN_DIR/$backend" \
        --expect "$N" --allow-partial
done

if [ -f "$RUN_DIR/pyscf/summary.csv" ] && [ -f "$RUN_DIR/siesta/summary.csv" ]; then
    echo "== comparing PySCF and SIESTA =="
    python "$REPO_ROOT/scripts/benchmarks/compare_structural_scan.py" \
        --pyscf-dir "$RUN_DIR/pyscf" \
        --siesta-dir "$RUN_DIR/siesta" \
        --out-dir "$RUN_DIR/compare"
fi
TEMPLATE
)

render_template() {
    # render_template TEMPLATE DEST BACKEND
    local template=$1 dest=$2 backend=$3
    local slots=1 mpi_ranks=1 multirank_export="# single-rank ASI"
    if [ "$backend" = siesta ] && [ "$RANKS_PER_GEOMETRY" -gt 1 ]; then
        slots=$((RANKS_PER_GEOMETRY + 1))
        mpi_ranks=$RANKS_PER_GEOMETRY
        multirank_export="export SIESTA_ASI_MULTIRANK=1"
    fi
    template=${template//@SLOTS@/$slots}
    template=${template//@MPI_RANKS@/$mpi_ranks}
    template=${template//@MULTIRANK_EXPORT@/$multirank_export}
    template=${template//@QUEUE@/$QUEUE}
    template=${template//@MEMORY@/$MEMORY}
    template=${template//@WALLTIME@/$WALLTIME}
    template=${template//@POST_MEMORY@/$POST_MEMORY}
    template=${template//@POST_WALLTIME@/$POST_WALLTIME}
    template=${template//@RUN_DIR@/$RUN_DIR}
    template=${template//@REPO_ROOT@/$REPO_ROOT}
    template=${template//@DATA_DIR@/$DATA_DIR}
    template=${template//@N@/$N}
    template=${template//@BACKEND@/$backend}
    template=${template//@SELECTOR@/$SELECTOR}
    template=${template//@CAS_NELEC@/$CAS_NELEC}
    template=${template//@CAS_NORB@/$CAS_NORB}
    template=${template//@N_FROZEN_OCC@/$N_FROZEN_OCC}
    template=${template//@SIESTA_BASIS@/$SIESTA_BASIS}
    template=${template//@PYSCF_BASIS@/$PYSCF_BASIS}
    template=${template//@BACKENDS_LIST@/${BACKENDS[*]}}
    printf '%s\n' "$template" > "$dest"
    chmod +x "$dest"
}

for backend in "${BACKENDS[@]}"; do
    render_template "$ARRAY_TEMPLATE" "$RUN_DIR/lsf/array-$backend.sh" "$backend"
done
POST_SCRIPT="$RUN_DIR/lsf/post.sh"
render_template "$POST_TEMPLATE" "$POST_SCRIPT" "post"

submit_script() {
    # submit_script SCRIPT [BSUS-OPTIONS...] -> job id on stdout
    local script=$1; shift
    local out jobid
    out=$(bsub "$@" < "$script" 2>&1) || {
        printf '%s\n' "$out" >&2
        return 1
    }
    printf '%s\n' "$out" >&2
    jobid=$(printf '%s\n' "$out" \
        | sed -n 's/.*Job <\([0-9][0-9]*\)>.*/\1/p' \
        | head -1)
    [ -n "$jobid" ] || {
        printf 'ERROR: cannot parse LSF job id from: %s\n' "$out" >&2
        return 1
    }
    printf '%s\n' "$jobid"
}

JOB_IDS=()
for backend in "${BACKENDS[@]}"; do
    script="$RUN_DIR/lsf/array-$backend.sh"
    if [ "$DRY_RUN" -eq 1 ]; then
        printf 'DRY-RUN: bsub < %s\n' "$script" >&2
        JOB_IDS+=("DRYRUN")
    else
        JOB_IDS+=("$(submit_script "$script")")
    fi
done

DEP=""
for jobid in "${JOB_IDS[@]}"; do
    dependency="ended($jobid)"
    DEP="${DEP}${DEP:+ && }${dependency}"
done

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'DRY-RUN: bsub -w "%s" < %s\n' "$DEP" "$POST_SCRIPT" >&2
    POST_JOB=DRYRUN
else
    POST_JOB=$(submit_script "$POST_SCRIPT" -w "$DEP")
fi

cat <<EOF

Butyronitrile LSF run
  run directory : $RUN_DIR
  geometries    : $N ($(printf '%s ' "${GEOMETRIES[@]}"))
  backends      : ${BACKENDS[*]}
  ranks/geom    : $RANKS_PER_GEOMETRY SIESTA (driver + N slots); 1 PySCF
  arrays        : ${JOB_IDS[*]}
  post job      : $POST_JOB (waits for: $DEP)
  queue         : $QUEUE (CPU only, -M $MEMORY, -W $WALLTIME)

Monitor:
  bjobs -A | grep -E 'buty-'
  bjobs -w ${JOB_IDS[*]}
  tail -f "$RUN_DIR"/lsf/*.out

Results:
  $RUN_DIR/<backend>/summary.csv
  $RUN_DIR/compare/ (when both backends ran)
EOF
