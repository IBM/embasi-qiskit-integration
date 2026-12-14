# Full native SIESTA-QCOMP/ASI build from scratch

This is the complete Linux walkthrough for a machine where the compilation
toolchain is **not** available: no MPI, no BLAS/LAPACK/ScaLAPACK, no FFTW and
no root.  Two scripts do the work:

| Script | Builds | Installs under |
| --- | --- | --- |
| `scripts/build_siesta_toolchain.sh` | OpenMPI 4.1.6, OpenBLAS 0.3.28, ScaLAPACK 2.2.0, FFTW 3.3.10, zlib 1.3.1 only if the host copy is not linkable | `build/siesta-toolchain/install` |
| `scripts/build_siesta_native.sh --parallel-netcdf` | cached MPI HDF5 + NetCDF-C + NetCDF-Fortran, bundled libint (`MAX_AM_ERI=5`) and SIESTA (`qcomp-5.4-asi`, ASI + QCOMP + hybrid-XC) | `build/siesta-native` |

No Docker, no `sudo`, no package manager.  The result is
`build/siesta-native/build/Src/libsiesta.so`, loaded in-process by EmbASI.

For option details see [`BUILD_SIESTA_NATIVE.md`](BUILD_SIESTA_NATIVE.md) (and
`--help` on either script).  This page is the end-to-end path.

## 1. Host prerequisites

The toolchain script builds MPI and the math libraries, but **not compilers**.
The host must already provide:

- GCC >= 9 with `gcc`, `g++` and `gfortran` (C++ is required by libint 1.x);
- `make`, CMake >= 3.20, `pkg-config`, `git`, `curl`, `tar`, `gzip`
  (`ninja` is used when present).

On a login node with root, install them with:

```sh
# RHEL/Rocky/Alma 9
sudo dnf groupinstall "Development Tools"
sudo dnf install gcc-gfortran cmake ninja-build pkgconf-pkg-config git \
  curl tar gzip zlib-devel autoconf automake libtool m4 bison flex perl

# Debian/Ubuntu
sudo apt install build-essential cmake ninja-build gfortran g++ gcc make \
  pkg-config git curl tar gzip zlib1g-dev autoconf automake libtool m4 bison flex perl
```

If there is no root and no compiler at all, this script cannot bootstrap one;
use a node that has the development tools, ask an administrator, or provide a
prebuilt GCC (then pass `--cc`, `--cxx`, `--fc`).  MPI and the math libraries
can always be built without root.

Check the host and the current component state before building (this changes
nothing):

```sh
scripts/build_siesta_toolchain.sh --check-only
```

It prints the compiler versions, the base tools, and whether MPI/OpenBLAS/
ScaLAPACK/FFTW/zlib are already built in the prefix, available on the host, or
missing.  It exits non-zero only when the host itself cannot run the build.

## 2. Build the toolchain

```sh
scripts/build_siesta_toolchain.sh --jobs "$(nproc)"
```

On an HPC cluster, add `--openblas-dynamic-arch` when the build host (usually a
login node) has a different CPU model from the compute nodes.  OpenBLAS
otherwise compiles kernels for the build host only and can fail with an illegal
instruction on the compute nodes; `DYNAMIC_ARCH=1` selects the kernel at run
time.  The other components are built with generic `-O2` code.

A cold build downloads about 45 MB (checksums are pinned in the script),
extracts the sources, and takes roughly 20-30 minutes on a 64-core node
(OpenMPI is the longest step; small nodes take longer).  Everything is
installed under `build/siesta-toolchain/install`:

```
install/bin/mpicc mpicxx mpifort mpirun     OpenMPI
install/lib/libopenblas.so                  BLAS + LAPACK
install/lib/libscalapack.so                 ScaLAPACK
install/lib/libfftw3.so libfftw3_threads.so FFTW (double precision)
install/lib/pkgconfig/{ompi,mpi,openblas,blas,lapack,scalapack,fftw3}.pc
install/env.sh                              environment for the SIESTA build
install.work/{downloads,src,build,logs,probe}
```

After every component build the script compiles and runs probes: an MPI C and
Fortran `mpi_f08` program under `mpirun`, OpenBLAS `DGEMM`/`DSYEV`, a ScaLAPACK
`NUMROC` call under MPI, and an FFTW plan.  A rerun with unchanged inputs is a
cache hit and takes about five seconds, probes included.

Useful variants:

```sh
# dedicated prefix and work directory
scripts/build_siesta_toolchain.sh --prefix "$HOME/opt/siesta-toolchain" \
  --work-dir "$HOME/scratch/siesta-toolchain-work"

# reuse host MPI/math libraries instead of building them
scripts/build_siesta_toolchain.sh --system-mpi --system-blas \
  --system-scalapack --system-fftw

# force a full rebuild, or drop the downloads afterwards
scripts/build_siesta_toolchain.sh --clean
scripts/build_siesta_toolchain.sh --cleanup
```

`--system-mpi` honours `MPICC`/`MPICXX`/`MPIFC` (or `mpicc`/`mpicxx`/
`mpifort` from `PATH`); a system ScaLAPACK must be linked against that MPI.
`--clean` keeps the downloads and extracted sources.

## 3. Build SIESTA

```sh
source build/siesta-toolchain/install/env.sh
scripts/build_siesta_native.sh --parallel-netcdf --jobs "$(nproc)"
```

`env.sh` exports `MPICC`/`MPICXX`/`MPIFC`/`MPIF90`, `MPI_HOME`, `PATH`,
`LD_LIBRARY_PATH`, `CMAKE_PREFIX_PATH`, `PKG_CONFIG_PATH`, `BLAS_LIBRARY`,
`LAPACK_LIBRARY=NONE` and `SCALAPACK_LIBRARY`, plus
`OMP_NUM_THREADS=1`/`OPENBLAS_NUM_THREADS=1`.  `build_siesta_native.sh`
therefore needs no extra flags; `--parallel-netcdf` makes it build the MPI
HDF5/NetCDF-C/NetCDF-Fortran stack with this MPI (QCOMP writes ERIs with
`NF90_MPIIO`, so a serial NetCDF is not usable).

The native script then:

1. clones `git@gitlab.com:qcomp4dft/dft/siesta.git`, branch `qcomp-5.4-asi`
   (default; `--remote`/`SIESTA_REMOTE`, `--branch`/`SIESTA_BRANCH`);
2. initializes only the required public submodules;
3. applies the maintained FFT-reinit, multi-rank and collinear-spin patches
   once, idempotently;
4. builds the bundled `External/libint` with `MAX_AM_ERI=5` (a distro libint
   built with 7 segfaults in `nao2gto`);
5. configures and builds SIESTA with `SIESTA_WITH_ASI=ON`,
   `SIESTA_WITH_QCOMP=ON`, `SIESTA_WITH_HYBRIDXC=ON`,
   `BUILD_SHARED_LIBS=ON`, MPI, ScaLAPACK, parallel NetCDF and FFTW;
6. installs under the stage root and writes `<stage-root>/env.sh`.

The default stage root is `build/siesta-native`.  If the clone needs
credentials this session does not have, either export a working SSH command or
remote first:

```sh
export GIT_SSH_COMMAND='ssh -i /path/to/key -o BatchMode=yes'
export SIESTA_REMOTE='https://credentialed-url/...'   # or a local mirror
scripts/build_siesta_native.sh --parallel-netcdf
```

or point the script at an existing checkout and let it use the current HEAD
(its submodules are still initialized from their public remotes):

```sh
scripts/build_siesta_native.sh --parallel-netcdf \
  --siesta-src "$HOME/src/siesta-qcomp"
```

Other useful options: `--stage-root`, `--build-dir`, `--install-prefix`,
`--update` (fetch and reset a managed clone), `--no-fetch` (fully initialized
checkout, no network), `--clean`, `--force`.  A cold build with the NetCDF
stack, libint and SIESTA takes roughly 5-15 minutes on a 64-core node (longer
on small nodes); reruns with the same commit, patch and build configuration
are cache hits.

Expected outputs:

```
build/siesta-native/build/Src/libsiesta.so     in-process ASI library
build/siesta-native/install/...                CMake install of SIESTA
build/siesta-native/siesta-src                 managed clone
build/siesta-native/parallel-netcdf/install    parallel HDF5 + NetCDF
build/siesta-native/libint-install             libint, MAX_AM_ERI=5
build/siesta-native/env.sh                     environment for the test
```

The native build also **always** applies
[`patches/siesta-asi-multirank.patch`](patches/README.md) and
[`patches/siesta-asi-spin.patch`](patches/README.md); there is no separate
serial or unpolarized-only build.  The same library runs at one rank (no
`mpirun`, or `mpirun -n 1`) or over N MPI ranks (`SIESTA_ASI_MULTIRANK=1` with
`mpirun -n N`; the high-level FCI/Qiskit solve stays on rank 0 and is
broadcast), and opts into collinear spin with `SIESTA_ASI_SPIN=1`.  For the structural scan use `run_structural_scan.py --mpi-ranks N`,
or the LSF submitter's `--ranks-per-geometry N`; a stock ASI library built
elsewhere without the patch still refuses N > 1.  Multi-rank is validated and
preferred for CPU scans: on
butyronitrile geometry 08 on the same node, the patched 1-rank run reproduced
the stock benchmark exactly and the 2-rank run matched it to 6.1e-9 Ha while
running 1.26x faster (1375 s vs 1737 s); a 4-rank probe matched its same-node
1-rank run to 2.6e-8 Ha at 1.29x (860 s vs 1109 s), so scaling saturates and
two ranks remain the default.  The patch also fixes QCOMP's
parallel-NetCDF metadata and `hfx_gtos` cleanup.  QCOMP's fitting/ERI
arithmetic varies with CPU model (~mHa), so compare multi-rank runs against a
same-node 1-rank control.  The patch's removal condition and checklist are in
[`patches/README.md`](patches/README.md).

## 4. Verify the build

```sh
source build/siesta-native/env.sh
ldd build/siesta-native/build/Src/libsiesta.so | \
  grep -E 'mpi|scalapack|openblas|netcdf|fftw|gfortran'
nm -D build/siesta-native/build/Src/libsiesta.so | grep -i ' ASI_'
```

`env.sh` sets `ASI_LIB_PATH` to the built library, `SIESTA_PP_PATH` to the
clone's `Tests/Pseudos`, `PYTHONPATH` to `src/`, `LD_LIBRARY_PATH` to the
runtime libraries and `SIESTA_QCOMP_REAL=1`.

## 5. Python environment for the real test

The library build does not need Python, but the opt-in real WF-in-DFT test
does.  This mirrors the Docker bootstrap (Python 3.12, mpi4py built against the
toolchain MPI, the ASI wrapper from the SIESTA clone, EmbASI from git):

```sh
source build/siesta-toolchain/install/env.sh    # MPICC/mpicc for mpi4py
source build/siesta-native/env.sh               # ASI_LIB_PATH, PYTHONPATH
uv venv --python 3.12 .venv
source .venv/bin/activate

uv pip install numpy scipy ase mpi4py scalapack4py pyscf h5py \
  pydantic pydantic-settings pytest matplotlib
uv pip install --no-deps build/siesta-native/siesta-src/asi-tests/asi/pyasi
uv pip install --no-deps "embasi @ git+https://github.com/tamm-cci/EmbASI.git@qm-code-adapter"
```

`matplotlib` is only needed by `compare_structural_scan.py` for the benchmark
figures.  The benchmark scripts additionally need the project's
quantum/fermions/relabel extras (Qiskit itself is a core dependency):

```sh
uv pip install ".[quantum,fermions,relabel]"
```

Run the real test (about 5-12 minutes; QCOMP's Gaussian fitting dominates):

```sh
SIESTA_QCOMP_REAL=1 python -m pytest -q tests/test_siesta_qcomp_real.py
```

The test needs `asi4py >= 1.4.10` (the clone's `pyasi` is the flavour-3
version), `ASI_LIB_PATH`, `SIESTA_PP_PATH`, and one MPI rank.  The ASI
interface supports unpolarized Gamma-point sampling and the WF-in-DFT/PBE
path.  Import PySCF before `libsiesta` (the test does) so h5py's HDF5 does not
meet a conflicting HDF5 loaded through NetCDF.

The butyronitrile structural scan can be submitted as an LSF job array with
`scripts/benchmarks/submit_butyronitrile_lsf.sh`; see
[`benchmarks/README.md`](../benchmarks/README.md#lsf-job-array).

## 6. Known build pitfalls (handled by the scripts)

- **OpenMPI and IBM Spectrum Scale.** OpenMPI 4.1.x's GPFS component does not
  compile against newer Spectrum Scale headers (`gpfsSetReplication_t` lost
  `reserved`); the toolchain builds with `--without-gpfs`.
- **ScaLAPACK 2.2.0 and GCC >= 10.** `IGAMX2D` is called with array and scalar
  arguments through an implicit interface; the toolchain adds
  `-fallow-argument-mismatch`.
- **NetCDF-C and `xml2-config`.** NetCDF-C's configure demands the libxml2
  development package even with DAP disabled; the parallel-NetCDF helper
  passes `--disable-libxml2` and uses the bundled parser.
- **CMake 4 and old policy declarations.** Both scripts export
  `CMAKE_POLICY_VERSION_MINIMUM=3.5` for libint 1.x, ScaLAPACK 2.2.0 and their
  nested projects.
- **libint.** Always use SIESTA's bundled 1.x with `MAX_AM_ERI=5`; a distro
  libint uses 7 and crashes H2O in `nao2gto`.
- **NetCDF.** Parallel I/O is mandatory for QCOMP ERIs; the helper rejects a
  non-parallel NetCDF and runs an `NF90_MPIIO` probe before SIESTA is built.

Logs are kept under `build/siesta-toolchain/install.work/logs/` and
`build/siesta-native/parallel-netcdf/work/logs/` (or the corresponding
`--work-dir`); `--clean`/`--force` rebuild the build trees while keeping the
downloads, and every component has a stamp so unchanged reruns do nothing.

## 7. Disk and cache summary

| State | Default location | Removed by |
| --- | --- | --- |
| Toolchain install + stamps + `env.sh` | `build/siesta-toolchain/install` | `build_siesta_toolchain.sh --clean` |
| Toolchain downloads/sources/build trees | `build/siesta-toolchain/install.work` | `--cleanup` (after success) |
| NetCDF stack install + stamps | `build/siesta-native/parallel-netcdf/install` | `build_siesta_native.sh --clean` |
| libint and SIESTA build trees | `build/siesta-native/libint-*`, `build/siesta-native/build` | `build_siesta_native.sh --clean` |
| SIESTA clone and install prefix | `build/siesta-native/siesta-src`, `build/siesta-native/install` | never by `--clean`; remove manually |
| `libsiesta.so` environment | `build/siesta-native/env.sh` | regenerated on each build |

All of `build/` is git-ignored, so these trees never enter the repository.

## 8. Validation status

This walkthrough was run end-to-end on RHEL 9.8 (x86-64, GCC 11.5, 64 jobs,
no root, no system MPI or math libraries) on 2026-12-01:

- toolchain: OpenMPI 4.1.6, OpenBLAS 0.3.28, ScaLAPACK 2.2.0 and FFTW 3.3.10
  built from the pinned tarballs; all five runtime probes passed; a cold run
  took about 26 minutes, a cached rerun about 5 seconds;
- parallel NetCDF stack: HDF5 1.14.6 + NetCDF-C 4.9.3 + NetCDF-Fortran 4.6.2,
  `nc-config --has-parallel4=yes`, `NF90_MPIIO` probe OK;
- SIESTA: commit `0c70c9f` of `qcomp-5.4-asi`, bundled libint with
  `MAX_AM_ERI=5`, `SIESTA_WITH_ASI=ON`, `SIESTA_WITH_QCOMP=ON`,
  `SIESTA_WITH_HYBRIDXC=ON`, `SIESTA_WITH_NCDF_PARALLEL=TRUE`; a cold build
  took about 7 minutes and a cached rerun about 9 seconds;
- `build/siesta-native/build/Src/libsiesta.so` (23 MB) loads in-process with
  `dlopen(RTLD_NOW)` and exports `ASI_init`, `ASI_run`, `ASI_get_*`,
  `ASI_energy`, `ASI_finalize`; `ldd` resolves MPI, ScaLAPACK, OpenBLAS, FFTW,
  NetCDF, HDF5 and `libgfortran` from the prefixes above;
- the butyronitrile structural scan submitted as an LSF job array (18
  geometries per backend, one CPU each, CPU-only queue) completed **18/18**
  for both PySCF and SIESTA and produced the comparison CSV/JSON/figures
  (`analysis/` is git-ignored).

The real `tests/test_siesta_qcomp_real.py` run additionally needs the Python
environment from section 5 (it is not installed by the two build scripts).
