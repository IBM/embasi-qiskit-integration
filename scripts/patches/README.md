# Temporary SIESTA ASI reinitialization fix

`siesta-asi-embasi-fixes.patch` contains the **only SIESTA source change needed for
WF-in-DFT**: the two FFT reset fixes that make repeated `ASI_init`/`ASI_run`
cycles safe.  Apply it from the SIESTA source root:

```sh
git -C /path/to/siesta apply /path/to/embasi-qiskit-integration/scripts/patches/siesta-asi-embasi-fixes.patch
```

## Contents

1. **`Src/m_fft_gpfa.F`** — `fft_gpfa_trigs_reset` deallocates `trigs` but leaves
   `nold`; a second `ASI_init` with the same FFT length skips `setgpfa_alloc` and
   `gpfa` dereferences the deallocated table. Set `nold = -1` with the reset.
2. **`Src/fft.F`** — the same defect in `m_fft`'s `fft_trigs_reset`
   (`frsttime`/`OldMesh` were not reset), crashing the next `ASI_run` in
   `dhscf_init`/`poison`. Set `frsttime = .TRUE.` and `OldMesh = 0`.
3. **`Src/initatom.F`** — `hfx_gtos` (nao2gto's per-species Gaussian fits) is
   a module-level `allocatable, save` that `initatom` allocates whenever
   `gtos_wanted` is set but nothing ever deallocates. The first `ASI_init`
   with `QComp.Workflow NOHF` (the `siesta_eri="df"` path) leaves it
   allocated, and the second `ASI_run`'s `initatom` aborts with "Attempting
   to allocate already allocated variable 'hfx_gtos'". Deallocate a stale
   allocation before re-populating.

No modify-H / DFT-in-DFT patch is carried: the WF path uses `run_low_level`
(AB_LL SCF, A_LL noscf, `LayerEvaluator`) and never runs an embedded `A_HL` SCF.

## Validation

With the patch applied (Ubuntu 24.04, GCC 13, OpenMPI, ScaLAPACK):

- `scripts/check_siesta_asi_reinit.py --cycles 3` prints `REINIT_OK`.
- `SIESTA_ASI_REAL=1 pytest tests/test_siesta_asi_real.py` passes.
- `SIESTA_QCOMP_REAL=1 ASI_LIB_PATH=... SIESTA_PP_PATH=... pytest tests/test_siesta_qcomp_real.py`
  passes (about 5 minutes: the full WF path runs the embedding and QCOMP ERI
  generation several times).
- A real H2O/PBE/DZP WF-in-DFT run (A=O, neutral 6e in 7 A orbitals via
  `--a_nmos 3`, PBE low level, HF high level) completes through
  `projection_energy` with EmbASI's low-level A energy and the same-density
  reference; QCOMP's own `hfx_matrix` equals `2K` from the ERI provider exactly
  through its `d2s_indx` layout.
- `tests/test_siesta_qcomp_real.py` and `tests/test_siesta_molecule_matrix.py`
  call PySCF's FCI kernel on the SIESTA `h1`/`h2`/`e_core` and match
  `FCISolver` to 1e-9 Ha.  This is an exact same-pseudopotential comparison;
  no all-electron Gaussian low-level reference is used.

## QCOMP / WF-in-DFT build notes

The WF route additionally needs a QCOMP-enabled build (`SIESTA_WITH_QCOMP=ON`,
`SIESTA_WITH_HYBRIDXC=ON`, NetCDF).  Two build pitfalls caused real crashes:

- **libint must be 1.x with `MAX_AM_ERI=5`** (the bundled `External/libint`
  default).  Ubuntu's `libint-dev` 1.2.1 is built with `MAX_AM_ERI=7`; linking it
  makes SIESTA's `build_eri` table sizes disagree and H2O segfaults in
  `nao2gto`.  Build the submodule:
  `cmake -S External/libint -B libint_build -DMAX_AM_ERI=5 -DBUILD_FPIC=ON -DBUILD_SHARED_LIBS=OFF ...`
  and point `Libint_DIR`/`CMAKE_PREFIX_PATH` at its install.
- **QCOMP writes NetCDF with `NF90_MPIIO`**, so it needs a parallel NetCDF
  build.  A NetCDF library without MPI-IO aborts with
  `NetCDF: Parallel operation on file opened for non-parallel access`.  Build
  the MPI-enabled HDF5/NetCDF-C/NetCDF-Fortran stack with
  `scripts/build_parallel_netcdf.sh` (used by both the native build and the
  Docker image), or provide an existing parallel installation through
  `NC_CONFIG`/`NF_CONFIG`/`NETCDF_ROOT`.

h5py's bundled HDF5 can clash with an in-process flat-namespace NetCDF/HDF5
stack; the parallel stack is built with two-level namespaces on macOS, and the
ERI provider also falls back to a clean subprocess read if h5py cannot read the
file.

## Multi-rank ASI bridge (`siesta-asi-multirank.patch`)

A stock SIESTA ASI interface accepts exactly one MPI rank: `ASI_init` aborts if
the communicator has more than one process (`Src/asi_interface/asi_libcalls.F90`),
and `siesta_forces` refuses block-distributed orbital rows (`no_l /= no_u`).
The callbacks in `Src/asi_interface/asi_callbacks.F90` expand the local CSR
rows into a dense matrix, so a multi-rank SCF would otherwise hand ASI partial
matrices.

`siesta-asi-multirank.patch` keeps the SIESTA branch untouched and is applied
idempotently by `scripts/build_siesta_native.sh`.  It:

- accepts any communicator congruent to `MPI_COMM_WORLD`;
- drops the `no_l == no_u` requirement;
- adds dense `invoke_*_dense_real` callback entry points;
- at the five ASI call sites in `Src/siesta_forces.F90`, gathers the
  block-distributed rows into a full dense matrix with `MPI_Allreduce` (using
  `block_dist` and `index_local_to_global`), broadcasts imported matrices from
  rank 0, and scatters them back into the local rows.  The Hamiltonian's
  Rydberg→Hartree 0.5 factor and the modify-H 2.0 factor are applied at the
  gather/scatter boundary, matching the serial sparse callbacks;
- redirects SIESTA's ASI log to rank 0 only.

QCOMP's `nao2gto` Gaussian fitting and ERI generation are already
MPI-collective (`Src/nao2gto/nao2gto_parallel.F90`), so the expensive part uses
all ranks.  The high-level FCI/Qiskit solve remains on rank 0 and is broadcast
through `ipc.rank0_solve`.

The patch also fixes two QCOMP multi-rank defects that only appear with more
than one rank:

- **Rank-local NetCDF metadata.**  `qcomp_eris` defined `n_sparse`, `listh` and
  `hfx_matrix` from the local `hfx_sysdata%maxnh` (e.g. 51 vs 49 rows on two
  ranks) while writing the global `maxnhg` arrays, used the local `numh` array
  as the `numh`/`listhptr` write counts, and set the `hfx_matrix` `energy`
  attribute from each rank's slightly different `Ehfx`.  With 2 ranks the HDF5
  `enddef` flush/truncate took different paths: rank 0 blocked in
  `H5FD__mpio_truncate`'s `MPI_Barrier` while rank 1 was already in the
  collective `H5Dwrite`.  That collective mismatch was the apparent "QCOMP
  stall" (not a scaling limit).  The patch uses the global `maxnhg`/`nuotot`
  sizes and counts and broadcasts `Ehfx` from rank 0 before writing metadata.
- **Unconditional `hfx_gtos` deallocation.**  `siesta_end` deallocated
  `hfx_gtos` on every rank; rank 1 may never have allocated it (short basis
  probe/early exit), aborting clean-up with `Attempt to DEALLOCATE unallocated
  'hfx_gtos'`.  The deallocation is now guarded with `allocated()`.

**CPU-model dependence.**  QCOMP's Gaussian fitting/ERI arithmetic varies with
the CPU model (OpenBLAS kernel selection and the fitting tolerance): the same
1-rank input on `cccxc434` and on the benchmark node differs by ~3.8 mHa in the
high-level energy, while the sparsity, `hfx_matrix`, `d2s_indx` and stored
quartet count (12,036,771) agree; only the ERI array contents/order hash
differs.  Validate multi-rank accuracy against a **same-node** 1-rank control,
not an absolute total from another CPU model.

The workflow keeps EmbASI in its **serial array-communication mode**
(`parallel=False`) when `SIESTA_ASI_MULTIRANK=1`: EmbASI's `parallel=True`
path expects BLACS descriptors from the QM code, while this patch supplies full
dense matrices and rank-0 broadcast (`embedding.py` selects the mode
automatically).  Do not enable EmbASI's NPScal path together with the dense
bridge.

Run one geometry under `mpirun -n N` with `SIESTA_ASI_MULTIRANK=1` (the Python
adapter otherwise refuses >1 rank).  In the scan driver, `--mpi-ranks N` runs
the workflow under `mpirun` while the driver itself stays serial; the LSF
submitter's `--ranks-per-geometry N` reserves N+1 slots per SIESTA task for
that reason.  A libsiesta built without this patch still aborts/refuses
multi-rank runs.  The Docker harness applies only the FFT patch and remains
single-rank.

The patch is always applied by the native build; there is no separate serial
build.  The same library runs at one rank (no `mpirun`, or `mpirun -n 1`) or
over N ranks under `mpirun`.  Multi-rank is validated and preferred for CPU
scans: on butyronitrile geometry 08 on the same node
(`cccxc520`), the patched 1-rank run reproduced the stock benchmark exactly
(`E_emb = -35.13230218286546 Ha`, 1737 s) and the 2-rank run matched it to
6.1e-9 Ha in 1375 s (1.26x), with every diagnostic term within 3e-8 Ha.  The
patch also fixed the QCOMP parallel-NetCDF metadata and `hfx_gtos` cleanup
defects described above; a stock libsiesta without it still refuses multi-rank
runs.  The LSF submitter defaults to two ranks; use one rank for a stock
library.  QCOMP's fitting/ERI arithmetic varies with CPU model (~mHa), so
validate against a same-node 1-rank control.

Removal condition: delete this patch when upstream SIESTA's ASI interface
gathers its block-distributed matrices internally and removes the one-rank
guards (track `asi_libcalls.F90` and the `no_l` check in `siesta_forces.F90`),
and when upstream QCOMP writes global NetCDF metadata and guards the
`hfx_gtos` clean-up, or when EmbASI's SIESTA adapter is replaced by a backend
that consumes distributed matrices directly.  Removal checklist (grep
`TODO(asi-multirank-patch)`):

- delete `siesta-asi-multirank.patch` (including the `qcomp_eris.F90` NetCDF
  metadata and `siesta_end.F` `hfx_gtos` hunks) and its application in
  `build_siesta_native.sh` (`MULTIRANK_PATCH`, `MULTIRANK_PATCH_HASH`,
  `multirank_patch_sha256`);
- remove the `SIESTA_ASI_MULTIRANK` gate from
  `src/embasi_qiskit_integration/backends/siesta.py`; the
  `--mpi-ranks`/`--ranks-per-geometry` plumbing can then become unconditional
  (or be dropped if upstream ASI no longer needs an explicit launch);
- remove the `parallel_arrays = False` exception in
  `src/embasi_qiskit_integration/embedding.py` once EmbASI's SIESTA adapter
  consumes distributed matrices directly;
- remove the multi-rank caveats from the README and benchmark docs;
- keep the `output_path` rank-0 guard in `embedding.py`: that is a general MPI
  correctness fix, not part of this patch.

### Validation

Butyronitrile geometry 08, benchmark AO-avas CAS(4,4) DZP protocol, both cases
on the same node (`cccxc520`):

- patched 1-rank: `E_emb = -35.13230218286546 Ha`, 1737 s -- exactly the stock
  benchmark (`E_emb`, `E_low_total`, `E_low_A`, `E_high_A`, `correction`,
  `projector_leak`, `rdm1_trace` all identical);
- patched 2-rank (`mpirun -n 2`, `SIESTA_ASI_MULTIRANK=1`, EmbASI
  `parallel=False`): `E_emb = -35.13230218892392 Ha` (6.1e-9 Ha difference),
  **1375 s, 1.26x faster**; all diagnostic terms agree to <=3e-8 Ha;
- patched 4-rank probe on a second node (`cccxc559`), against its own same-node
  1-rank control: `E_emb = -35.132302157114 Ha` (2.6e-8 Ha difference, terms
  <=3.9e-8) in **860 s vs 1109 s (1.29x)**.  Scaling saturates (2-rank 1.26x,
  4-rank 1.29x): two ranks are the efficient default, four shave a little wall
  time for twice the cores;
- the earlier 2-rank failures were the QCOMP NetCDF metadata mismatch (rank 0
  in `H5FD__mpio_truncate`'s barrier, rank 1 in the collective `H5Dwrite`) and
  the unguarded `hfx_gtos` deallocation; both are fixed by this patch;
- a 1-rank run on `cccxc434` with the same input differs by ~3.8 mHa in
  `E_high_A` from `cccxc520` (node/CPU-dependent QCOMP fit/ERI arithmetic), so
  multi-rank accuracy is judged against a same-node 1-rank control.

The LSF logs are kept under `analysis/multirank-test/` (git-ignored).

## Collinear-spin ASI bridge (`siesta-asi-spin.patch`)

A stock SIESTA ASI interface is unpolarized: `ASI_init` aborts on
`spin%none == false` (`Src/asi_interface/asi_libcalls.F90`) and
`siesta_forces` rejects it again before the callbacks
(`Src/siesta_forces.F90`).  Every ASI call site also hardcodes
`1_c_int, 1_c_int` and `Dscf(:,1)`/`H(:,1)`, i.e. spin channel 1 only.

The rest of the stack is already spin-resolved:

- the ASI ABI's callbacks take one-based `iK, iS`, and
  `ASI_get_nspin()` returns `spin%spinor` (1 unpolarized, 2 collinear);
- `asi4py` stores matrices keyed by `(iK, iS)`;
- EmbASI's `ham_saving_callback`/`dm_saving_callback`/`ovlp_saving_callback`
  convert to zero-based `(PiS, PiK)` and `SpinKpointArray` is built for
  `n_spins = ASI_get_nspin()`;
- QCOMP's `eri_indx`/`eri_vals` are spin-independent (`n_spin` only dimensions
  `hfx_matrix`), so the Python ERI provider needs no change.

`siesta-asi-spin.patch` is applied idempotently by
`scripts/build_siesta_native.sh` after the multi-rank patch.  It:

- replaces both unpolarized guards with a `spin%spinor > 2` rejection (collinear
  spin is supported; non-collinear/spin-orbit matrices are complex and stay out
  of scope);
- loops each of the five ASI call sites over `asi_ispin = 1, spin%spinor`,
  passes `asi_ispin` in the `iS` slot, and gathers/scatters
  `Dscf(:,asi_ispin)` / `H(:,asi_ispin)`;
- keeps the modify-H base copy per channel (`base_h(:,:)`).

The Python adapter enables the path only with `SIESTA_ASI_SPIN=1` (the native
build always contains the patch; a stock `libsiesta` built elsewhere does not).
`--unrestricted True` selects a `Spin collinear` mean field; seeding it uses
`--siesta_init_magmoms` (ASE writes the values as `DM.InitSpin`) and, for a
fixed total spin, `--siesta_spin_fix` (`FixSpin`/`TotalSpin`, with `TotalSpin`
in units of `2S`).  A `--spin` value *without* `--unrestricted` needs no patch:
the mean field stays unpolarized and only the restricted downfold's active-space
sector is open shell.

Removal condition: delete this patch when upstream SIESTA's ASI interface loops
its callbacks over `spin%spinor` itself and relaxes the unpolarized guards.
Removal checklist (grep `TODO(asi-spin-patch)`):

- delete `siesta-asi-spin.patch` and its application in
  `build_siesta_native.sh` (`SPIN_PATCH`, `SPIN_PATCH_HASH`,
  `spin_patch_sha256`);
- remove the `SIESTA_ASI_SPIN` gate from
  `src/embasi_qiskit_integration/backends/siesta.py`;
- drop the `spin%spinor` caveat from that backend's docstring.

`TODO(siesta-asi-embasi-fixes)`: delete this directory's FFT patch and build
notes once the reinit fix is upstreamed; `TODO(asi-multirank-patch)`: delete the
multi-rank patch and its gates once upstream ASI supports distributed matrices;
`TODO(asi-spin-patch)`: delete the spin patch and its `SIESTA_ASI_SPIN` gate
once upstream ASI loops over spin channels.
