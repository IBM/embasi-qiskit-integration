# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

### Changed
- SQD now runs on `qiskit-sqd` (>=1.0), the successor of the deprecated
  `qiskit-addon-sqd`; the `quantum` extra installs it instead. The loop's interface is
  unchanged. `sci_solver="qiskit_addon_sqd"` keeps its name, while the diagnostics now
  report `"solver": "qiskit-sqd"` and `"qiskit-sqd:solve-sci"`. qiskit-sqd requires
  PySCF >=2.15. The `sci-solvers` extra still pulls in `qiskit-addon-sqd`, which
  `run_sqd` imports with the MPI environment hidden, as it does for qiskit-sqd.
- `--spin` without `--unrestricted` no longer requests a spin-polarized mean field. It
  fixes the active-space M_s sector while the reference stays spin-paired (even 2M_s
  only): the restricted downfold keeps A's electron count fixed and reclassifies
  `spin/2` occupied/virtual columns into a singly occupied block. A spin-polarized mean
  field now requires `--unrestricted` explicitly, which also keeps
  `--spin_downfold` tied to a real spin axis.
- Qiskit is now a core dependency (`qiskit>=1.0`), not part of the `quantum`
  extra: the package's circuit modules import it unconditionally. The
  `quantum` extra now contains only `qiskit-aer`, `qiskit-addon-sqd` and
  `ffsim`.
- The parallel-NetCDF helper passes `--disable-libxml2` (DAP is disabled, so
  the bundled parser suffices) and the native build finds libint's pkg-config
  file under `lib64` as well as `lib`.  The toolchain can build OpenBLAS with
  `DYNAMIC_ARCH=1` for clusters whose login and compute nodes differ.
- `qiskit-fermions` moves from 0.1.x to `>=0.3.1,<0.4`. Since 0.2 the preset
  Jordan–Wigner `Evolution` synthesis no longer simplifies its image, so the SqDRIFT
  pass manager wraps it in `simplify(jordan_wigner)` (otherwise `method="exact"` fails
  `PauliEvolutionGate`'s complex-coefficient check). The relabel excitation gather maps
  each gate's local mode indices through its `qargs`, as `RelabelModes` now does, and
  the non-contiguous group-weight fallback uses `grouping.group_coeff_means` (the
  removed `FermionOperator.group_weights()` replacement). Circuits and permutations
  are bit-identical to 0.1.0 for the same seed (N2 CAS(8o,10e), optimize off, HiGHS
  and CP-SAT).

### Added
- SIESTA ASI collinear-spin support through the maintained
  `scripts/patches/siesta-asi-spin.patch`, applied by the native build: the two
  unpolarized guards are relaxed and the five ASI call sites loop over
  `spin%spinor` (collinear only; non-collinear stays rejected). `SIESTA_ASI_SPIN=1`
  opts the Python adapter in, `--unrestricted True` writes `Spin collinear`, and the
  layer evaluators, per-spin density check and fingerprint follow `n_spin=2`. New
  `--siesta_init_magmoms` (`DM.InitSpin`) and `--siesta_spin_fix`
  (`FixSpin`/`TotalSpin`) seed and constrain the solution; QCOMP's ERI values are
  spin-independent, so the WF path needs no ERI change. A stock libsiesta still
  refuses a polarized mean field with a message pointing at the patch.
- torch-sci's multi-GPU machinery is used automatically: when no device choice is
  given, the SQD solve selects all visible CUDA devices through torch-sci's
  batch-parallel `devices=` dispatch. New `--torch_sci_devices` and
  `--torch_sci_distributed` options on both the embedding workflow and the `solve`
  CLI; contradictory selections are rejected. The workflow refuses an externally
  launched `distributed=` group (torchrun/srun, `WORLD_SIZE` > 1), which needs every
  launcher rank inside the solve.
- Native SIESTA toolchain builder (`scripts/build_siesta_toolchain.sh`) for
  Linux hosts without root, MPI or the math libraries: OpenMPI, OpenBLAS,
  ScaLAPACK, FFTW and (when needed) zlib from pinned, checksum-verified sources
  with per-component stamps, runtime probes and a generated `env.sh`.
- LSF job-array tooling for the butyronitrile scan
  (`scripts/benchmarks/submit_butyronitrile_lsf.sh`,
  `scripts/benchmarks/merge_structural_scan.py`): one CPU-only task per
  geometry, a dependent merge/compare job, and `--ranks-per-geometry` for
  multi-rank SIESTA.
- SIESTA ASI multi-rank support through the maintained
  `scripts/patches/siesta-asi-multirank.patch`, applied by the native build:
  `SIESTA_ASI_MULTIRANK=1` lets the SIESTA/QCOMP layer use N MPI ranks while
  the high-level FCI/Qiskit solve stays on rank 0 and is broadcast.  The
  native build always applies the patch -- there is no separate serial build;
  one rank (no `mpirun`, or `mpirun -n 1`) is a runtime choice.  Validated
  on butyronitrile geometry 08 on the same node: two ranks match the one-rank
  energy to 6.1e-9 Ha and run 1.26x faster (1375 s vs 1737 s); a 4-rank probe
  matches its same-node one-rank run to 2.6e-8 Ha at 1.29x (860 s vs 1109 s),
  so scaling saturates and two ranks are the default.  The patch also
  fixes QCOMP's rank-local parallel-NetCDF metadata and an unguarded
  `hfx_gtos` deallocation.  A stock libsiesta still refuses multi-rank runs;
  QCOMP fitting/ERI arithmetic varies with CPU model (~mHa), so compare
  against a same-node one-rank control.
- Initial open-source release of `embasi-qiskit-integration`, coupling EmbASI
  projection-based embedding with the Qiskit SQD stack.
- SqDRIFT mode relabeling (`build_sqdrift_circuits(optimize=True)`, on by default
  when the new `relabel` extra is installed):
  `qiskit-fermions`' `RelabelModes` reorders the fermionic modes to minimize the
  excitation span, shortening the circuits (N2 CAS(8o,10e): per-draw depths
  390/202/413 → 369/153/273). The solver seam is `circuit_generator.relabel.
  NativeHighsSolverAdapter` (native appsi HiGHS with `load_solution=False`, so an
  infeasible solve degrades to "no permutation" instead of poisoning the batch).
- `circuit_run.permutation`: `unpermute_counts`, `unpermute_counts_list` and
  `unpermute_bitstrings`, which map sampled bitstrings from a relabeled mode order
  back to the original. **Required** for relabeled circuits: raw counts are in the
  permuted basis and have ~1.0 total variation distance from the truth. `SQDSolver`
  applies it per circuit *before* pooling, and `resolve_initial_state` reads
  `metadata["permutation"]` so the reference determinant is prepared in the
  matching order — relabeling is therefore transparent to `SQDSolver` callers, and
  the SQD energy is unchanged while the circuits get shorter.
- Relabel permutation cache: the excitation-span model depends only on a draw's
  sampled excitations, not on `time`, so its permutation is cached by a content hash
  of the model (in memory, and for a sharded build in a directory shared by the
  workers, with a per-model lock). A `time` sweep solves each draw once instead of
  once per time, and all of a draw's circuits share one permutation.
  `relabel_cache_dir` keeps that directory for reuse across builds. The worker pool
  is capped at the number of distinct draws when relabeling.
- CP-SAT relabel backend: `relabel_solver="cpsat"` (the default; `"highs"` keeps the
  MILP) solves the default objective with OR-Tools CP-SAT, with `cpsat_workers` (default 1)
  threads per solve and `cpsat_deterministic` (default False) for reproducible
  interleaved search. On 8 threads it gives far shallower circuits than HiGHS above
  ~16 modes (2-qubit depth at 64 modes: 448 with HiGHS at 60 s, 232 with CP-SAT at
  5 s). `ortools` joins the `relabel` extra. Exposed on `build_sqdrift_circuits`,
  `SQDSolver`, the `solve` CLI and `scripts/embedding_workflow.py`.
- `per_time_randomization` (default False) seeds each evolution time's qDRIFT draws
  from a hash of `(seed, i, time)` instead of sharing `seed + i` across times.
- `relabel_cache` (default True) and `highs_deterministic` (default False) switch
  the permutation cache off and pin each HiGHS solve to one thread, for reproducing
  builds made before either change.

- Parallel SqDRIFT generation: `build_sqdrift_circuits(workers=N)` (and
  `SQDSolver(workers=N)` / `--workers`) shards each combination's randomizations
  into contiguous seed-chunks across processes, byte-identical to the sequential
  build (N2 CAS(8o,10e), 8 draws with relabeling: 81.5s → 12.5s at `workers=8`).
  A process-local operator cache in `circuit_generator.operator` keeps the operator
  construction to once per worker.
- Noise-aware layout selection. New modules `circuit_run.layout` (chain search,
  coupling-map pruning, joint-readout-fidelity ranking, adaptive threshold
  relaxation), `circuit_run.metrics` (per-qubit readout error, xslow flip fidelity,
  TREX fidelities) and `circuit_run.characterisation` (the `samplomatic` twirl
  program, twirl correction, and the compose helpers `characterise_readout` /
  `select_readout_layout`); `circuit_run.backend` gains `build_pinned_pass_manager`,
  `read_noise_from_backend`, `virtual_to_physical` and `edges_along_layout`.

  `RuntimeSampler(enable_readout_characterisation=True)` (also `--sampler runtime
  --enable_readout_characterisation true`) measures the device before submitting,
  prunes qubits above `readout_error_threshold` (0.03), pins the best 1-D chain, and
  transpiles over the pruned map with `target=` rather than `backend=` so gate
  durations survive. Defaults `n_rand_twirl=300`, `n_shots_per_twirl=25`,
  `hot_coupler_ps=False`, and **off by default** — it costs
  an extra job. Refused on simulated backends, whose "measured" readout error is
  only their configured noise model; a characterisation failure logs and falls back
  to the default-layout transpile rather than losing the run. Every run now records
  the layout used, the backend's reported noise and the per-edge errors along that
  layout on `sampler.hardware_characterisation`.

  Note there is deliberately no sampler-side `resilience_level` (not a
  `SamplerOptions` field in the pinned runtime version) and no session sizing: the
  sampler submits a single job with `mode=backend` and never opens a session.
- Sampler error-suppression options are now reachable from the shared dispatch and
  the CLI: `build_sampler(..., options=...)`, plus `--measure_twirling` (default
  **true**, unlike bare `SamplerV2`, since a default `solve` targets hardware and
  readout error is what SQD is most sensitive to), `--dynamical_decoupling`
  (default false) and `--sampler_options '<json>'` for anything else, merged over
  the flags one level deep. `RuntimeSampler` already accepted `options` and its
  docstring called for measurement twirling on hardware, but nothing forwarded it —
  so the documented mitigation was previously unreachable through any supported
  entry point. Passing `options` to the Aer or mock sampler is now an error rather
  than a silently ignored setting.
- Circuit generation reports progress through the standard `logging` module
  (`embasi_qiskit_integration.circuit_generator.sqdrift`): the sweep plan up front,
  and the relabel hit rate per chunk plus a merged total in the parent. A run where
  `RelabelModes` found **no** permutations now logs a warning naming `time_limit` —
  previously `optimize=True` silently producing unpermuted circuits was
  indistinguishable from relabeling having worked. HiGHS's own per-solve report is
  demoted to DEBUG so it cannot bury those records.
- `build_sqdrift_circuits` now returns a `SqdriftBuildResult` (`circuits`,
  `permutations`, `randomization_indices`, `num_permutations_found`), mirroring the
  reference `SQDRIFTBuildResult`. It iterates, indexes and sizes like the circuit
  list it replaces, so existing list-style callers are unaffected.
- `circuit_run.prep`: initial-state resolution (`resolve_initial_state`,
  `hf_prep_circuit`, `bitstring_prep_circuit`, `compose_full_circuit`). The
  reference determinant is now chosen at run time and prepended to a bare ansatz
  circuit, so one generated circuit can be sampled from different reference
  states. `SQDSolver(initial_state_bitstring=...)` exposes this.
- `circuit_run.backend`: `resolve_backend` (explicit name, `least_busy`, injected
  object, or a local `Fake*` device needing no credentials) and `prepare_isa`,
  which builds one pass manager per batch instead of one per circuit.
- `circuit_run.counts`: one shared `SamplerV2`-result reader plus `merge_counts`.
- `circuit_run.build_sampler` / `SamplerKind`: the `--sampler` dispatch, declared
  once instead of separately in the CLI and the demo scripts.
- Sampler ensembles: `sampler.run(circuits, shots)` samples a batch and returns
  one counts dict per circuit. `SQDSolver(method="qdrift", num_randomizations=N)`
  pools N randomizations (total budget `N * shots`), which is markedly more
  accurate than one circuit at the same budget.
- `build_sqdrift_circuits(include_initial_state=False)` emits the bare evolution;
  circuits record `metadata["initial_state_included"]`.
- `SQDSolver.build_circuits(ham)` is public, for inspecting the exact circuits
  `solve` would sample.

### Changed
- **SqDRIFT defaults, every layer** (`build_sqdrift_circuits`, `SQDSolver`, the
  `solve` CLI, `scripts/embedding_workflow.py`): the sweep is `evolution_time`
  `[1, 2, 3]` x `num_groups` `[10]` x 500 randomizations (was `1.0` x `15` x
  500 for the solver layers, `[1, 2, 3]` x `15` x 500 for the builder), so a default
  run builds **1500 circuits** (was 500) with shallower circuits. Relabeling uses
  CP-SAT on one thread (`relabel_solver="cpsat"`, `cpsat_workers=1`; was HiGHS), still
  at 10 s per solve. HiGHS is no longer pinned to one thread (`highs_deterministic=False`). A bare
  `build_sqdrift_circuits` emits the evolution without the HF reference
  (`include_initial_state=False`, was True; `SQDSolver` already did), which also
  turns `filter_trivial` off by default. To rerun an earlier result, pass the
  previous values explicitly: `--evolution_time 1.0 --num_groups 15
  --relabel_solver highs --highs_deterministic true --relabel_cache false`.
- **Behaviour:** `build_sqdrift_circuits` now relabels the modes by default
  (`optimize=True` when the `relabel` extra is present), so the generated circuits
  differ from before — shorter, and sampling in a
  permuted mode order. `SQDSolver` un-permutes transparently, but code that samples
  `build_sqdrift_circuits` output directly must apply `unpermute_counts_list` (or
  pass `optimize=False` for the previous circuits). The gate-for-gate equivalence
  with the bare qDRIFT recipe now holds on the `optimize=False` path.
- **Breaking:** the `sampling` package is now `circuit_run`, and `circuits` +
  `mapping` are now `circuit_generator`, so circuit generation and circuit
  execution are separable halves that can each be replaced independently. Update
  imports from `embasi_qiskit_integration.sampling.{base,aer,runtime}` to
  `embasi_qiskit_integration.circuit_run.{base,aer,runtime}`, and from
  `embasi_qiskit_integration.circuits.*` to
  `embasi_qiskit_integration.circuit_generator.*`.
- `SQDSolver` no longer discards circuits: it previously built the full SqDRIFT
  ensemble and sampled only `circuits[0]`.
- `scripts/sqd_prototype.py` and `scripts/make_test_data.py` now drive the solver
  pipeline instead of their own copy of build → transpile → `AerSimulator.run`.
  The prototype consequently honours its `--seed` (it previously hard-coded
  `seed_simulator=42`); pass `--seed 42` to reproduce earlier output.

### Removed
- `canonical_permutation` and `canonicalize_permutation`: the permutation is now the
  solver's, cached per draw; use `relabel_solver="cpsat"` with
  `cpsat_deterministic=True` where reproducibility across builds matters.
- Three definitions that were never called anywhere: `circuit_run.layout.plot_layout`
  (a gate-map debugging aid that would have raised `ImportError`, since matplotlib is
  not a dependency), `circuit_run.counts.counts_from_pub_result` (a one-line wrapper
  whose own docstring steered callers to the per-binding version) and `ipc.is_rank0`
  (`rank0_solve` does its own rank check). `circuit_generator.lucj` is deliberately
  kept as a reference placeholder for the deferred LUCJ ansatz.

### Fixed
- **SQD under MPI:** the rank-0 solve broadcast no longer collides with
  `qiskit-addon-sqd`'s automatic MPI mode. The addon detects the launch environment
  and runs `diagonalize_fermionic_hamiltonian` as a `COMM_WORLD` SPMD collective;
  with the solve performed on rank 0 only, its first internal CI-batch broadcast was
  consumed by rank 1's waiting result broadcast, so rank 1 received a list of
  CI-string batches and the workflow failed with
  `'list' object has no attribute 'energy'`. `run_sqd` now forces the addon's process
  group back to its single-process default, and `tests/test_mpi.py` covers the
  two-rank SQD broadcast. torch-sci's two parallelism modes are handled explicitly:
  `devices=` (batch-parallel multi-GPU workers) and self-spawned `distributed=`
  (distributed state-vector ranks over NCCL/gloo) create their processes inside the
  solve, so the MPI environment variables the addon's import-time detection probes
  are hidden for that window — otherwise each spawned worker would inherit them and
  hang trying to initialise mpi4py as a non-rank. An externally launched
  `distributed=` (torchrun/srun with `WORLD_SIZE` > 1, or an initialized process
  group) is collective across the launcher's ranks and therefore incompatible with
  the rank-0-only workflow; `EmbeddingWorkflow` now rejects it with guidance instead
  of hanging in `init_process_group`.
- **Breaking (minor):** `compose_full_circuit`'s `add_measure_all` parameter is now
  called `measure`, matching `build_sqdrift_circuits(measure=...)` which controls the
  same choice at generation time. The package previously used two names for one
  concept in adjacent call sites. Its docstring now also states the invariant the
  default relies on: a core passed here is expected to be unmeasured, so composing an
  already-measured core without `measure=False` appends a second `measure_all()`.
- Documentation corrections found by an internal consistency audit: the
  `build_sqdrift_circuits` docstring claimed a default sweep of 4500 circuits and a
  `num_groups` default of `[10, 15, 20]`, both stale since the default became the
  scalar `15` (a bare `method="qdrift"` call builds 1500); a docstring referenced a
  `_ExcitationCollector` class that does not exist; and the deliberate split between
  the CLI's `--optimization_level 1` and the Python API's `3` is now explained at
  both sites rather than looking like a mistake.
- `build_sampler` and the CLI now forward `n_rand_twirl`, `n_shots_per_twirl` and
  `hot_coupler_ps`, which existed on `RuntimeSampler` but were unreachable through
  either entry point.
- `n_frozen_occ` is no longer silently ignored when a selector is set. It was
  validated and then dropped, because the selector branch replaced the range that
  applied it — so `--n_frozen_occ 2 --selector concentric` froze *nothing*. Selectors
  choose virtuals and leave the occupied block alone by contract, so the freeze is
  now applied after them. The failure was quiet: `e_core` and `nelec` stayed
  mutually consistent, so energies looked right while the active space (and the
  qubit count the flag exists to bound) was larger than requested. A freeze that
  would empty the active space now raises. The accompanying log line said
  `--n_virtual is advisory when a selector is set`, which was backwards —
  `n_virtual` is passed through as the selector's `max_virtual` ceiling — and now
  reports both the virtual count and the freeze.
- `SolverResult.check_particle_number` enforces `trace(rdm1)` against the active
  electron count, and the embedding workflow now calls it (tolerance
  `--rdm_trace_tol`, default 1e-6) instead of only printing the two numbers side by
  side. The RDM becomes the next cycle's density, so a wrong particle-number sector
  previously propagated through the outer loop behind plausible energies. Measured
  deviations are ~1e-14 for FCI and SQD alike, so the check has no false-positive
  risk.
- FCIDUMP no longer reconstructs a wrong spin split from a sidecar-less open-shell
  file. `MS2` is written unsigned (pyscf's `write_head` recomputes `abs(na - nb)`
  from a `(na, nb)` pair, and the qiskit-fermions Rust reader *panics* on a leading
  `-`, so a signed header would crash the circuit path), which makes `NELEC=3,
  MS2=1` fit both `(2, 1)` and `(1, 2)`. The reader previously assumed the
  alpha-rich one, silently flipping the spin of every beta-rich Hamiltonian; it now
  raises and points at the sidecar, which remains authoritative. Latent behind the
  closed-shell-only adapter, and the old tests could not see it because their
  fixtures were all alpha-rich.
- Corrected the CLI flag spellings throughout the docs. pydantic-settings derives
  flags verbatim from field names, so every multi-word flag takes **underscores**;
  the documented hyphenated forms were rejected with a usage error. This affected
  `--optimization-level` in the README, `--n-virtual` / `--n-frozen-occ` /
  `--max-cycles` / `--mix-alpha` in the `embedding` docstring and
  `scripts/embedding_workflow.py`, and `--bond-length` in
  `scripts/make_test_data.py`. A regression test now runs every flag the README
  shows and asserts the hyphenated spelling is still rejected, so the two cannot
  drift apart again.
- Documented the `initial_state_bitstring` spin-block order. The string is
  MSB-left, so the **rightmost** `n_orbitals` characters are the alpha block —
  mirrored from how it reads. This was undocumented and easy to get backwards on
  an open-shell system (the naive reading silently populates the wrong spin
  sector, after which SQD postselects every shot away). Symmetric examples cannot
  reveal the mistake, so the docs and a regression test now use `n_alpha != n_beta`.
- `resolve_initial_state` now warns instead of silently discarding an explicit
  `initial_state_bitstring` when the core circuit already carries its own
  reference state.
- `_canonicalize_group_order` computes its per-group tie-break weight with an
  explicit `np.add.at` / `np.unique` reduction, falling back to `group_weights()`
  only when the group labels are non-contiguous — the one case where that reduction
  raises `ValueError`, since `num_groups()` is the largest label plus one. The
  fallback therefore never changes an ordering the reduction could have produced.
- `RuntimeSampler` now passes `seed` through to the ISA transpile, making
  hardware layout selection reproducible (the parameter was previously dead).
- `AerSampler` pins the simulation method (default `"statevector"`) instead of
  relying on Aer's `"automatic"` selection, so a given `seed` stays reproducible.
- `run_sqd` raises a clear error on empty counts rather than failing obscurely
  inside `BitArray.from_counts`.
- Seeded qDRIFT circuit generation is now reproducible. Diagonal terms are
  filtered *before* grouping and group labels are relabelled into a
  content-derived canonical order, so a given seed yields identical circuits
  across processes (previously it diverged even between calls in one process).
- Removed the duplicated counts-extraction helpers in the Aer and Runtime
  samplers, which disagreed on whether they returned a `BitArray` or its counts.
- Dropped the unused `mapping.to_qubit_op`: the Jordan-Wigner mapping is the
  transpiler pass the generator runs, not a separate stage.

### Known issues
- `tests/data/mock_counts.json` predates the qDRIFT determinism fix and no longer
  matches what the current pipeline generates (235 distinct bitstrings vs 254,
  with 163 in common). It is harmless — `MockSampler` replays it verbatim and
  ignores circuits — but regenerating it with
  `scripts/make_test_data.py` will shift every `MockSampler`-driven test's
  numbers, so it was left untouched.

[Unreleased]: https://github.com/IBM/embasi-qiskit-integration/commits/main
