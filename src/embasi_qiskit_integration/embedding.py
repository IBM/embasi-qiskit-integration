# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0
"""An EmbASI embedding calculation solved with this package.

End-to-end flow, no longer mocked:

    EmbASI projection embedding (low level)
    -> extract an active-space EmbeddedHamiltonian  [projection_embedding_adapter.py]
    -> solve it with a high-level solver (SQD or FCI)              [solvers.py]
    -> assemble the projection-based-embedding energy       [ProjectionEnergy]
    -> feed the correlated 1-RDM back into the embedding density

This drives a live ``embasi.embedding.ProjectionEmbedding`` through
:class:`ProjectionEmbeddingAdapter`.  The system setup mirrors the EmbASI
developers' methanol ``construct_embedded_fock`` example on the
``qm-code-adapter`` branch -- same methanol monomer, same OH active fragment,
PBE-in-PBE -- except that the projection must be ``level-shift``, since Huzinaga
cannot be exported as a constant offset to an external solver.

:class:`EmbeddingWorkflow` is a pydantic-settings command; ``scripts/
embedding_workflow.py`` is a thin entry point that imports and runs it::

    uv run python scripts/embedding_workflow.py
    uv run python scripts/embedding_workflow.py --solver fci
    uv run python scripts/embedding_workflow.py --sampler runtime --shots 200000
    uv run python scripts/embedding_workflow.py --n_virtual 4 --n_frozen_occ 1
    uv run python scripts/embedding_workflow.py --handoff two-process
    uv run python scripts/embedding_workflow.py --max_cycles 20 --mix_alpha 0.5

The default system is the built-in s26 methanol monomer.  ``--xyz`` runs the same
flow on your own geometry instead, taking the net charge from the file's
``smiles=``/``charge=`` metadata (see
:mod:`embasi_qiskit_integration.molecule.geometry`); ``--active_atoms`` then indexes
into *that* file's atom order::

    uv run python scripts/embedding_workflow.py --xyz mol.xyz --active_atoms '[1,5]'

By default the *full* subsystem-A space is correlated, which is the WF-in-DFT
problem the EmbASI paper solves.  ``--n_frozen_occ`` and ``--n_virtual`` exist
only to fit a solver budget; nothing in the embedding implies an active space.
For SQD on hardware you will want both.

**MPI.** EmbASI's low-level SCF runs collectively on every rank, so
``run_low_level`` is unguarded; only the solve goes through ``ipc.rank0_solve``
(rank 0 solves, result broadcast), and console output / job-dir writes are
guarded to rank 0::

    mpirun -n 2 uv run python scripts/embedding_workflow.py

Remaining work
--------------
The single-pass workflow runs end-to-end against real EmbASI: density-fitted
``eri_mo`` (``--density_fit``), the concentric-localization selector
(``--selector concentric-cl``, the default), the restricted-span eigensolve, and
the low-level energy readout are all in place.  What is left is either blocked on the EmbASI
side or a deliberately-deferred package rewrite; the upstream asks are marked
inline with ``TODO(embasi-api)`` and summarised in the docstring atop
``projection_embedding_adapter.py``:

- ``v_emb`` / ``P_B`` as readable attributes (both reconstructed by subtraction
  today; ``mu`` is cross-checked against ``mu_val``); a retained-AO index map
  under basis truncation; an RI-LVL three-index ERI export (FHI-aims); and
  Huzinaga-as-constant-offset in the same-functional case.

Open-shell / unrestricted embedding is a deferred package rewrite (separate
alpha/beta orbital sets, ``(h1a, h1b)``, SQD spin-symmetry).

References
----------
"The paper" throughout this package -- its Eq. 2 (DFT-in-DFT), Eq. 6 (level
shift), Eq. 8 (WF-in-DFT assembly), Eq. 19 (dissociation energy), §2.2 and
Fig. 3B -- is the EmbASI framework paper:

    G. Bramley, P. Stishenko, O. van Vuren, V. Blum, A. J. Logsdail, "A General
    Pythonic Framework for DFT-in-DFT and WF-in-DFT Embedding", ChemRxiv (2025),
    preprint, doi:10.26434/chemrxiv-2025-c23jf.

The projection / level-shift embedding scheme it implements originates with
F. R. Manby, M. Stella, J. D. Goodpaster, T. F. Miller III, J. Chem. Theory
Comput. 8, 2564 (2012), doi:10.1021/ct300544e.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from pydantic_settings import BaseSettings, CliApp, SettingsConfigDict

from embasi_qiskit_integration._mpi import broadcast, rank_size
from embasi_qiskit_integration._sweep import FloatSweep, IntSweep
from embasi_qiskit_integration.circuit_run.base import SamplerKind
from embasi_qiskit_integration.contract import SolverResult
from embasi_qiskit_integration.projection_embedding_adapter import ProjectionEmbeddingAdapter

# Repo root: src/embasi_qiskit_integration/embedding.py -> parents[2] is the
# project root, whose tests/data holds the frozen mock counts (only read on the
# opt-in --sampler mock branch).
DATA_DIR = Path(__file__).resolve().parents[2] / "tests" / "data"


# --------------------------------------------------------------------------- #
# CLI
def _check_shell_consistency(spin: int, unrestricted: bool, spin_downfold: bool = False) -> None:
    """Validate the mean-field / active-space-sector combination before any SCF runs.

    Two representations are supported:

    * ``unrestricted=True`` -- a spin-polarized mean field.  ``spin`` is the
      whole-system 2M_s, and ``spin_downfold`` selects the per-spin downfold.
    * ``unrestricted=False`` -- a spin-paired (closed-shell) mean field.  ``spin``
      is then the active-space M_s sector: the restricted downfold keeps A's
      electron count fixed and reclassifies ``spin/2`` occupied/virtual columns
      into a singly occupied block.  ``spin`` must be even, because a closed-shell
      reference has an even electron count.

    A negative ``spin`` is rejected outright, since this reaches us from a
    ``BaseSettings`` field a caller can set freely.

    Raises:
        ValueError: for a negative ``spin``, an odd ``spin`` on a spin-paired
            reference, or ``spin_downfold=True`` without ``unrestricted=True``.
    """
    if spin < 0:
        raise ValueError(f"spin must be non-negative (2*S = unpaired electrons); got {spin}")
    if spin_downfold and not unrestricted:
        raise ValueError(
            "--spin_downfold needs --unrestricted True: the per-spin downfold takes its "
            "alpha/beta orbital sets from a spin-polarized mean field.  For an open-shell "
            "active space on a spin-paired reference, leave --spin_downfold off (--spin "
            "alone sets the sector)."
        )
    if spin != 0 and not unrestricted and spin % 2:
        raise ValueError(
            f"spin={spin} cannot be carried by a spin-paired reference: a closed-shell "
            "mean field has an even electron count, so an active-space M_s sector needs "
            "an even 2M_s.  Use --unrestricted True for a spin-polarized mean field, or "
            "an even --spin."
        )


def seed_for_cycle(base_seed: int, cycle: int, *, reseed: bool = True) -> int:
    """Absolute SQD seed for a given outer-loop cycle.

    The seed selects the SQD sampled subspace, so it is part of what defines the
    problem each cycle solves -- which makes reproducing the *schedule* a
    correctness requirement for any driver that re-implements the outer loop
    (e.g. an out-of-process one running a single cycle per round).

    The schedule is triangular, not linear.  :meth:`EmbeddingWorkflow._maybe_reseed`
    historically bumped the solver's *own* attribute in place
    (``solver.seed = solver.seed + cycle``), so each cycle adds ``cycle`` to the
    already-bumped value:

        cycle:  0   1   2   3   4   5
        seed:  24  25  27  30  34  39      (base=24, i.e. base + k(k+1)/2)

    It reads as ``base + cycle`` at a glance and is not; expressing it as a pure
    function of ``(base_seed, cycle)`` is what lets a fresh process compute round
    *n*'s seed without having run rounds 0..*n*-1.

    Args:
        base_seed: the configured seed (the cycle-0 value).
        cycle: zero-based cycle index.
        reseed: when False the subspace is deliberately reused, so the seed is
            held at ``base_seed`` for every cycle.

    Returns:
        The absolute seed for ``cycle``; ``base_seed`` at cycle 0 either way.
    """
    if not reseed:
        return base_seed
    return base_seed + (cycle * (cycle + 1)) // 2


def diis_extrapolate(residuals: list[np.ndarray], outputs: list[np.ndarray]) -> np.ndarray | None:
    """Pulay/DIIS extrapolation of the density-feedback fixed point.

    Module-level so an out-of-process outer loop can reuse the *same* extrapolation
    rather than reimplementing it; :meth:`EmbeddingWorkflow._diis_extrapolate`
    delegates here.

    Standard DIIS: find coefficients ``c`` (summing to 1) minimising
    ``|| sum_i c_i * residuals[i] ||``, by solving the bordered linear system

        [B  -1] [c]   [0]
        [-1  0] [λ] = [-1]
    Returns ``None`` (caller falls back to linear mixing) if ``B`` is
    singular -- expected once residuals shrink toward linear dependence
    near convergence, and routine if two cycles happen to produce
    near-identical residuals.
    """
    n = len(residuals)
    b = np.empty((n + 1, n + 1))
    for i, ri in enumerate(residuals):
        for j, rj in enumerate(residuals):
            b[i, j] = float(np.vdot(ri, rj).real)
    b[:n, n] = -1.0
    b[n, :n] = -1.0
    b[n, n] = 0.0
    rhs = np.zeros(n + 1)
    rhs[n] = -1.0
    try:
        coeffs = np.linalg.solve(b, rhs)[:n]
    except np.linalg.LinAlgError:
        return None
    return sum(c * o for c, o in zip(coeffs, outputs))


class EmbeddingSetup(Protocol):
    """The settings :func:`build_adapter` / :func:`build_selector` actually read.

    Structural, not a base class: :class:`EmbeddingWorkflow` satisfies it as-is (it
    is the CLI ``BaseSettings``), and so does any plain dataclass or simple namespace
    carrying these attributes.  That is the point of the seam -- an external driver
    (a workflow engine assembling its own settings model, say) can call the builders
    without importing or instantiating a ``BaseSettings`` whose
    ``cli_parse_args=True`` would try to read ``sys.argv``.

    Only the geometry/adapter/selector fields appear here; the solver and outer-loop
    fields stay private to :class:`EmbeddingWorkflow`, which owns that loop.
    """

    # geometry source (build_atoms)
    @property
    def xyz(self) -> Any: ...
    @property
    def charge(self) -> int | None: ...
    @property
    def s26_index(self) -> int: ...
    @property
    def n_atoms(self) -> int | None: ...

    # adapter (build_adapter)
    @property
    def qm_code(self) -> str: ...
    @property
    def basis(self) -> str: ...
    @property
    def active_atoms(self) -> list[int]: ...
    @property
    def xc_ll(self) -> str: ...
    @property
    def xc_hl(self) -> str: ...
    @property
    def mu(self) -> float: ...
    @property
    def spin(self) -> int: ...
    @property
    def unrestricted(self) -> bool: ...
    @property
    def density_fit(self) -> bool: ...
    @property
    def df_auxbasis(self) -> str | None: ...
    @property
    def scf_max_cycle(self) -> int | None: ...
    @property
    def init_guess(self) -> str | None: ...
    @property
    def init_guess_breaksym(self) -> Any: ...
    @property
    def localisation(self) -> str: ...
    @property
    def uno_fill(self) -> str: ...
    @property
    def avas_ao_labels(self) -> list[str] | None: ...
    @property
    def avas_threshold(self) -> float: ...
    @property
    def avas_minao(self) -> str: ...
    @property
    def avas_max_size(self) -> tuple[int, ...] | None: ...
    @property
    def correlation_min_marginal(self) -> float: ...
    @property
    def n_frozen_occ(self) -> int: ...
    @property
    def uno_n_env(self) -> int | None: ...
    @property
    def scf_stability(self) -> bool: ...

    # selector (build_selector)
    @property
    def selector(self) -> str: ...
    @property
    def active_fragment_sizes(self) -> list[int] | None: ...
    @property
    def n_virtual(self) -> int | None: ...
    @property
    def n_shells(self) -> int: ...
    @property
    def apc_max_size(self) -> tuple[int, int] | None: ...
    @property
    def apc_fixed(self) -> Any: ...


def build_atoms(cfg: EmbeddingSetup) -> tuple[Any, int]:
    """Return ``(ase.Atoms, charge)`` for the requested geometry source."""
    if cfg.xyz is not None:
        from embasi_qiskit_integration.molecule import geometry

        atoms, charge, _smiles = geometry.read_atoms_from_xyz(cfg.xyz, charge_override=cfg.charge)
        return atoms, charge

    from ase.data.s22 import create_s22_system, s26

    atoms = create_s22_system(s26[cfg.s26_index])
    if cfg.n_atoms is not None:
        atoms = atoms[: cfg.n_atoms]
    return atoms, cfg.charge or 0


def build_adapter(cfg: EmbeddingSetup, *, parallel: bool) -> ProjectionEmbeddingAdapter:
    """Set up ProjectionEmbedding on the QM backend named by ``cfg.qm_code``.

    The backend (:mod:`embasi_qiskit_integration.backends`) builds the two calculators
    and the integrals over them; with the default ``pyscf`` this is exactly the EmbASI
    PySCF example.
    """
    # Validate the config before importing EmbASI: the import loads mpi4py, which needs
    # an MPI library, and a bad flag should fail the same way with or without one.
    _check_shell_consistency(cfg.spin, cfg.unrestricted, cfg.spin_downfold)
    if cfg.uno_n_env is not None:
        if cfg.localisation != "UNO-SPADE":
            raise ValueError("--uno_n_env needs --localisation UNO-SPADE")
        if getattr(cfg, "a_nmos", None) is not None:
            raise ValueError("--uno_n_env and --a_nmos both fix the UNO-SPADE cut; give only one")

    from embasi_qiskit_integration.backends.registry import DEFAULT_QM_CODE, make_backend

    atoms, charge = build_atoms(cfg)

    # Embedding mask: 1 = high-level, 2 = low-level.
    embed_mask = len(atoms) * [2]
    for idx in cfg.active_atoms:
        embed_mask[idx] = 1

    # ProjectionEmbedding requires embed_mask sorted so that region 1 atoms
    # come first; reorder atoms to match before the backend builds its system so
    # the two stay in sync.
    idx_list = np.argsort(embed_mask)
    sort_embed_mask = np.sort(embed_mask)
    atoms = atoms[idx_list]

    # Before the EmbASI import, like the checks above: a refused --qm_code or a misplaced
    # backend option must fail with its own message, not with an mpi4py/MPI error.
    backend = make_backend(getattr(cfg, "qm_code", DEFAULT_QM_CODE), atoms, charge, cfg)

    from embasi.embedding import ProjectionEmbedding

    projection = ProjectionEmbedding(
        atoms,
        embed_mask=sort_embed_mask,
        calc_base_ll=backend.calc_ll,
        calc_base_hl=backend.calc_hl,
        projection="level-shift",
        localisation=cfg.localisation,
        # EmbASI sets the supersystem's charge from this (AB_LL.input_total_charge),
        # overwriting the backend's own -- leaving it at its default 0 would silently
        # run a charged system as neutral.  The fragments take theirs from SPADE's populations.
        total_charge=charge,
        # Only when set, so a run against an EmbASI without the option is unaffected.
        **({"uno_n_env": cfg.uno_n_env} if cfg.uno_n_env is not None else {}),
        **({"scf_stability": True} if cfg.scf_stability else {}),
        parallel=parallel,
    )
    # TODO(embasi-siesta-shim): delete this call with backends/_embasi_compat.py
    # once EmbASI assigns AB_LL.input_fragment_nelectrons before
    # construct_embedding_potential runs AB_LL.run_scf().
    from embasi_qiskit_integration.backends._embasi_compat import prepare_projection_embedding

    prepare_projection_embedding(projection)
    integrals = backend.integrals
    return ProjectionEmbeddingAdapter(
        projection, integrals, mu=cfg.mu, unrestricted=cfg.unrestricted, spin=cfg.spin
    )


def avas_valence_ao(basis, frag_ao, labels=None) -> np.ndarray:
    """Fragment AO indices the ``avas`` UNO fill projects onto.

    ``basis`` is the QM backend (or a PySCF ``Mole``).  ``labels`` are AVAS-style AO
    labels (``"Fe 3d"``, ``"C 2p"``, ...) matched with the backend's ``search_ao_label``
    and restricted to ``frag_ao``; ``None`` takes the fragment's p shells, which suits
    main-group pi/sigma bonds but not a transition metal's d shell.
    """
    from embasi_qiskit_integration.backends.base import as_ao_basis

    basis = as_ao_basis(basis)
    frag_ao = np.asarray(frag_ao, dtype=int)
    ao_labels = basis.ao_labels()
    if not labels:
        return np.array([i for i in frag_ao if ao_labels[i][2].endswith("p")], dtype=int)
    hits = np.asarray(basis.search_ao_label(list(labels)), dtype=int)
    valence = np.intersect1d(hits, frag_ao)
    if valence.size == 0:
        shells = sorted({" ".join(ao_labels[i][1:3]) for i in frag_ao})
        raise ValueError(
            f"--avas_ao_labels {list(labels)} match no AO of the fragment; its shells are: "
            f"{', '.join(shells)}"
        )
    return valence


def build_selector(
    cfg: EmbeddingSetup,
    emb: ProjectionEmbeddingAdapter,
    *,
    log=None,
    use_relaxed: bool = False,
):
    """Build the active-virtual shaping hook from ``cfg.selector``.

    ``use_relaxed`` (mirroring
    :meth:`ProjectionEmbeddingAdapter.build_orbitals`'s flag) selects the relaxed
    embedded-HF Fock from :meth:`ProjectionEmbeddingAdapter.relax_active_hf`
    instead of the one-shot low-level ``F_emb``, for every branch below that reads
    a Fock eagerly (``concentric-cl``, ``apc-concentric``).  ``relax_hf`` gates
    both whether ``relax_active_hf`` ran and this flag, so the two always agree.

    Returns a ``(selector, virtual_localizer, orbital_builder)`` triple with at
    most one non-None (all ``None`` for the fixed ``--n_virtual`` cut):

    * ``mulliken`` -> a ``Selector`` (per-fragment single-shell Mulliken cut),
    * ``spade`` -> a ``VirtualLocalizer`` (SPADE rotation + σ² gap cut),
    * ``concentric-cl`` -> a ``VirtualLocalizer`` (iterative CL, ``n_shells``),
    * ``apc-concentric`` -> an ``orbital_builder`` (``emb -> EmbeddedOrbitals``):
      CL locality pre-filter then APC ranking, see
      ``ProjectionEmbeddingAdapter.build_orbitals_apc_concentric``,
    * ``avas`` -> an ``orbital_builder``: occupied and virtual blocks projected onto
      the fragment's ``avas_ao_labels`` AOs in a MINAO reference basis, see
      ``ProjectionEmbeddingAdapter.build_orbitals_avas``,
    * ``ao-avas`` -> the same builder with the target AOs matched in the *working*
      basis (``selectors.fragment_ao_projector``); labels are optional (None targets
      every AO of the active fragment, the portable SIESTA path),
    * ``none`` -> ``(None, None, None)``.

    A rotation cannot be expressed as a column-index ``Selector``, so ``spade``
    and ``concentric-cl`` go through the ``build_orbitals(virtual_localizer=...)``
    hook instead, anchored on the fragment UNION (a rotation cannot be unioned
    per-fragment the way index selection can); ``apc-concentric`` needs a full
    ``EmbeddedOrbitals`` (it calls ``build_orbitals`` itself, then re-selects),
    so it returns a third kind of hook the caller invokes directly on ``emb``.

    After the atom reorder in ``_build_adapter`` the region-1 (active) atoms
    occupy the first ``len(active_atoms)`` positions of the basis, so the
    fragment AO indices come straight from the leading atom slices.
    """
    if cfg.selector == "none":
        return None, None, None
    if cfg.selector == "uno":
        # Unrestricted natural orbitals of subsystem A over one orbital set shared by both
        # spins (see `build_orbitals_uno`); budget from `apc_max_size`/`apc_fixed`.
        if cfg.apc_max_size is None:
            raise ValueError("--selector uno requires --apc_max_size (nelec,norb)")
        max_size, fixed = cfg.apc_max_size, cfg.apc_fixed
        # After the atom reorder the active atoms come first; their AOs define the fragment
        # for the fill (all of them for apc-fragment, the valence p shells for avas).
        from embasi_qiskit_integration.selectors import fragment_ao_indices

        frag_ao = fragment_ao_indices(emb.ints, list(range(len(cfg.active_atoms))))
        valence_ao = avas_valence_ao(emb.ints, frag_ao, cfg.avas_ao_labels)

        def _uno_builder(
            emb,
            max_size=max_size,
            fixed=fixed,
            use_relaxed=use_relaxed,
            spin=False,
            fill=cfg.uno_fill,
            frag_ao=frag_ao,
            valence_ao=valence_ao,
        ):
            if not spin:
                raise ValueError(
                    "--selector uno needs the per-spin downfold: pass --unrestricted True "
                    "--spin_downfold True (with --localisation UNO-SPADE)"
                )
            return emb.build_orbitals_uno(
                max_size=max_size,
                fixed=fixed,
                use_relaxed=use_relaxed,
                fill=fill,
                fragment_ao=frag_ao,
                valence_ao=valence_ao,
            )

        return None, None, _uno_builder
    if cfg.selector in ("avas", "ao-avas", "correlation-avas"):
        from embasi_qiskit_integration.selectors import (
            avas_ao_projector,
            fragment_ao_projector,
        )

        is_correlation = cfg.selector == "correlation-avas"
        selector_name = cfg.selector
        # After the atom reorder the active atoms come first, so the targets are
        # restricted to the fragment's own copies of the labelled AOs.
        fragment_atoms = range(len(cfg.active_atoms))
        if cfg.selector == "avas":
            if not cfg.avas_ao_labels:
                raise ValueError(
                    "--selector avas requires --avas_ao_labels, the target valence AOs "
                    '(e.g. \'["C 2p", "O 2p"]\' or \'["Fe 3d"]\')'
                )
            ao_projector = avas_ao_projector(
                emb.ints,
                cfg.avas_ao_labels,
                atoms=fragment_atoms,
                minao=cfg.avas_minao,
            )
            projector_label = f"minao:{cfg.avas_minao}"
        else:
            # Same-basis sibling: no MINAO capability, and no AO labels at all are
            # needed when the backend cannot report shell labels (SIESTA).  In that
            # case every AO of the active fragment is the target -- on a
            # pseudopotential/NAO basis those are valence functions.
            ao_projector = fragment_ao_projector(emb.ints, cfg.avas_ao_labels, atoms=fragment_atoms)
            projector_label = "working-basis fragment AOs"
            if log is not None:
                if cfg.avas_ao_labels:
                    log(
                        f"   [selector] {selector_name}: target AOs "
                        f"{list(cfg.avas_ao_labels)} on the active fragment"
                    )
                else:
                    log(
                        f"   [selector] {selector_name}: no --avas_ao_labels; targeting "
                        "every AO of the active fragment (portable SIESTA/NAO choice)"
                    )
            if is_correlation and log is not None:
                log(
                    "   [selector] correlation-avas: occupied block by target-AO weight, "
                    "virtual block by semicanonical embedded MP2 marginal correlation"
                )

        def _avas_builder(
            emb,
            ao_projector=ao_projector,
            threshold=cfg.avas_threshold,
            max_size=cfg.avas_max_size,
            n_frozen_occ=cfg.n_frozen_occ,
            use_relaxed=use_relaxed,
            spin=False,
            selector_name=selector_name,
            projector_label=projector_label,
            is_correlation=is_correlation,
            # Read with a default so drivers/settings predating the guard still work.
            min_marginal=getattr(cfg, "correlation_min_marginal", 0.01),  # noqa: B008
        ):
            if is_correlation:
                if spin:
                    raise ValueError(
                        "correlation-avas is closed-shell only: the MP2 metric has no "
                        "per-spin form.  Use --selector ao-avas or avas with "
                        "--spin_downfold."
                    )
                if max_size is None:
                    raise ValueError(
                        "--selector correlation-avas needs a fixed active-space budget: "
                        "pass --cas-size or --avas_max_size (nelec, norb)"
                    )
                orbitals = emb.build_orbitals_correlation_avas(
                    ao_projector=ao_projector,
                    max_size=max_size,
                    n_frozen_occ=n_frozen_occ,
                    use_relaxed=use_relaxed,
                    min_marginal=min_marginal,
                )
            elif spin:
                # Per-spin: each channel selected on its own; only norb is shared, so the
                # threshold cut (which cannot promise a common count) is not available.
                if max_size is None:
                    raise ValueError(
                        f"--selector {selector_name} with --spin_downfold needs "
                        "--avas_max_size, as (nelec,norb) or (nelec_alpha,nelec_beta,norb): "
                        "the two channels are selected independently but must share an "
                        "active-orbital count, which a per-channel threshold cannot guarantee"
                    )
                orbitals = emb.build_orbitals_avas_spin(
                    ao_projector=ao_projector,
                    max_size=max_size,
                    n_frozen_occ=n_frozen_occ,
                    use_relaxed=use_relaxed,
                )
            else:
                orbitals = emb.build_orbitals_avas(
                    ao_projector=ao_projector,
                    threshold=threshold,
                    max_size=max_size,
                    n_frozen_occ=n_frozen_occ,
                    use_relaxed=use_relaxed,
                )
            # Record how the target AO space was defined, for the run log / diagnostics.
            # The builder is the single place that knows; build_orbitals_avas only sees
            # an opaque metric.  Spin returns a per-channel info dict; annotate both.
            info = getattr(emb, "_avas_info", None)
            if isinstance(info, dict):
                info["selector"] = selector_name
                info["projector"] = projector_label
                for channel in info.get("channels", ()):
                    channel["selector"] = selector_name
                    channel["projector"] = projector_label
            return orbitals

        return None, None, _avas_builder
    from embasi_qiskit_integration.selectors import (
        concentric_localization_selector,
        fragment_ao_indices,
        per_fragment_mulliken_selector,
        spade_virtual_selector,
    )

    basis = emb.ints
    assert emb._s is not None, "run_low_level() must run before _build_selector()"
    overlap = emb._s
    n_active = len(cfg.active_atoms)
    sizes = cfg.active_fragment_sizes or [n_active]
    if sum(sizes) != n_active:
        raise ValueError(
            f"active_fragment_sizes {sizes} sum to {sum(sizes)}, but there are "
            f"{n_active} active atoms"
        )
    groups, start = [], 0
    for sz in sizes:
        positions = list(range(start, start + sz))
        groups.append(fragment_ao_indices(basis, positions))
        start += sz

    if cfg.selector in ("spade", "concentric-cl", "apc-concentric"):
        frag_union = np.unique(np.concatenate(groups)) if groups else np.empty(0, int)
        if cfg.selector == "spade":
            return (
                None,
                spade_virtual_selector(overlap, frag_union, max_virtual=cfg.n_virtual),
                None,
            )
        assert emb._fock is not None, "run_low_level() must run before _build_selector()"
        if cfg.selector == "apc-concentric":
            if cfg.apc_max_size is None:
                raise ValueError("--selector apc-concentric requires --apc_max_size (nelec,norb)")
            n_shells, max_size, fixed = cfg.n_shells, cfg.apc_max_size, cfg.apc_fixed

            def _orbital_builder(
                emb,
                frag=frag_union,
                n_shells=n_shells,
                max_size=max_size,
                fixed=fixed,
                use_relaxed=use_relaxed,
                spin=False,
            ):
                # `spin=True` is the `spin_downfold` path: the same CL + APC recipe, run
                # per channel and reconciled through paired slots, returning an
                # (alpha, beta) pair instead of one `EmbeddedOrbitals`.
                build = (
                    emb.build_orbitals_apc_concentric_spin
                    if spin
                    else emb.build_orbitals_apc_concentric
                )
                return build(
                    fragment_ao=frag,
                    n_shells=n_shells,
                    max_size=max_size,
                    fixed=fixed,
                    use_relaxed=use_relaxed,
                )

            return None, None, _orbital_builder
        # concentric-cl: the shell count sets k; ``n_virtual`` is a solver-budget CEILING
        # on top of it, truncating the outermost shell tail -- not a replacement.
        if cfg.n_virtual is not None and log is not None:
            log(
                f"   [selector] concentric-cl: capping the shell-determined virtuals "
                f"at n_virtual={cfg.n_virtual} (solver budget)"
            )
        return (
            None,
            concentric_localization_selector(
                overlap,
                frag_union,
                emb._fock_relaxed_arr if use_relaxed else emb._fock,
                n_shells=cfg.n_shells,
                max_virtual=cfg.n_virtual,
                # Read with a default so drivers whose settings predate the flag work.
                canonical=getattr(cfg, "cl_canonical", False),
            ),
            None,
        )

    # mulliken: run the per-fragment single-shell Mulliken cut and union.
    # ``n_virtual`` is the per-FRAGMENT ceiling here (additivity: each fragment
    # gets its own shell, matched to the monomer leg's cut), not a global cap.
    return (
        per_fragment_mulliken_selector(overlap, groups, max_virtual_per_fragment=cfg.n_virtual),
        None,
        None,
    )


# --------------------------------------------------------------------------- #
class EmbeddingWorkflow(BaseSettings):
    """Run an EmbASI projection-embedding calculation through this package."""

    model_config = SettingsConfigDict(env_prefix="EQI_EMB_", cli_parse_args=True)

    # --- embedding system (mirrors the EmbASI PySCF example) --- #
    xyz: Path | None = None
    charge: int | None = None  # override the charge derived from the .xyz metadata
    # Total 2M_s.  With --unrestricted it is the mean field's spin (a non-zero value
    # forces a UKS/UHF reference); without it, it fixes the active-space sector while
    # the mean field stays spin-paired (even values only).  In the latter mode the
    # downfold keeps A's total electron count fixed and reclassifies spin/2 occupied
    # and virtual columns into a singly occupied block (an ROHF-like reference).
    spin: int = 0
    # Opt in to the spin-resolved embedding path (alpha/beta orbital sets, an
    # ``(h1a, h1b)`` pair).  Off by default: the closed-shell path stays bit-identical,
    # and the open-shell energy assembly is not yet validated against a UKS reference.
    unrestricted: bool = False
    s26_index: int = 22  # methanol dimer in the s26 set
    n_atoms: int | None = 6  # first N atoms -> monomer; None for the dimer
    active_atoms: list[int] = [1, 5]  # O and its hydroxyl H -> the OH fragment
    # QM code behind the embedding (see `embasi_qiskit_integration.backends`).  "pyscf"
    # (default) calls PySCF directly; "pyscf-callback" runs the same calculators through the
    # generic EmbASI-callback route; "siesta" is WF-in-DFT only (--xc_hl HF, PBE low level)
    # through SIESTA's ASI flavour 3 + QCOMP ERIs, needing $ASI_LIB_PATH and asi4py >= 1.4.10.
    # Each backend's own options are refused for the others.
    qm_code: Literal["pyscf", "pyscf-callback", "siesta"] = "pyscf"
    # --qm_code siesta only: NAO basis size and real-space mesh cutoff (Ry).
    siesta_basis: str = "DZP"
    siesta_mesh_cutoff: float = 200.0
    # SIESTA PAO.EnergyShift in eV.  A smaller value gives less-confined,
    # more diffuse NAOs; 0.1 eV is the ASE/SIESTA default, 0.01-0.05 eV is a
    # tighter near-limit setting.
    siesta_energy_shift: float = 0.1
    # --qm_code siesta only, spin-polarized mean field (--unrestricted) only: initial
    # atomic magnetic moments (Bohr magnetons), in the geometry order after the
    # region-1 sort.  ASE writes them as the DM.InitSpin block; seeding a
    # broken-symmetry solution (e.g. opposite moments on the two fragments) is what
    # makes --unrestricted True --spin 0 reach an open-shell solution.
    siesta_init_magmoms: list[float] | None = None
    # --qm_code siesta only, --unrestricted only: constrain the total spin 2S with
    # SIESTA's FixSpin/TotalSpin.
    siesta_spin_fix: float | None = None
    # --qm_code siesta only: where the AO ERIs come from.  "qcomp" reads QCOMP's
    # stored 4-index file; "df" density-fits them in QCOMP's Gaussian fit basis,
    # avoiding QCOMP's dense ERI reservation on large systems.  The DF auxiliary
    # basis is PySCF's even-tempered default, "etb:<beta>", or a PySCF basis name.
    siesta_eri: Literal["qcomp", "df"] = "qcomp"
    siesta_df_auxbasis: str | None = None
    basis: str = "sto-3g"  # matches the EmbASI developers' example
    xc_ll: str = "PBE"
    # HF high level -> the WF-in-DFT path (the SQD integration this package is
    # about).  A KS ``xc_hl`` (e.g. PBE/PBE0) instead routes DFT-in-DFT, where the
    # solver never runs; the dissociation-energy driver overrides this per run.
    xc_hl: str = "HF"
    mu: float = 1.0e6  # level-shift parameter, paper Eq. 6
    # WF-in-DFT only: converge subsystem A's own HF problem on A_HL in the frozen
    # v_emb/P_B potential (see `relax_active_hf`).  Without it `build_orbitals` diagonalizes
    # F_emb once against A_LL's density, so Brillouin's theorem does not hold for the
    # orbitals FCI/SQD receives -- an error an exact active-space solve cannot recover.
    # Off by default: costs an extra embedded SCF and moves the published reference.
    relax_hf: bool = False
    # Open shell only: diagonalize each channel in its OWN span(A) and downfold to an
    # (h1a, h1b) + (aa, ab, bb) Hamiltonian.  Needs `unrestricted=True` and an EmbASI that
    # reports a spin axis.  A spin-RESTRICTED downfold is ill-defined on an open shell (SPADE
    # partitions each channel independently, so a spin-summed P_B annihilates neither), but
    # this stays a flag rather than a silent switch: the mulliken index selector is
    # unsupported here, apc-concentric runs per channel through paired alpha/beta slots
    # (DRAFT, see `build_orbitals_apc_concentric_spin`), and only the FCI solver consumes
    # the pair.
    spin_downfold: bool = False

    # Fixes the number of A spatial orbitals selected by SPADE (3 -> 6 electrons
    # for a closed-shell fragment).  None uses the automatic singular-value gap.
    a_nmos: int | None = None
    # EmbASI's partition.  "UNO-SPADE" runs SPADE on the doubly occupied unrestricted
    # natural orbitals only and puts every fractional/singly occupied one in A, so the
    # environment is one closed-shell orbital set shared by both spins (with it, a_nmos
    # counts the doubly occupied orbitals given to A).  Needed by ``--selector uno``.
    localisation: Literal["SPADE", "UNO-SPADE"] = "SPADE"
    # ``--selector uno``: how the budget beyond the fractional UNOs is filled.  "avas"
    # projects onto the fragment's valence p AOs (same chemical orbitals at every geometry),
    # "apc-fragment" ranks fragment-local orbitals by APC, "apc" ranks all of A by APC.
    uno_fill: Literal["avas", "apc-fragment", "apc"] = "avas"
    # ``--uno_fill avas``, ``--selector avas`` and ``--selector ao-avas``: the fragment AOs
    # projected onto, as AO labels (e.g. ["Fe 3d", "C 2p", "O 2p"]); restricted to the
    # fragment's atoms.  Required by ``--selector avas`` (MINAO labels).  For
    # ``--selector ao-avas`` the labels are matched in the working basis; None targets
    # every AO of the active fragment.  That fallback is portable (SIESTA can now also
    # match labels, lazily from its .ORB_INDX, but the default stays unchanged), and on
    # a pseudopotential basis "every AO" means all valence + polarisation functions --
    # a wider target than e.g. ["N 2p", "C 2p"].  For the UNO fill, None -> the
    # fragment's p shells (right for C/N/O pi and sigma bonds, not for a transition metal).
    avas_ao_labels: list[str] | None = None
    # ``--selector avas``/``ao-avas``: keep orbitals whose weight on the target AOs
    # exceeds this (PySCF's default).  ``avas`` matches the labels in this minimal
    # reference basis; ``ao-avas`` ignores it (same working basis).
    avas_threshold: float = 0.2
    avas_minao: str = "minao"
    # ``--selector avas``/``ao-avas``: a fixed (nelec, norb) active space filled with the
    # highest-weight orbitals instead of the threshold cut, so the size cannot change
    # between cycles or along a scan.  Singly occupied orbitals count towards both and
    # are always kept.  None -> the threshold sets the size.  With --spin_downfold the
    # alpha and beta channels are selected independently to a common norb and this is
    # required; (nelec_alpha, nelec_beta, norb) sets the per-spin split explicitly.
    # For ``ao-avas`` this is the recommended mode: the occupied candidates left after
    # ``n_frozen_occ`` are ranked by fragment-AO weight, not by canonical energy.
    avas_max_size: tuple[int, ...] | None = None
    # ``correlation-avas`` only: weak-signal guard (Ha).  The MP2 virtual ranking is
    # used only if every selected virtual's |marginal correlation| reaches this value;
    # otherwise the whole virtual block falls back to the standard AVAS target-AO
    # weight selection (the default ao-avas space).  0 disables the guard.  The 0.01
    # default keeps the strong H2 (top -0.016 Ha) and butyronitrile 2.5
    # (-0.138/-0.135 Ha) selections and rejects the weak, diffuse 0.8 A ranking
    # (top -0.0077/-0.0043 Ha) that otherwise chases C/N 3d/N2p virtuals.
    correlation_min_marginal: float = 0.01
    # UNO-SPADE only: fix the number of doubly occupied natural orbitals in the environment,
    # so B is the same size at every geometry of a scan (A takes the rest).  The doubly
    # occupied count changes with geometry as orbitals become fractional, so a fixed a_nmos
    # does not do this.  Cannot be combined with a_nmos.  None -> SPADE's gap.
    uno_n_env: int | None = None
    # Constrain the solve to <S^2> = target_s2 (e.g. 0 singlet, 2 triplet), keeping the
    # lowest matching root: FCI's fix_spin_ penalty, or SQD's spin_sq (the same penalty in
    # the subspace diagonalisation).  Needs alpha and beta to share orbitals: a restricted
    # downfold, or ``--selector uno``.  None -> unconstrained, which returns the lowest
    # state of the --spin sector whatever its S (e.g. a quintet in a triplet's M_s = 1).
    target_s2: float | None = None
    # With --target_s2 and a genuinely spin-dependent downfold (a KS low level makes the
    # embedding potential depend on A's spin density): average h1a/h1b and solve
    # spin-adapted anyway.  Exact spin states, at the cost of dropping the physical alpha/beta
    # difference of the embedding potential.  Off: the penalised unrestricted solve, whose
    # roots are only approximately pure (reported).
    fci_spin_average: bool = False

    # --- low-level / high-level SCF controls (None -> PySCF's own default) --- #
    # (`init_guess`, `init_guess_breaksym`, `scf_newton`, `density_fit`, `df_auxbasis` are
    # PySCF-backend options; `scf_max_cycle` is honoured by every backend.)
    scf_max_cycle: int | None = None  # SCF iteration cap (PySCF default 50)
    # PySCF only: write SCF checkpoints here.  EmbASI runs several SCFs per geometry
    # (AB_LL, A_LL, ...), so the last SCF written wins; the file is still a valid
    # PySCF chkfile for the final layer and can seed a later `init_guess`.
    scf_chkfile_out: Path | None = None
    # Starting guess for each SCF: "minao" (PySCF default), "atom", "huckel", "1e", ...
    init_guess: str | None = None
    # Unrestricted runs at 2S = 0 only: how PySCF breaks alpha/beta symmetry in the guess.
    # 1 (PySCF default) keeps only atom-diagonal blocks of the beta density, "mix" rotates
    # HOMO/LUMO by 45 degrees between the channels, 0 keeps the guess spin-symmetric.
    init_guess_breaksym: int | Literal["mix"] | None = None
    # Use PySCF's second-order (Newton) SCF for the low-level calculations.  Off by
    # default; turn on when the low-level SCF does not converge (e.g. PBE at a stretched
    # bond, where DIIS stalls and EmbASI continues from the input density).
    scf_newton: bool = False
    # Supersystem SCF only: after it converges, run PySCF stability analysis in EmbASI and
    # follow any instability (including breaking the spin symmetry of a closed-shell UHF) to
    # a stable solution, so a scan does not jump between a saddle point and the minimum.
    scf_stability: bool = False

    # --- active space: solver budget only, not embedding physics --- #
    # ``avas``/``ao-avas``: the lowest ``n_frozen_occ`` occupied orbitals are excluded
    # from the AO-weighted candidate pool and always frozen; with a fixed
    # ``avas_max_size`` the remaining occupied candidates are ranked by target-AO weight
    # and the rest become the core.  Set it to the true core count (e.g. 2 for the N/C
    # 1s pair in an all-electron basis); 0 is right for a pseudopotential basis.
    n_frozen_occ: int = 0
    n_virtual: int | None = None  # solver-budget cap; None -> the selector's own count
    #   (``mulliken``: per-fragment cap; ``spade``: after the σ² gap; ``concentric-cl``:
    #   a ceiling on the shell-determined k; ``none``: the energy-ordered cut).  With
    #   ``spin_downfold=True`` it caps the COMMON active-orbital count instead, since the
    #   channels' differing occupied counts make one per-channel count meaningless.
    # ``concentric-cl`` (default) keeps a nested, size-consistent active-virtual space and
    # grows it by ``n_shells`` Fock-coupled shells.  ``mulliken`` cuts on the largest gap in
    # the canonical virtuals' fragment population (honours ``active_fragment_sizes``);
    # ``spade`` rotates the virtual block so each virtual carries a definite weight σ² and
    # cuts on the σ² gap -- basis invariant, robust when the canonicals delocalise.
    # ``apc-concentric`` adds APC ranking over BOTH occupied and virtual candidates, so it
    # supersedes ``n_frozen_occ``.  ``avas`` keeps the occupied and virtual orbitals that
    # project onto ``avas_ao_labels`` above ``avas_threshold``, or the highest-weight ones up
    # to ``avas_max_size`` (``n_frozen_occ`` sets its core, ``n_virtual`` is not used).
    # ``ao-avas`` is the same selection with the target AOs matched in the *working* basis
    # instead of a MINAO reference (see ``fragment_ao_projector``).  It is the portable
    # AO-defined option: without labels it targets every AO of the active fragment, which
    # works on SIESTA's NAO basis, and with ``avas_max_size`` it keeps fixed occupied and
    # virtual counts ranked by fragment-AO weight rather than by canonical energy.
    # ``correlation-avas`` keeps the ao-avas occupied selection but
    # replaces the saturated virtual weight cut with a semicanonical embedded-MP2
    # marginal-correlation ranking (needs a fixed ``avas_max_size`` and a closed shell).
    # ``none`` disables.  See ``selectors`` for the papers.
    selector: Literal[
        "none",
        "mulliken",
        "spade",
        "concentric-cl",
        "apc-concentric",
        "uno",
        "avas",
        "ao-avas",
        "correlation-avas",
    ] = "concentric-cl"
    # ``concentric-cl``/``apc-concentric`` only: Fock shell expansions after shell 0.
    # 0 keeps just the fragment-spanned shell; higher values grow the candidate space
    # (and the qubit count) for accuracy.
    n_shells: int = 0
    # ``concentric-cl`` only: pseudocanonicalize the kept shells (diagonalize F_emb in
    # their span, ascending energy), so ``n_virtual`` keeps the lowest-energy virtuals
    # rather than the most fragment-local -- the reference implementation's recipe.
    cl_canonical: bool = False
    # WF-in-DFT energy expression.  "first-order" (default): the paper-Eq.-8 assembly with
    # v_emb frozen at the low-level density and a first-order correction, iterated by the
    # outer loop.  "reference": the reference implementation's single-shot protocol -- a
    # variational HF-in-DFT SCF-in-SCF for A, then the active-space correlation on top
    # (see reference_protocol); needs --max_cycles 1, --n_frozen_occ and --n_virtual.
    # The reference path builds its own canonical concentric active space, so it ignores
    # --selector (including ao-avas); the benchmark runner refuses that combination.
    wf_in_dft_energy: Literal["first-order", "reference"] = "first-order"
    # ``apc-concentric`` only: APC's active-space budget, as (nelec, norb).  Required
    # when selector="apc-concentric"; inert otherwise.
    apc_max_size: tuple[int, int] | None = None
    # ``apc-concentric`` only: pin the selection to exactly apc_max_size every cycle
    # (recommended) rather than dropping to an N_CSF budget, which can change the
    # active-space size as F_emb drifts under density feedback.
    apc_fixed: bool = True
    # How the active atoms split into PHYSICAL fragments, as consecutive counts in
    # ``active_atoms`` order.  ``None`` -> one fragment.  e.g. an OH dimer [1,5,7,11] ->
    # [2, 2], so ``mulliken`` cuts each shell independently and unions them (additivity).
    # Used ONLY by ``mulliken``; the rotating cuts anchor on the fragment union.
    active_fragment_sizes: list[int] | None = None

    # --- integral backend --- #
    density_fit: bool = False  # density-fit the active-space ERIs
    df_auxbasis: str | None = None  # fitting auxbasis; None -> PySCF default

    rdm_trace_tol: float = 1.0e-6

    # --- outer self-consistency loop --- #
    max_cycles: int = 15  # cap on feedback cycles (1 -> single pass)
    e_tol: float = 1.0e-6  # |ΔE_total| convergence threshold (Ha)
    rho_tol: float = 1.0e-5  # max |Δγ^A| convergence threshold
    converge_on: Literal["energy_and_density", "energy"] = "energy"
    mix_alpha: float = 0.5  # linear density mixing (1.0 -> undamped)
    # Pulay/DIIS acceleration of the density feedback instead of plain linear mixing.  Off
    # by default.  ``mix_alpha`` still governs the bootstrap cycle (before DIIS has two
    # vectors) and any cycle where the subspace matrix is singular.
    diis: bool = False
    diis_size: int = 8  # max (input, output) pairs kept in the DIIS subspace
    reseed_sqd: bool = True  # re-sample the SQD subspace each cycle

    # --- solver / sampling --- #
    solver: Literal["sqd", "fci"] = "sqd"
    # SQD subspace diagonalizer: IBM/sci-solvers' TorchSCISolver (default), or
    # qiskit-addon-sqd's selected-CI.  A spin-dependent Hamiltonian
    # automatically uses the torch-sci spin-orbital path.
    sci_solver: str = "torch_sci"
    # None auto-detects CUDA, then Apple MPS, then CPU.  On a multi-GPU node the
    # solve uses every visible CUDA device through torch-sci's batch-parallel
    # ``devices=`` dispatch unless a device selection is given explicitly.
    torch_sci_device: str | None = None
    # Explicit batch-parallel devices, e.g. '["cuda:0", "cuda:1"]'.  Mutually
    # exclusive with torch_sci_device and torch_sci_distributed.
    torch_sci_devices: list[str] | None = None
    # torch-sci's distributed state-vector solve (NCCL/gloo).  The ranks are
    # self-spawned on rank 0's visible GPUs; an external torchrun/srun launch is
    # rejected because the workflow solves on rank 0 only.
    torch_sci_distributed: bool = False
    torch_sci_apply_ab_projection: bool = False
    handoff: Literal["in-process", "two-process"] = "in-process"
    sampler: SamplerKind = "aer"
    # Which Aer simulator: `--sampler aer` alone does not pin one, and None takes the
    # package default (MPS).  Validated against the installed Aer, so a typo fails at
    # construction.  Seeds do NOT reproduce across methods.
    aer_method: str | None = None
    # MPS only; the cap is what buys the memory saving, at the cost of an approximation.
    mps_max_bond_dimension: int | None = None
    mps_truncation_threshold: float | None = None
    backend: str | None = None  # runtime backend name; else least-busy
    optimization_level: int = 3  # runtime ISA-transpile level
    shots: int = 1_000
    seed: int = 24
    job_dir: Path | None = None
    output_path: Path | None = None
    diagnostics_csv: Path | None = None  # append per-cycle diagnostics here; None disables logging
    # Opt-in active-space character diagnostic: write this cycle's embedded orbital
    # coefficients, AO overlap/labels and solver 1-RDM to this .npz for offline
    # analysis (scripts/benchmarks/active_space_character.py).  Off by default; the
    # dump never feeds back into the calculation.
    dump_active_mos: Path | None = None
    # SQD solver parameters
    sqd_method: Literal["exact", "qdrift"] = "qdrift"
    # Evolution time of the SqDRIFT sampling circuits.  It sets how far the samples
    # spread from the reference determinant, hence how much of the determinant space
    # configuration recovery can span -- too short and the subspace misses
    # configurations (measured on a nitrile CAS(6,6): 1.0 -> 35 distinct bitstrings and
    # +3.5 mHa, 3.0 -> 56 and exact).
    # Both are sweep axes: the ensemble is built over time x num_groups (default
    # 1,2,3 x 10) and every circuit is pooled into one SQD run.  A scalar means a
    # one-point axis (e.g. --evolution_time 1.0 --num_groups 15).
    evolution_time: FloatSweep = [1.0, 2.0, 3.0]
    num_groups: IntSweep = [10]
    # For method="qdrift": random circuits per (time, num_groups) combination.
    num_randomizations: int = 500
    # Circuit construction.  optimize: relabel modes per circuit (`relabel` extra;
    # ~time_limit s each, worth it on hardware, not under Aer).  workers: same result
    # if <= allocated cores.
    # relabel_solver: "cpsat" (OR-Tools, default; cpsat_workers threads per solve,
    # multiplying with workers) or "highs" MILP.  per_time_randomization: independent draws per
    # evolution time instead of shared ones.  relabel_cache: one permutation per sampled
    # model (False: solve every circuit).  highs_deterministic: one HiGHS thread per solve.
    optimize: bool = True
    time_limit: float = 10.0
    relabel_solver: Literal["highs", "cpsat"] = "cpsat"
    cpsat_workers: int = 1
    cpsat_deterministic: bool = False
    per_time_randomization: bool = False
    relabel_cache: bool = True
    highs_deterministic: bool = False
    workers: int = 1

    # ---------------- main ---------------- #
    def cli_cmd(self) -> None:
        self.run()

    def run(self, log=None):
        """Run the full embedding pipeline and return its ``ProjectionEnergy``.

        ``cli_cmd`` (the pydantic-settings entry point) just calls this; callers
        that need the energy back -- e.g. a dissociation-energy driver that
        differences a dimer against its monomers -- can call it directly and use
        the returned :class:`ProjectionEnergy`.  Pass ``log`` to redirect the
        console output (default: print on rank 0).
        """
        import uuid

        rank, size = rank_size()

        if log is None:

            def log(msg: str = "") -> None:
                """Print only on rank 0 (keeps multi-rank output clean)."""
                if rank == 0:
                    print(msg)

        if size > 1:
            log(f"[running under MPI with {size} ranks; solve is on rank 0]")

        # Compute per-run identifiers for diagnostics logging (one per execution)
        run_id = uuid.uuid4().hex
        geometry_file = str(self.xyz) if self.xyz is not None else f"s26[{self.s26_index}]"
        geometry_parameter = None
        if self.xyz is not None and self.xyz.stem.isdigit():
            geometry_parameter = int(self.xyz.stem) / 10.0

        self._check_target_s2()  # before any EmbASI work, so a bad value fails fast
        self._check_torch_sci_parallelism()
        log("== Step 1: EmbASI low-level projection embedding ==")
        source = f"xyz={self.xyz}" if self.xyz is not None else f"s26[{self.s26_index}]"
        log(f"   geometry: {source}")
        # EmbASI's parallel=True path expects BLACS descriptors from the QM
        # code.  The multi-rank ASI patch exports full dense matrices, so keep
        # EmbASI's serial array communication (rank-0 broadcast) while SIESTA
        # itself runs on the MPI ranks.
        # TODO(asi-multirank-patch): drop this exception once EmbASI's SIESTA
        # adapter consumes distributed matrices directly.
        parallel_arrays = size > 1
        if self.qm_code == "siesta" and os.environ.get("SIESTA_ASI_MULTIRANK") == "1":
            parallel_arrays = False
        emb = self._build_adapter(parallel=parallel_arrays)
        log(
            f"   {self.xc_hl}-in-{self.xc_ll} / {self.basis}, "
            f"active atoms {self.active_atoms}, projection=level-shift"
        )

        # Route on the high-level METHOD, not the solver: a functional is DFT-in-DFT
        # (Eq. 2), a wavefunction method is WF-in-DFT (Eq. 8).  They drive DIFFERENT
        # collective EmbASI entry points and must branch BEFORE the low-level call so
        # exactly one fires per rank, or the supersystem SCF runs twice.
        if self._is_dft_in_dft():
            return self._dft_in_dft(emb, log=log)

        # WF-in-DFT only.  Collective on every rank: EmbASI's supersystem SCF,
        # SPADE/Pipek-Mezey localisation, and the embedded Fock all run in here.
        emb.run_low_level(a_nmos=self.a_nmos)
        if self.wf_in_dft_energy == "reference":
            output = self._reference_wf_in_dft(
                emb,
                rank=rank,
                log=log,
                run_id=run_id,
                geometry_file=geometry_file,
                geometry_parameter=geometry_parameter,
            )
            if self.output_path is not None and rank == 0:
                with self.output_path.open("a") as out:
                    out.write(f"{self.xyz}; {output.total}\n")
            return output
        if self.relax_hf:
            log(
                "   relaxing the subsystem-A HF reference on A_HL "
                "(self-consistent, frozen v_emb/P_B)..."
            )
            emb.relax_active_hf()
        selector, virtual_localizer, orbital_builder = self._build_selector(
            emb, log=log, use_relaxed=self.relax_hf
        )
        solver = self._build_solver()
        output = self._run_outer_loop(
            emb,
            solver,
            selector,
            virtual_localizer,
            orbital_builder,
            rank=rank,
            log=log,
            run_id=run_id,
            geometry_file=geometry_file,
            geometry_parameter=geometry_parameter,
        )

        if self.output_path is not None and rank == 0:
            with self.output_path.open("a") as out:
                out.write(f"{self.xyz}; {output.total}\n")

        return output

    def _reference_wf_in_dft(
        self, emb, *, rank, log, run_id: str, geometry_file: str, geometry_parameter: float | None
    ):
        """Single-shot WF-in-DFT with the reference implementation's energy.

        See :mod:`~embasi_qiskit_integration.reference_protocol`: a variational HF-in-DFT
        SCF-in-SCF for subsystem A, then the active-space correlation on top, in the
        canonical orbitals of the converged embedded Fock matrix.  Returns a
        :class:`ProjectionEnergy` whose ``e_low_total`` is the variational energy
        ``E[γ_A]`` and whose ``e_high_A`` is the correlation, so ``total`` is the
        protocol's total; the other terms are zero by construction.
        """
        from embasi_qiskit_integration.projection_embedding_adapter import ProjectionEnergy
        from embasi_qiskit_integration.reference_protocol import reference_wf_in_dft_hamiltonian
        from embasi_qiskit_integration.selectors import fragment_ao_indices

        if self.max_cycles != 1:
            raise ValueError("--wf_in_dft_energy reference is single-shot: pass --max_cycles 1")
        if self.n_virtual is None:
            raise ValueError("--wf_in_dft_energy reference needs --n_virtual (and --n_frozen_occ)")
        frag = fragment_ao_indices(emb.ints, list(range(len(self.active_atoms))))
        ham, info = reference_wf_in_dft_hamiltonian(
            emb,
            frag,
            n_frozen_occ=self.n_frozen_occ,
            n_virtual=self.n_virtual,
            n_shells=self.n_shells,
        )
        # The backend's same-density offset is geometry dependent, so it must not
        # enter a scan's relative energies.  ``info.e_variational`` is shifted by
        # it; the raw value below is the one comparable across geometries.
        e_variational = info.e_variational - info.energy_offset
        log("== Steps 2-4: reference WF-in-DFT protocol (variational SCF-in-SCF) ==")
        log(
            f"   E[γ_A] = {e_variational:.6f} Ha after {info.n_iterations} SCF-in-SCF "
            f"iterations; CAS({sum(ham.nelec)}e, {ham.norb}o), "
            f"{info.n_virtual_kept} canonical concentric virtual(s)"
        )
        log(f"   active orbital energies: {np.round(info.active_orbital_energies, 5)}")
        result = self._solve(ham, self._build_solver(), rank=rank, log=log)
        correlation = result.energy - info.e_variational
        e_solver = result.energy - info.energy_offset
        log(f"   E_solver + e_core = {e_solver:.6f} Ha (correlation {correlation:.6f} Ha)")
        if self.diagnostics_csv is not None and rank == 0:
            from embasi_qiskit_integration.diagnostics_csv import append_diagnostics_row

            append_diagnostics_row(
                self.diagnostics_csv,
                {
                    "run_id": run_id,
                    "geometry_file": geometry_file,
                    "geometry_parameter": geometry_parameter,
                    "algorithm": "FCI" if self.solver == "fci" else "SQD",
                    "backend_name": "",
                    "cycle": 0,
                    "converged": True,
                    "total_cycles": 1,
                    "cas_norb": int(ham.norb),
                    "cas_nelec": int(sum(ham.nelec)),
                    "selector": "reference",
                    "norb": int(ham.norb),
                    "nelec_alpha": int(ham.nelec[0]),
                    "nelec_beta": int(ham.nelec[1]),
                    "E_solver": float(e_solver),
                    "E_low_total": float(e_variational),
                    "E_low_A": 0.0,
                    "E_high_A": float(correlation),
                    "e_core": float(ham.e_core - info.energy_offset),
                    "correction": 0.0,
                    "embedding_energy": float(e_variational + correlation),
                    "rdm1_trace": float(np.trace(result.rdm1)),
                },
            )
        return ProjectionEnergy(
            e_low_total=e_variational,
            e_low_A=0.0,
            e_high_A=correlation,
            correction=0.0,
            projector_leak=0.0,
        )

    def _is_dft_in_dft(self) -> bool:
        """True when the high level is a density functional (-> paper Eq. 2).

        ``HF`` is the sole wavefunction mean field expressible as an ``xc_hl``
        string, so it (and any correlated method layered on it) takes the
        WF-in-DFT path; every other ``xc_hl`` is a KS functional and takes
        DFT-in-DFT.  Kept as an explicit predicate so the routing rule is one
        readable line and the two paths never blur into a shared ``run()`` body.
        """
        return self.xc_hl.strip().upper() != "HF"

    def _dft_in_dft(self, emb, *, log):
        """Paper Eq. 2 reference path: a Kohn-Sham energy at the embedded density.

        Deliberately NOT a variant of the WF outer loop -- it never builds an
        active space, never constructs a downfolded Hamiltonian, never calls a
        solver, and never feeds a correlated density back.  It self-consistently
        relaxes the high-level KS density of subsystem A inside the frozen
        embedding potential and assembles the same :class:`ProjectionEnergy`
        breakdown, so a dissociation-energy driver consumes both paths identically.

        This is the correctness baseline: on s26[22] it reproduces PBE0-in-PBE to
        within the embedding error of the full PBE0 number, and the PBE-in-PBE
        control gives Δ_HL = 0 exactly (the high/low functionals coincide, so the
        embedding is a no-op on the energy -- the paper's Fig. 3B cancellation).
        """
        log("== DFT-in-DFT (paper Eq. 2): embedded Kohn-Sham energy, no active space ==")
        energy = emb.dft_in_dft_energy()
        log("   E = E_low(total) - E_low(A) + E_high(A) + corr")
        log(
            f"     = {energy.e_low_total:.6f} - {energy.e_low_A:.6f} "
            f"+ {energy.e_high_A:.6f} + {energy.correction:.6f}"
        )
        log(f"     = {energy.total:.6f} Ha")
        log(f"   tr[γ̃^A P_B] = {energy.projector_leak:.2e} Ha (should be ~0)")
        log(f"   footing shift applied to E_high(A): {energy.footing_shift:.6f} Ha")
        return energy

    # ---------------- outer self-consistency loop ---------------- #
    def _run_outer_loop(
        self,
        emb,
        solver,
        selector,
        virtual_localizer=None,
        orbital_builder=None,
        *,
        rank,
        log,
        run_id,
        geometry_file,
        geometry_parameter,
    ):
        """Steps 2-5, iterated until self-consistent (or ``max_cycles``).

        ``max_cycles == 1`` reproduces the single-pass flow exactly.  Otherwise each cycle
        builds orbitals, downfolds, solves, assembles the PbE energy and feeds the
        correlated density back, stopping once ``converge_on`` is met.

        MPI-safe: the solve goes through ``self._solve`` (rank 0 solves, result broadcast)
        and ``emb.feedback`` runs on every rank, since its ``construct_embedded_fock`` is
        collective.

        A stochastic solver (SQD) makes the fixed point noisy, so convergence is judged on
        running tolerances rather than bitwise.  ``--reseed_sqd`` chooses whether the sampled
        subspace is redrawn each cycle or frozen at cycle 0's density.

        The undamped map ``γ -> F(γ)`` oscillates and diverges here, so the fed-back density
        is linearly mixed with the previous one (``--mix_alpha`` ∈ (0, 1], the fraction of
        the new density).  Near a vanishing HOMO-LUMO gap -- bond dissociation -- mixing can
        fail outright, the iterates settling into a limit cycle no practical ``mix_alpha``
        escapes.  ``--diis`` replaces the blend with Pulay extrapolation over past outputs,
        whose coefficients adapt to the residual history; ``mix_alpha`` still governs the
        bootstrap cycle and any singular subspace.

        ``orbital_builder`` (``selector="apc-concentric"``, ``"avas"``, ``"ao-avas"``
        or ``"uno"``) bypasses
        ``emb.build_orbitals`` entirely: the builder calls it internally and returns the
        finished ``EmbeddedOrbitals``, so ``selector``/``virtual_localizer`` are ``None``
        with it.
        """
        prev_total: float | None = None
        prev_dm_a = None
        prev_fed = None
        energy = None
        diis_inputs: list[np.ndarray] = []
        diis_outputs: list[np.ndarray] = []
        diis_residuals: list[np.ndarray] = []

        for cycle in range(self.max_cycles):
            tag = "" if self.max_cycles == 1 else f" [cycle {cycle + 1}/{self.max_cycles}]"

            log(f"== Step 2: build subsystem-A orbitals and downfold =={tag}")
            # Beta's own orbital set, set only on the per-spin path; `None` everywhere
            # else keeps the restricted lift bit-identical.
            orbitals_b = None
            if self.spin_downfold:
                # Two orbital sets, each diagonalized in its own span(A), downfolded to an
                # (h1a, h1b) pair.  A *localiser* (spade, concentric-cl) is applied per
                # channel and reconciled to a common active-orbital count; the APC
                # `orbital_builder` pairs the channels into slots and selects once (see
                # `build_orbitals_apc_concentric_spin`).  An index `selector` (mulliken)
                # is refused: it ranks against one spin-summed Fock and would mix the
                # channels this path exists to separate.
                if selector is not None:
                    raise ValueError(
                        f"spin_downfold=True does not support selector={self.selector!r}: "
                        "index selection (mulliken) ranks columns against one spin-summed "
                        "Fock, which mixes the channels. Use --selector none, spade, "
                        "concentric-cl, apc-concentric, uno, avas or ao-avas, or cap with "
                        "--n_virtual."
                    )
                if orbital_builder is not None and self.selector in ("avas", "ao-avas"):
                    # Independent per-channel selection (`build_orbitals_avas_spin`): no
                    # pairing, so the principal cosines are the only cross-spin check.
                    spin_orbitals = orbital_builder(emb, spin=True)
                    info = emb._avas_info
                    for name, ch in zip(("alpha", "beta"), info["channels"]):
                        w_occ = ch["occ_weights"][::-1][: ch["n_active_occ"]]
                        w_virt = ch["virt_weights"][: ch["n_active_virt"]]
                        w_occ_s = " ".join(f"{w:.3f}" for w in w_occ) or "-"
                        w_virt_s = " ".join(f"{w:.3f}" for w in w_virt) or "-"
                        log(
                            f"   selector={self.selector} {name}: kept "
                            f"{ch['n_active_occ']} occupied (weights {w_occ_s}) and "
                            f"{ch['n_active_virt']} virtual (weights {w_virt_s}); "
                            f"froze {ch['n_frozen']}"
                        )
                    log(
                        f"   alpha/beta active spaces: principal cosines "
                        f"{' '.join(f'{x:.3f}' for x in info['active_cosines'])} "
                        f"(max_size={tuple(self.avas_max_size)}, core spin {info['core_spin']})"
                    )
                elif orbital_builder is not None and self.selector == "uno":
                    spin_orbitals = orbital_builder(emb, spin=True)
                    info = emb._uno_info
                    act_occ = " ".join(f"{n:.3f}" for n in info["occupations"][info["active"]])
                    log(
                        f"   selector=uno (fill={info['fill']}) kept "
                        f"{spin_orbitals[0].n_active_orbitals} UNOs "
                        f"(occupations {act_occ}), froze {spin_orbitals[0].inactive.size} core; "
                        f"{info['n_fractional']} fractional UNOs in subsystem A; environment "
                        f"spin-common to {info['env_max_angle_deg']:.1e} deg; electrons outside "
                        f"the complement {info['electrons_lost']:.1e}"
                    )
                elif orbital_builder is not None:
                    spin_orbitals = orbital_builder(emb, spin=True)
                    overlap = emb._apc_spin_pair_overlap[spin_orbitals[0].active]
                    log(
                        f"   selector=apc-concentric (per-spin slots) kept "
                        f"{spin_orbitals[0].n_active_orbitals} slots, froze "
                        f"{spin_orbitals[0].inactive.size} doubly-occupied "
                        f"(max_size={self.apc_max_size}, fixed={self.apc_fixed}); "
                        f"min active pair overlap {overlap.min():.3f}"
                    )
                else:
                    spin_orbitals = emb.build_orbitals_spin(
                        n_frozen_occ=self.n_frozen_occ,
                        n_virtual=self.n_virtual,
                        virtual_localizer=virtual_localizer,
                        use_relaxed=self.relax_hf,
                    )
                # Not `str(EmbeddedOrbitals)`: each set describes ONE spin (`n_occ_b=None`),
                # so its restricted `__str__` would double the electron count.
                for name, orb in zip(("alpha", "beta "), spin_orbitals):
                    n_act_occ = orb.n_occ - orb.inactive.size
                    log(
                        f"   {name}: active {orb.n_active_orbitals} orbitals = "
                        f"{n_act_occ} occupied + {orb.n_active_orbitals - n_act_occ} "
                        f"virtual; {n_act_occ} electrons  [subsystem A pool: "
                        f"{orb.n_occ} occupied ({orb.inactive.size} frozen), "
                        f"{orb.coeff.shape[1] - orb.n_occ} virtual]"
                    )
                ham = emb.embedded_hamiltonian_spin(spin_orbitals)
                # Alpha represents the pair wherever one set suffices (logging, the
                # restricted `rdm1_ao` fallback).  `orbitals_b` carries beta's own set: the
                # channels are diagonalized in DIFFERENT spans, so lifting beta's active RDM
                # through alpha's columns gives the right trace and the wrong matrix.
                orbitals, orbitals_b = spin_orbitals
                leaks = ham.meta["p_b_leak_per_spin"]
                log(
                    f"   norb={ham.norb} nelec={ham.nelec} e_core={ham.e_core:.6f} Ha "
                    f"(P_B leak per spin {leaks[0]:.2e} / {leaks[1]:.2e}; "
                    f"spin-resolved ERIs: {ham.has_spin_dependent_eri})"
                )
            elif orbital_builder is not None:
                orbitals = orbital_builder(emb)
            else:
                orbitals = emb.build_orbitals(
                    n_frozen_occ=self.n_frozen_occ,
                    n_virtual=self.n_virtual,
                    selector=selector,
                    virtual_localizer=virtual_localizer,
                    use_relaxed=self.relax_hf,
                )
            if not self.spin_downfold:
                log(f"   {orbitals}")
            if self.spin_downfold:
                pass  # already logged per channel above
            elif orbital_builder is not None and self.selector in (
                "avas",
                "ao-avas",
                "correlation-avas",
            ):
                info = emb._avas_info
                is_correlation = self.selector == "correlation-avas"
                correlation_fallback = bool(info.get("correlation_fallback"))
                w_occ = " ".join(
                    f"{w:.3f}" for w in info["occ_weights"][::-1][: info["n_active_occ"]]
                )
                if is_correlation and not correlation_fallback:
                    # The kept virtuals are ranked by MP2 marginal correlation (Ha),
                    # not by the target-AO weight.
                    w_virt = " ".join(f"{w:.4f}" for w in info.get("virt_selection_weights", []))
                    cut = f"max_size={self.avas_max_size}, mp2-marginal"
                elif is_correlation:
                    # Weak-signal guard fired: the virtuals are the standard AVAS
                    # weight selection, not the MP2 ranking.
                    w_virt = " ".join(f"{w:.3f}" for w in info.get("virt_selection_weights", []))
                    cut = f"max_size={self.avas_max_size}, avas-weights (MP2 fallback)"
                else:
                    w_virt = " ".join(
                        f"{w:.3f}"
                        for w in info.get(
                            "virt_selection_weights", info["virt_weights"][: info["n_active_virt"]]
                        )
                    )
                    cut = (
                        f"threshold={self.avas_threshold}"
                        if self.avas_max_size is None
                        else f"max_size={self.avas_max_size}"
                    )
                labels = self.avas_ao_labels or "<all fragment AOs>"
                virt_label = (
                    "MP2 marg" if is_correlation and not correlation_fallback else "weights"
                )
                log(
                    f"   selector={self.selector} ({labels}, {cut}; "
                    f"{info.get('projector', '?')}) "
                    f"kept {info['n_active_occ']} occupied (weights {w_occ or '-'}), "
                    f"{info['n_somo']} singly occupied and {info['n_active_virt']} virtual "
                    f"({virt_label} {w_virt or '-'}); froze {orbitals.inactive.size} occupied"
                )
                if correlation_fallback:
                    attempted = " ".join(
                        f"{abs(float(w)):.4f}"
                        for w in info.get("correlation_attempted_marginals", [])
                    )
                    log(
                        "   [selector] correlation-avas weak-signal guard: |MP2 marginal| "
                        f"{attempted or '-'} < {info.get('correlation_min_marginal')} Ha; "
                        "fell back to the standard AVAS weight ranking"
                    )
            elif orbital_builder is not None:
                n_kept_virt = orbitals.n_active_orbitals - (orbitals.n_occ - orbitals.inactive.size)
                log(
                    f"   selector=apc-concentric picked {n_kept_virt} virtuals and froze "
                    f"{orbitals.inactive.size} occupied (max_size={self.apc_max_size}, "
                    f"fixed={self.apc_fixed})"
                )
            elif selector is not None or virtual_localizer is not None:
                n_kept_virt = orbitals.n_active_orbitals - (orbitals.n_occ - orbitals.inactive.size)
                budget = "" if self.n_virtual is None else f" (cap {self.n_virtual})"
                log(
                    f"   selector={self.selector} picked {n_kept_virt} virtuals{budget}; "
                    f"n_frozen_occ={self.n_frozen_occ} frozen"
                )
            elif self.solver == "sqd" and self.n_virtual is None:
                log(
                    "   note: full A virtual space -- pass --n_virtual or "
                    "--selector concentric-cl/mulliken to fit a qubit budget"
                )
            if not self.spin_downfold:
                ham = emb.embedded_hamiltonian(orbitals)
                log(
                    f"   norb={ham.norb} nelec={ham.nelec} e_core={ham.e_core:.6f} Ha "
                    f"(P_B leak {ham.meta['p_b_leak']:.2e})"
                )

            log(f"== Step 3: solve with the high-level {self.solver.upper()} solver =={tag}")
            self._maybe_reseed(solver, cycle)
            result = self._solve(ham, solver, rank=rank, log=log)
            log(
                f"   E_solver  = {result.energy:.6f} Ha "
                f"(solver={result.diagnostics.get('solver', self.solver)})"
            )
            if "n_distinct_bitstrings" in result.diagnostics:
                # SQD's subspace coverage and spin: a subspace spanned by too few sampled
                # configurations sits above FCI and can drift in <S^2>, invisibly otherwise.
                dg = result.diagnostics
                target = ""
                if dg.get("spin_sq_target") is not None:
                    target = f" (target {dg['spin_sq_target']:g})"
                times = ", ".join(f"{t:g}" for t in self.evolution_time)
                log(
                    f"   SQD: {dg['n_distinct_bitstrings']} distinct sampled bitstrings from "
                    f"{dg.get('n_shots', self.shots)} shots, {dg.get('n_circuits', '?')} "
                    f"circuit(s), evolution_time {times}; <S^2> = "
                    f"{dg.get('spin_square', float('nan')):.4f}{target}; "
                    f"{dg.get('n_iterations', '?')} recovery iteration(s)"
                )
            deviation = result.check_particle_number(ham.nelec, atol=self.rdm_trace_tol)
            if result.is_spin_resolved:
                sz_dev = result.check_spin_sector(ham.nelec, atol=self.rdm_trace_tol)
                log(f"   Sz check: tr(γa) - tr(γb) matches nelec (off by {sz_dev:+.1e})")
            log(
                f"   trace(rdm1) = {np.trace(result.rdm1):.4f} "
                f"(expected {sum(ham.nelec)}, off by {deviation:+.1e})"
            )

            log(f"== Step 4: assemble the projection-based-embedding energy =={tag}")
            energy = emb.projection_energy(result, orbitals, orbitals_b)
            log("   E = E_low(total) - E_low(A) + E_high(A) + corr")
            log(
                f"     = {energy.e_low_total:.6f} - {energy.e_low_A:.6f} "
                f"+ {energy.e_high_A:.6f} + {energy.correction:.6f}"
            )
            log(f"     = {energy.total:.6f} Ha")
            log(f"   tr[γ̃^A P_B] = {energy.projector_leak:.2e} Ha (should be ~0)")
            # E_high(A) is rebased onto E_low(A)'s (ghosted subsystem-A) nuclear frame
            # before the subtraction, or the two A-terms sit on incompatible frames.
            # Surfaced so the shift is not a silent adjustment.
            log(f"   footing shift applied to E_high(A): {energy.footing_shift:.6f} Ha")

            # `converge_on` picks the criterion: "energy" stops once |ΔE| < e_tol, the
            # robust choice under a stochastic solver whose density carries sampling noise;
            # "energy_and_density" also requires max|Δγ^A| < rho_tol.
            dm_a_now = np.asarray(emb._dm_a)
            de = None
            drho = None
            converged = False
            if prev_total is not None:
                de = abs(energy.total - prev_total)
                drho = float(np.abs(dm_a_now - prev_dm_a).max())
                log(f"   Δ: |ΔE| = {de:.2e} Ha, max|Δγ^A| = {drho:.2e}")
                energy_ok = de < self.e_tol
                density_ok = drho < self.rho_tol
                converged = energy_ok and (density_ok or self.converge_on == "energy")

            is_last_cycle = cycle == self.max_cycles - 1
            total_cycles = (cycle + 1) if (converged or is_last_cycle) else None

            self._log_diagnostics_cycle(
                run_id=run_id,
                geometry_file=geometry_file,
                geometry_parameter=geometry_parameter,
                cycle=cycle,
                converged=converged,
                total_cycles=total_cycles,
                orbitals=orbitals,
                ham=ham,
                result=result,
                energy=energy,
                solver=solver,
                delta_e=de,
                max_delta_gamma_a=drho,
                rank=rank,
                log=log,
            )

            # Opt-in active-space character dump (see EmbeddingWorkflow.dump_active_mos).
            # Kept separate from diagnostics_csv so it works on any run, and non-fatal
            # like that path: a failed diagnostic must not abort the embedding.
            if self.dump_active_mos is not None and rank == 0 and not self.spin_downfold:
                try:
                    from embasi_qiskit_integration.diagnostics_csv import dump_active_space

                    written = dump_active_space(
                        self.dump_active_mos,
                        emb=emb,
                        orbitals=orbitals,
                        result=result,
                        cfg=self,
                        ham=ham,
                        cycle=cycle,
                        geometry_file=geometry_file,
                        geometry_parameter=geometry_parameter,
                    )
                    log(f"   [diagnostics] active-space dump written to {written}")
                except Exception as exc:  # noqa: BLE001 - diagnostics are optional
                    log(f"   [diagnostics] active-space dump skipped: {type(exc).__name__}: {exc}")

            if converged:
                crit = "|ΔE|" if self.converge_on == "energy" else "|ΔE| and max|Δγ^A|"
                log(f"   converged ({crit}) after {cycle + 1} cycles.")
                return energy
            prev_total, prev_dm_a = energy.total, dm_a_now

            if is_last_cycle:
                if self.max_cycles > 1:
                    log(f"   reached max_cycles={self.max_cycles} without convergence.")
                break

            log(f"== Step 5: feed the correlated 1-RDM back into the embedding =={tag}")

            # An unrestricted result keeps its spin resolution: `fed` stays the spin-summed
            # total (what the |Δγ| diagnostic reads) while `fed_split` carries the pair
            # actually fed back.  Summing the pair here would discard the polarisation and
            # make the loop a spin-summed fixed point.
            fed_split: tuple[np.ndarray, np.ndarray] | None = None
            if getattr(emb, "unrestricted", False) and result.is_spin_resolved:
                fed_a, fed_b = emb.rdm1_ao_spin(result.rdm1a, result.rdm1b, orbitals, orbitals_b)
                fed = fed_a + fed_b
                fed_split = (fed_a, fed_b)
            else:
                fed = emb.rdm1_ao(result.rdm1, orbitals)
            # Spin-resolved feedback: DIIS and the linear mixing act on the STACKED pair
            # rather than the total.  One coefficient set still covers both channels (they
            # share a fixed point), but the residual now measures each channel's own error,
            # so a badly-converging channel is damped on its own terms instead of having its
            # error masked by cancellation in the sum.
            spin_mixed = fed_split is not None
            vec_now = np.stack(emb._dm_a_spin) if (spin_mixed and emb._dm_a_spin) else dm_a_now
            vec_fed = np.stack(fed_split) if spin_mixed else fed
            if spin_mixed and np.asarray(vec_now).shape != np.asarray(vec_fed).shape:
                # No per-spin input to form a residual against (first cycle after a
                # restricted start): fall back to the spin-summed vector this round.
                vec_now, vec_fed, spin_mixed = dm_a_now, fed, False
                fed_split = None

            mixing_desc = f"mix_alpha={self.mix_alpha}"
            extrapolated = None
            if self.diis:
                # The convergence vector's SHAPE can change between cycles, since
                # `spin_mixed` is demoted whenever the adapter has no per-spin `gamma^A` to
                # form a residual against.  A subspace spanning both shapes is not a
                # subspace: `np.vdot` raises `ValueError` -- NOT the `LinAlgError`
                # `_diis_extrapolate` guards -- so it escapes and aborts the whole loop.
                # Drop the stale history and restart the subspace from this cycle.
                if (
                    diis_residuals
                    and np.asarray(diis_residuals[-1]).shape != np.asarray(vec_fed - vec_now).shape
                ):
                    log(
                        "   DIIS subspace reset: the convergence vector changed shape "
                        f"({'spin-summed -> per-spin' if spin_mixed else 'per-spin -> spin-summed'})."
                    )
                    diis_inputs.clear()
                    diis_outputs.clear()
                    diis_residuals.clear()
                diis_inputs.append(vec_now)
                diis_outputs.append(vec_fed)
                diis_residuals.append(vec_fed - vec_now)
                if len(diis_residuals) > self.diis_size:
                    diis_inputs.pop(0)
                    diis_outputs.pop(0)
                    diis_residuals.pop(0)
                if len(diis_residuals) >= 2:
                    extrapolated = self._diis_extrapolate(diis_residuals, diis_outputs)
                if extrapolated is not None:
                    vec_fed = extrapolated
                    per = " per-spin" if spin_mixed else ""
                    mixing_desc = f"diis(n={len(diis_residuals)}){per}"
                else:
                    mixing_desc = f"mix_alpha={self.mix_alpha} (DIIS bootstrap/fallback)"
            # Linear mixing: DIIS's bootstrap cycle (< 2 vectors), its singular-subspace
            # fallback, and --diis=False.  `prev_fed` carries the previous cycle's vector
            # shape, so only mix when the two agree.
            if (
                extrapolated is None
                and prev_fed is not None
                and self.mix_alpha != 1.0
                and np.asarray(prev_fed).shape == np.asarray(vec_fed).shape
            ):
                vec_fed = self.mix_alpha * vec_fed + (1.0 - self.mix_alpha) * prev_fed
            prev_fed = vec_fed
            # Unstack: `fed` stays the spin-summed total (the |Δ| diagnostic and the
            # restricted path read it), `fed_split` the mixed channels.
            if spin_mixed:
                arr = np.asarray(vec_fed)
                fed_split = (arr[0], arr[1])
                fed = arr[0] + arr[1]
            else:
                fed = np.asarray(vec_fed)
            # No rescaling needed: the pair itself went through DIIS/mixing above, so
            # `fed_split` and `fed` are consistent by construction (`fed` is their sum).
            fed_in: np.ndarray | tuple[np.ndarray, np.ndarray] = (
                fed_split if fed_split is not None else fed
            )
            # Currently commented out the old outer loop behaviour where the
            # low level potential is re-constructed and subtracted from the
            # supersystem embedding potential.
            # emb.run_low_level(dma_in=fed_in, dmb_in=emb._dm_b)
            emb.run_low_level_a_only(dma_in=fed_in, dmb_in=emb._dm_b)
            spin_note = "" if fed_split is None else " [per-spin pair]"
            log(f"   embedded Fock rebuilt at γ̃^A + γ^B ({mixing_desc}){spin_note}.")

        return energy

    def _log_diagnostics_cycle(
        self,
        *,
        run_id: str,
        geometry_file: str,
        geometry_parameter: float | None,
        cycle: int,
        converged: bool,
        total_cycles: int | None,
        orbitals,
        ham,
        result,
        energy,
        solver,
        delta_e: float | None,
        max_delta_gamma_a: float | None,
        rank: int,
        log,
    ) -> None:
        """Log one diagnostics row for the current cycle, if logging is enabled.

        Logging is strictly optional and non-fatal: if disabled (diagnostics_csv is None),
        this is a no-op; if enabled but fails (bad path, missing data), a warning is logged
        and execution continues. This ensures diagnostic failures never abort the outer loop.
        """
        if self.diagnostics_csv is None or rank != 0:
            return

        try:
            from embasi_qiskit_integration.diagnostics_csv import (
                append_diagnostics_row,
                build_diagnostics_row,
            )

            row = build_diagnostics_row(
                self,
                run_id=run_id,
                geometry_file=geometry_file,
                geometry_parameter=geometry_parameter,
                cycle=cycle,
                converged=converged,
                total_cycles=total_cycles,
                orbitals=orbitals,
                ham=ham,
                result=result,
                energy=energy,
                solver=solver,
            )
            # Add delta_E and max_delta_gamma_A (computed in convergence check, may be None)
            row["delta_E"] = delta_e
            row["max_delta_gamma_A"] = max_delta_gamma_a

            append_diagnostics_row(self.diagnostics_csv, row)
        except Exception as exc:  # noqa: BLE001
            log(f"   [diagnostics] skipped cycle {cycle + 1}: {type(exc).__name__}: {exc}")

    @staticmethod
    def _diis_extrapolate(
        residuals: list[np.ndarray], outputs: list[np.ndarray]
    ) -> np.ndarray | None:
        """Pulay/DIIS extrapolation; see :func:`diis_extrapolate`."""
        return diis_extrapolate(residuals, outputs)

    def _maybe_reseed(self, solver, cycle: int) -> None:
        """Advance the SQD seed each cycle unless the subspace is carried over.

        Only SQDSolver has a ``seed``; FCI is deterministic and ignores this.
        With ``reseed_sqd`` the seed advances per cycle so each iteration draws a
        fresh sampled subspace; without it the seed is held so the subspace is
        reused (frozen at the cycle-0 density).

        Assigns :func:`seed_for_cycle`'s *absolute* value rather than bumping
        ``solver.seed`` in place.  Same sequence, but now a pure function of
        ``(self.seed, cycle)``, so an out-of-process driver reproduces the schedule
        from the cycle index alone.  Note it must read ``self.seed`` (the configured
        base), never ``solver.seed`` (already advanced) -- otherwise the triangular
        accumulation happens twice.
        """
        if cycle == 0 or not hasattr(solver, "seed"):
            return
        if self.reseed_sqd and solver.seed is not None:
            solver.seed = seed_for_cycle(self.seed, cycle, reseed=self.reseed_sqd)

    # ---------------- construction ---------------- #
    def _build_adapter(self, *, parallel: bool) -> ProjectionEmbeddingAdapter:
        """Set up ProjectionEmbedding exactly as the EmbASI PySCF example does."""
        return build_adapter(self, parallel=parallel)

    def _build_atoms(self) -> tuple[Any, int]:
        """Return ``(ase.Atoms, charge)`` for the requested geometry source."""
        return build_atoms(self)

    def _build_selector(
        self, emb: ProjectionEmbeddingAdapter, *, log=None, use_relaxed: bool = False
    ):
        """Build the active-virtual shaping hook from ``self.selector``.

        See :func:`build_selector`, which this delegates to.
        """
        return build_selector(self, emb, log=log, use_relaxed=use_relaxed)

    def _check_target_s2(self) -> None:
        """Reject a ``--target_s2`` that no spin state has, or the ``--spin`` sector excludes."""
        if self.target_s2 is None:
            return
        # --target_s2 is S(S+1), not 2S: only 0, 0.75, 2, 3.75, 6, ... exist, and S must be
        # reachable from the M_s the --spin sector fixes (S >= |M_s|, same parity).
        two_s = np.sqrt(1.0 + 4.0 * float(self.target_s2)) - 1.0
        if abs(two_s - round(two_s)) > 1e-6:
            valid = ", ".join(f"{0.25 * n * (n + 2):g}" for n in range(6))
            raise ValueError(
                f"--target_s2 {self.target_s2:g} is not S(S+1) for any spin S (valid: "
                f"{valid}, ...).  It is <S^2>, not 2S: singlet 0, doublet 0.75, "
                "triplet 2, quintet 6."
            )
        if round(two_s) < abs(self.spin) or (round(two_s) - abs(self.spin)) % 2:
            raise ValueError(
                f"--target_s2 {self.target_s2:g} (2S = {round(two_s)}) is not reachable "
                f"from --spin {self.spin} (2M_s): need 2S >= |2M_s| with the same parity"
            )

    def _check_torch_sci_parallelism(self) -> None:
        """Reject contradictory torch-sci parallelism options before any work."""
        if self.torch_sci_devices is not None and self.torch_sci_device is not None:
            raise ValueError(
                "--torch_sci_devices and --torch_sci_device are mutually exclusive: "
                "pass a device list for batch-parallel multi-GPU, or one device"
            )
        if self.torch_sci_devices is not None and self.torch_sci_distributed:
            raise ValueError(
                "--torch_sci_distributed and --torch_sci_devices are mutually exclusive: "
                "the distributed state-vector mode selects its own ranks/devices"
            )
        if self.torch_sci_distributed and self.torch_sci_device is not None:
            raise ValueError(
                "--torch_sci_distributed and --torch_sci_device are mutually exclusive: "
                "the distributed mode uses all visible GPUs (or the launcher's ranks)"
            )

    def _torch_sci_kwargs(self) -> dict:
        """The torch-sci engine kwargs implied by the parallelism options."""
        kwargs: dict = {"apply_ab_projection": self.torch_sci_apply_ab_projection}
        if self.torch_sci_distributed:
            kwargs["distributed"] = True
        if self.torch_sci_devices is not None:
            kwargs["devices"] = list(self.torch_sci_devices)
        if self.torch_sci_device is not None:
            kwargs["device"] = self.torch_sci_device
        return kwargs

    def _build_solver(self):
        from embasi_qiskit_integration.solvers import FCISolver, SQDSolver

        self._check_torch_sci_parallelism()
        if self.target_s2 is not None:
            self._check_target_s2()
            # <S^2> is evaluated assuming alpha and beta share one orbital set, which the
            # per-spin downfold only guarantees with the UNO selector.  Both solvers take
            # it: FCI as a fix_spin_ penalty, SQD as its spin_sq (the same penalty, applied
            # to the subspace diagonalisation).
            if self.spin_downfold and self.selector != "uno":
                raise ValueError(
                    "--target_s2 with --spin_downfold needs --selector uno (shared alpha/beta "
                    f"orbitals); selector={self.selector!r} gives each spin its own orbitals"
                )
        if self.solver == "fci":
            return FCISolver(target_s2=self.target_s2, spin_average=self.fci_spin_average)

        from embasi_qiskit_integration.circuit_run import build_sampler

        # ``runtime`` plugs in real quantum hardware: configured IBM Quantum
        # credentials, least-busy backend unless --backend names one.
        sampler = build_sampler(
            self.sampler,
            counts=str(DATA_DIR / "mock_counts.json"),
            backend=self.backend,
            optimization_level=self.optimization_level,
            default_shots=self.shots,
            aer_method=self.aer_method,
            mps_max_bond_dimension=self.mps_max_bond_dimension,
            mps_truncation_threshold=self.mps_truncation_threshold,
        )
        return SQDSolver(
            sampler,
            shots=self.shots,
            seed=self.seed,
            method=self.sqd_method,
            evolution_time=self.evolution_time,
            num_groups=self.num_groups,
            num_randomizations=self.num_randomizations,
            optimize=self.optimize,
            time_limit=self.time_limit,
            relabel_solver=self.relabel_solver,
            cpsat_workers=self.cpsat_workers,
            cpsat_deterministic=self.cpsat_deterministic,
            per_time_randomization=self.per_time_randomization,
            relabel_cache=self.relabel_cache,
            highs_deterministic=self.highs_deterministic,
            workers=self.workers,
            spin_sq=self.target_s2,
            sci_solver=self.sci_solver,
            torch_sci_kwargs=self._torch_sci_kwargs(),
        )

    def _solve(self, ham, solver, *, rank, log) -> SolverResult:
        """Solve in-process, or via the two-process file handoff.

        Both paths are MPI-safe: rank 0 does the solving/IO and the resulting
        :class:`SolverResult` is broadcast to every rank.
        """
        if getattr(solver, "requires_collective_launch", lambda: False)():
            raise RuntimeError(
                "this SQD configuration needs a collective solve on every "
                "launcher-owned rank (torch-sci distributed= under an external "
                "torchrun/srun launch or an initialized process group), but the "
                "embedding workflow solves on rank 0 only. Use the self-spawned "
                "distributed=True (one rank per visible GPU on rank 0), devices=[...] "
                "for batch-parallel multi-GPU, or run the solve outside the workflow."
            )
        if self.handoff == "in-process":
            from embasi_qiskit_integration.ipc import rank0_solve

            return rank0_solve(solver, ham)

        # Two-process: rank 0 writes a job dir and solves it (standing in for the
        # separate `embasi-qiskit-integration solve <dir> --watch` process), then
        # broadcasts the result so every rank returns the same SolverResult.
        import tempfile

        from embasi_qiskit_integration import ipc

        result = None
        if rank == 0:
            job_dir = self.job_dir or Path(tempfile.mkdtemp(prefix="eqi_jobdir_"))
            ipc.write_job(ham, job_dir)
            log(f"   wrote job to {job_dir} (process B would run 'solve --watch')")
            solved = solver.solve(ipc.read_job(job_dir))
            ipc.write_result(solved, job_dir)
            result = ipc.read_result(job_dir)
        return broadcast(result)


def main() -> None:
    CliApp.run(EmbeddingWorkflow)


if __name__ == "__main__":
    main()
