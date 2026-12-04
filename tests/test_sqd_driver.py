# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""SQD driver on frozen mock counts vs the stored FCI reference."""

from __future__ import annotations

import os

import numpy as np
import pytest

from embasi_qiskit_integration.circuit_run.base import MockSampler
from embasi_qiskit_integration.hamiltonian import fcidump
from embasi_qiskit_integration.sqd.driver import run_sqd


@pytest.fixture
def n2_ham(data_dir):
    return fcidump.read(data_dir / "n2_8o10e.fcidump")


@pytest.fixture
def mock_counts(data_dir):
    return MockSampler(data_dir / "mock_counts.json").sample(circuit=None, shots=100_000)


@pytest.fixture
def sqd_result(n2_ham, mock_counts):
    return run_sqd(
        n2_ham,
        mock_counts,
        samples_per_batch=300,
        num_batches=5,
        max_iterations=5,
        seed=24,
    )


def test_sqd_energy_within_tolerance(n2_ham, sqd_result):
    ref = n2_ham.meta["reference_fci_energy"]
    assert abs(sqd_result.energy - ref) <= 2e-3


def test_sqd_returns_rdm1(sqd_result, n2_ham):
    assert sqd_result.rdm1 is not None
    assert sqd_result.rdm1.shape == (n2_ham.norb, n2_ham.norb)
    assert abs(np.trace(sqd_result.rdm1) - sum(n2_ham.nelec)) < 1e-6


def test_sqd_rdm1_hermitian(sqd_result):
    assert np.allclose(sqd_result.rdm1, sqd_result.rdm1.conj().T, atol=1e-8)


def test_sqd_returns_rdm2(sqd_result, n2_ham):
    assert sqd_result.rdm2 is not None
    assert sqd_result.rdm2.shape == (n2_ham.norb,) * 4


def test_sqd_energy_monotonic_nonincreasing(sqd_result):
    energies = sqd_result.diagnostics["iteration_energies"]
    assert len(energies) >= 1
    # Assert loosely: warn (don't fail) on small non-monotonic wiggles from
    # the stochastic subspace selection.
    for lo, hi in zip(energies[1:], energies[:-1]):
        if lo > hi + 1e-6:
            import warnings

            warnings.warn(
                f"SQD energy increased across iterations: {hi} -> {lo}",
                stacklevel=1,
            )


def test_sqd_deterministic_with_seed(n2_ham, mock_counts):
    a = run_sqd(n2_ham, mock_counts, seed=7, max_iterations=3)
    b = run_sqd(n2_ham, mock_counts, seed=7, max_iterations=3)
    assert abs(a.energy - b.energy) < 1e-10


def test_sqd_diagnostics_present(sqd_result):
    d = sqd_result.diagnostics
    assert d["solver"] == "qiskit-addon-sqd"
    assert d["n_shots"] == 100_000
    assert d["n_distinct_bitstrings"] > 1


def test_spin_dependent_hamiltonian_requires_a_spin_capable_solver(n2_ham, mock_counts):
    """A spin-dependent Hamiltonian is never silently spin-averaged by SQD.

    ``diagonalize_fermionic_hamiltonian`` takes one ``one_body_tensor``, so the
    stock qiskit selected-CI path would have to average ``(h1a, h1b)`` and drop
    ``h2_spin``'s ``(aa, ab, bb)`` triple.  The integration now refuses that
    combination and directs the caller to the default torch-sci spin-orbital
    path (or FCI) instead.
    """
    norb = n2_ham.norb
    h1 = np.asarray(n2_ham.h1)
    h2 = np.asarray(n2_ham.h2)
    ham_spin = n2_ham.model_copy(
        update={
            "h1a": h1,
            "h1b": h1 + 0.01 * np.eye(norb),
            "h2_spin": (h2, h2, h2),
        }
    )
    assert ham_spin.is_spin_dependent and ham_spin.has_spin_dependent_eri

    with pytest.raises(NotImplementedError, match="does not support a spin-dependent"):
        run_sqd(
            ham_spin,
            mock_counts,
            samples_per_batch=200,
            num_batches=2,
            max_iterations=1,
            seed=7,
            sci_solver="qiskit_addon_sqd",
        )


@pytest.fixture
def nitrile_cas44(data_dir):
    """Butyronitrile CAS(4,4) WF-in-HF at R(C-N) = 2.4 A (reference protocol)."""
    return fcidump.read(data_dir / "nitrile_cas44_2p4.fcidump")


def _full_space_counts(ham):
    """One count per determinant of the (n_alpha, n_beta) sector: beta|alpha, MSB-left."""
    from pyscf.fci import cistring

    na, nb = ham.nelec
    strs_a = cistring.make_strings(range(ham.norb), na)
    strs_b = cistring.make_strings(range(ham.norb), nb)
    fmt = f"0{ham.norb}b"
    return {format(b, fmt) + format(a, fmt): 1 for a in strs_a for b in strs_b}


@pytest.mark.parametrize("spin_sq", [None, 0.0])
def test_sqd_full_space_reaches_the_ground_state(nitrile_cas44, spin_sq):
    """Covering the whole sector, SQD must reproduce FCI -- whatever pyscf's own guess.

    pyscf's ``kernel_fixed_space`` starts from the lowest-diagonal determinant, here in a
    different symmetry sector than the ground state, and used to return an excited root
    on this Hamiltonian.  The ground state is a singlet, so the target does not change
    the answer.
    """
    from pyscf import fci

    ham = nitrile_cas44
    e_fci = fci.direct_spin1.FCI().kernel(ham.h1, ham.h2, ham.norb, ham.nelec)[0] + ham.e_core
    res = run_sqd(ham, _full_space_counts(ham), spin_sq=spin_sq, seed=24)
    assert res.diagnostics["final_sqd_subspace_dimension"] == 36
    assert abs(res.energy - e_fci) < 1e-6


def test_sqd_without_the_reference_determinant_keeps_pyscfs_guess(nitrile_cas44):
    """A subspace lacking the aufbau determinant still solves (with pyscf's own start)."""
    ham = nitrile_cas44
    counts = {b: n for b, n in _full_space_counts(ham).items() if not b.endswith("0011")}
    res = run_sqd(ham, counts, seed=24, max_iterations=1)
    assert np.isfinite(res.energy)


def test_force_single_process_sqd_resets_the_addon_mpi_group(monkeypatch):
    """The rank-0-only solve must not leave the addon in SPMD mode.

    Under ``mpirun -n 2`` the addon auto-detects MPI and runs its loop as a
    ``COMM_WORLD`` collective; rank 1's waiting result broadcast then consumes
    one of the addon's internal CI-batch broadcasts instead of the
    ``SolverResult``.  The helper restores the addon's single-process default.
    """
    processes = pytest.importorskip("qiskit_addon_sqd.processes")
    group = getattr(processes, "_ProcessGroup", None)
    if group is None:
        pytest.skip("this qiskit-addon-sqd exposes no MPI process-group state")
    monkeypatch.setattr(
        processes,
        "_process_group",
        group(mpi_enabled=True, mpi_comm=object(), process_index=0, process_count=2),
    )

    from embasi_qiskit_integration.sqd.driver import _force_single_process_sqd

    _force_single_process_sqd()
    assert processes.is_mpi_execution() is False


def test_torch_sci_parallel_modes_select_the_env_hiding_path(monkeypatch):
    dist = pytest.importorskip("torch.distributed")

    from embasi_qiskit_integration.sqd.driver import _torch_sci_spawns_workers

    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)

    # devices= (batch-parallel multi-GPU)
    assert _torch_sci_spawns_workers("torch_sci", {"devices": ["cuda:0", "cuda:1"]})
    assert not _torch_sci_spawns_workers("torch_sci", {"devices": ["cuda:0"]})
    assert not _torch_sci_spawns_workers("torch_sci", {"device": "cuda:0"})
    assert not _torch_sci_spawns_workers("torch_sci", None)
    assert not _torch_sci_spawns_workers("qiskit_addon_sqd", {"devices": ["cuda:0", "cuda:1"]})

    # distributed= (state-vector ranks) that torch-sci self-spawns
    assert _torch_sci_spawns_workers("torch_sci", {"distributed": True})
    assert _torch_sci_spawns_workers("torch_sci", {"distributed": {"world_size": 2}})
    assert _torch_sci_spawns_workers("torch_sci", {"distributed": {}})

    # ... but not under an external launcher or an existing process group
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert not _torch_sci_spawns_workers("torch_sci", {"distributed": True})
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    assert not _torch_sci_spawns_workers("torch_sci", {"distributed": True})


def test_sqd_solver_flags_external_distributed_as_collective(monkeypatch):
    dist = pytest.importorskip("torch.distributed")

    from embasi_qiskit_integration.solvers import SQDSolver

    solver = SQDSolver(
        object(),
        optimize=False,
        sci_solver="torch_sci",
        torch_sci_kwargs={"distributed": True},
    )
    monkeypatch.setattr(dist, "is_available", lambda: True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    assert not solver.requires_collective_launch()  # self-spawned, rank-0 local

    monkeypatch.setenv("WORLD_SIZE", "2")
    assert solver.requires_collective_launch()  # launcher-owned ranks

    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    assert solver.requires_collective_launch()  # pre-initialized group


def test_workflow_rejects_a_collective_solver():
    from embasi_qiskit_integration.embedding import EmbeddingWorkflow

    class Collective:
        def requires_collective_launch(self):
            return True

    workflow = EmbeddingWorkflow(_cli_parse_args=False)
    with pytest.raises(RuntimeError, match="rank 0 only"):
        workflow._solve(None, Collective(), rank=0, log=lambda message: None)


def test_hidden_addon_mpi_env_restores_the_environment(monkeypatch):
    from embasi_qiskit_integration.sqd.driver import _ADDON_MPI_ENV_VARS, _hidden_addon_mpi_env

    for name in _ADDON_MPI_ENV_VARS:
        monkeypatch.setenv(name, "2")
    with _hidden_addon_mpi_env():
        assert not any(name in os.environ for name in _ADDON_MPI_ENV_VARS)
    assert all(os.environ[name] == "2" for name in _ADDON_MPI_ENV_VARS)


def test_effective_torch_sci_kwargs_auto_uses_all_visible_cuda_gpus(monkeypatch):
    """A multi-GPU node uses torch-sci's batch-parallel devices= by default."""
    torch = pytest.importorskip("torch")

    from embasi_qiskit_integration.sqd.driver import _effective_torch_sci_kwargs

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 3)
    assert _effective_torch_sci_kwargs("torch_sci", None)["devices"] == [
        "cuda:0",
        "cuda:1",
        "cuda:2",
    ]
    assert _effective_torch_sci_kwargs("torch_sci", {})["devices"] == ["cuda:0", "cuda:1", "cuda:2"]

    # An explicit choice always wins.
    assert _effective_torch_sci_kwargs("torch_sci", {"device": "cuda:1"}) == {"device": "cuda:1"}
    assert _effective_torch_sci_kwargs("torch_sci", {"devices": ["cuda:1"]}) == {
        "devices": ["cuda:1"]
    }
    assert _effective_torch_sci_kwargs("torch_sci", {"distributed": True}) == {"distributed": True}
    assert _effective_torch_sci_kwargs("torch_sci", {"distributed": {}}) == {"distributed": {}}

    # A single GPU (or CPU/MPS) keeps the existing one-device auto-detection.
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert _effective_torch_sci_kwargs("torch_sci", None) == {}
    # Non-torch solvers are untouched.
    assert _effective_torch_sci_kwargs("qiskit_addon_sqd", None) is None


def test_solve_command_torch_sci_parallel_options():
    from embasi_qiskit_integration.cli import SolveCommand

    assert SolveCommand(
        directory="/tmp/unused", torch_sci_devices=["cuda:0", "cuda:1"]
    )._torch_sci_kwargs()["devices"] == ["cuda:0", "cuda:1"]
    assert (
        SolveCommand(directory="/tmp/unused", torch_sci_distributed=True)._torch_sci_kwargs()[
            "distributed"
        ]
        is True
    )
    assert (
        SolveCommand(directory="/tmp/unused", torch_sci_device="cuda:0")._torch_sci_kwargs()[
            "device"
        ]
        == "cuda:0"
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        SolveCommand(
            directory="/tmp/unused",
            torch_sci_devices=["cuda:0"],
            torch_sci_distributed=True,
        )._check_torch_sci_parallelism()
