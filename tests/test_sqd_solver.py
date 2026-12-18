# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""End-to-end SQDSolver (MockSampler) vs FCISolver on identical integrals."""

from __future__ import annotations

import numpy as np
import pytest

from embasi_qiskit_integration.circuit_run.base import MockSampler
from embasi_qiskit_integration.hamiltonian import fcidump
from embasi_qiskit_integration.solvers import FCISolver, SQDSolver


@pytest.fixture
def n2_ham(data_dir):
    return fcidump.read(data_dir / "n2_8o10e.fcidump")


@pytest.fixture
def mock_sampler(data_dir):
    return MockSampler(data_dir / "mock_counts.json")


def test_sqdsolver_matches_fci(n2_ham, mock_sampler):
    fci = FCISolver().solve(n2_ham)
    sqd = SQDSolver(mock_sampler, shots=100_000, seed=24).solve(n2_ham)
    assert abs(sqd.energy - fci.energy) <= 2e-3


def test_sqdsolver_diagnostics(n2_ham, mock_sampler):
    res = SQDSolver(mock_sampler, shots=100_000, seed=24).solve(n2_ham)
    d = res.diagnostics
    assert d["shots"] == 100_000
    assert d["sampler"] == "MockSampler"
    assert d["ansatz"] == "sqdrift"
    assert d["seed"] == 24
    assert "versions" in d and "qiskit" in d["versions"]
    assert d["fcidump_sha"] == n2_ham.meta.get("sha")


def test_sqdsolver_returns_rdms(n2_ham, mock_sampler):
    res = SQDSolver(mock_sampler, seed=24).solve(n2_ham)
    assert res.rdm1.shape == (n2_ham.norb, n2_ham.norb)
    assert abs(np.trace(res.rdm1) - sum(n2_ham.nelec)) < 1e-6
    assert res.rdm2 is not None


def test_mock_sampler_needs_no_circuit(n2_ham, mock_sampler):
    """Replay runs build no circuit at all, so they need no fermions extra."""
    solver = SQDSolver(mock_sampler, shots=100_000, seed=24)
    assert solver.build_circuits(n2_ham) == [None]


def test_ensemble_counts_are_pooled(n2_ham, data_dir):
    """N circuits are each sampled and their counts summed, not discarded.

    Uses MockSampler (one counts dict per requested circuit), so pooling N
    replays of a fixed distribution must multiply the shot total by N.
    """
    sampler = MockSampler(data_dir / "mock_counts.json")
    counts_list = sampler.run([None] * 3, shots=1000)
    assert len(counts_list) == 3

    from embasi_qiskit_integration.circuit_run import merge_counts

    pooled = merge_counts(counts_list)
    assert sum(pooled.values()) == 3000
    # Pooling does not invent or drop configurations.
    assert set(pooled) == set(counts_list[0])


def test_mock_sampler_permutations_stay_aligned(n2_ham, mock_sampler):
    """The replay path must record a permutation slot per circuit.

    ``solve`` un-permutes the counts before pooling, which requires the
    permutations to be aligned one-to-one with the sampled circuits. ``MockSampler``
    builds no circuits at all, so the placeholder has to be tracked too, otherwise
    the alignment check fires on a pure-replay run.
    """
    solver = SQDSolver(mock_sampler, shots=100_000, seed=24)
    circuits = solver.build_circuits(n2_ham)
    assert len(solver._permutations) == len(circuits)
    assert solver._permutations == [None]
    # And a full solve completes (the alignment assertion inside solve() passes).
    assert solver.solve(n2_ham).diagnostics["n_permuted"] == 0


def test_optimize_defaults_to_solver_availability(mock_sampler):
    """Default ``optimize`` follows whether the relabel extra is installed.

    The solver stack is an optional extra, so defaulting to a hard True would
    break every install that has qiskit-fermions but not pyomo. The default probes
    instead.
    """
    from embasi_qiskit_integration.circuit_generator.relabel import relabel_available

    assert SQDSolver(mock_sampler).optimize is relabel_available()
    # An explicit value always wins over the probe.
    assert SQDSolver(mock_sampler, optimize=False).optimize is False


def test_explicit_bitstring_with_relabeling_is_refused(n2_ham):
    """An explicit determinant plus a permuted circuit is a wrong answer, so refuse.

    ``initial_state_bitstring`` is applied verbatim; under relabeling it would set
    the occupation on permuted mode indices, giving a plausible-looking energy for
    the wrong determinant with nothing to flag it.
    """
    pytest.importorskip("qiskit_fermions")
    from embasi_qiskit_integration.circuit_generator.relabel import relabel_available

    if not relabel_available():
        pytest.skip("relabel solver stack not installed (relabel extra)")

    from embasi_qiskit_integration.circuit_run.aer import AerSampler

    solver = SQDSolver(
        AerSampler(),
        method="qdrift",
        evolution_time=1.0,
        num_groups=10,
        num_randomizations=1,
        seed=42,
        optimize=True,
        initial_state_bitstring="0001111100011111",
    )
    with pytest.raises(ValueError, match="cannot be combined with optimize=True"):
        solver.build_circuits(n2_ham)


def test_sweep_axes_build_their_product_and_pool_it(n2_ham):
    """``evolution_time`` and ``num_groups`` are sweep axes: the ensemble is their product
    times ``num_randomizations``, all handed to one SQD run, not just the first point."""
    pytest.importorskip("qiskit_fermions")
    from embasi_qiskit_integration.circuit_run.aer import AerSampler

    solver = SQDSolver(
        AerSampler(),
        method="qdrift",
        evolution_time=[1.0, 2.0, 3.0],
        num_groups=[5, 10],
        num_randomizations=2,
        seed=42,
        optimize=False,
    )
    assert len(solver.build_circuits(n2_ham)) == 3 * 2 * 2
    solver.evolution_time, solver.num_groups = 1.0, 5  # scalars: a one-point sweep
    assert len(solver.build_circuits(n2_ham)) == 2


def test_workflow_forwards_circuit_construction_flags(monkeypatch):
    """The circuit-construction flags reach SQDSolver, with their defaults."""
    import sys

    from embasi_qiskit_integration.embedding import EmbeddingWorkflow

    common = {"solver": "sqd", "sampler": "aer", "aer_method": "statevector"}
    monkeypatch.setattr(sys, "argv", ["prog"])
    default = EmbeddingWorkflow(**common)._build_solver()
    assert (default.optimize, default.time_limit, default.workers) == (True, 10.0, 1)
    assert (default.relabel_solver, default.cpsat_workers) == ("cpsat", 1)
    assert (default.cpsat_deterministic, default.per_time_randomization) == (False, False)
    assert (default.relabel_cache, default.highs_deterministic) == (True, False)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prog",
            *("--optimize", "False", "--time_limit", "2.5", "--workers", "8"),
            *("--relabel_solver", "cpsat", "--cpsat_workers", "4"),
            *("--cpsat_deterministic", "true", "--per_time_randomization", "true"),
            *("--relabel_cache", "false", "--highs_deterministic", "true"),
        ],
    )
    flagged = EmbeddingWorkflow(**common)._build_solver()
    assert (flagged.optimize, flagged.time_limit, flagged.workers) == (False, 2.5, 8)
    assert (flagged.relabel_solver, flagged.cpsat_workers) == ("cpsat", 4)
    assert (flagged.cpsat_deterministic, flagged.per_time_randomization) == (True, True)
    assert (flagged.relabel_cache, flagged.highs_deterministic) == (False, True)


def test_workflow_torch_sci_parallel_options():
    from embasi_qiskit_integration.embedding import EmbeddingWorkflow

    assert EmbeddingWorkflow(
        _cli_parse_args=False, torch_sci_devices=["cuda:0", "cuda:1"]
    )._torch_sci_kwargs()["devices"] == ["cuda:0", "cuda:1"]
    assert (
        EmbeddingWorkflow(_cli_parse_args=False, torch_sci_distributed=True)._torch_sci_kwargs()[
            "distributed"
        ]
        is True
    )
    assert (
        EmbeddingWorkflow(_cli_parse_args=False, torch_sci_device="cuda:0")._torch_sci_kwargs()[
            "device"
        ]
        == "cuda:0"
    )

    for options in (
        {"torch_sci_devices": ["cuda:0"], "torch_sci_device": "cuda:0"},
        {"torch_sci_devices": ["cuda:0"], "torch_sci_distributed": True},
        {"torch_sci_distributed": True, "torch_sci_device": "cuda:0"},
    ):
        workflow = EmbeddingWorkflow(_cli_parse_args=False, **options)
        with pytest.raises(ValueError, match="mutually exclusive"):
            workflow._check_torch_sci_parallelism()


def test_workflow_forwards_torch_sci_parallel_options_to_the_solver():
    from embasi_qiskit_integration.embedding import EmbeddingWorkflow

    common = {"solver": "sqd", "sampler": "aer", "aer_method": "statevector"}
    solver = EmbeddingWorkflow(
        _cli_parse_args=False, torch_sci_distributed=True, **common
    )._build_solver()
    assert solver.torch_sci_kwargs["distributed"] is True


def test_workflow_parses_torch_sci_parallel_options_from_cli(monkeypatch):
    import sys

    from embasi_qiskit_integration.embedding import EmbeddingWorkflow

    monkeypatch.setattr(sys, "argv", ["prog", "--torch_sci_devices", '["cuda:0", "cuda:1"]'])
    assert EmbeddingWorkflow().torch_sci_devices == ["cuda:0", "cuda:1"]

    monkeypatch.setattr(sys, "argv", ["prog", "--torch_sci_distributed", "true"])
    assert EmbeddingWorkflow().torch_sci_distributed is True


def _wide_core(num_qubits: int = 40):
    """An unmeasured core wider than Aer's statevector cap, with non-standard ops."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import DiagonalGate, MCXGate, UCGate, UnitaryGate
    from qiskit.quantum_info import random_unitary

    opaque = QuantumCircuit(2, name="opaque_fermionic")
    opaque.h(0)
    opaque.cx(0, 1)
    core = QuantumCircuit(num_qubits)
    core.append(UnitaryGate(random_unitary(4, seed=1)), [0, 1])
    core.append(DiagonalGate([1, 1j, -1, -1j]), [2, 3])
    core.append(UCGate([np.eye(2), np.array([[0, 1], [1, 0]])]), [4, 5])
    core.append(MCXGate(3), [6, 7, 8, 9])
    core.append(opaque.to_gate(), [num_qubits - 2, num_qubits - 1])
    return core


@pytest.mark.parametrize("method", ["matrix_product_state", "statevector"])
def test_build_circuits_past_the_statevector_cap(monkeypatch, method):
    """Decomposition targets the sampler's Aer method with no width cap.

    Transpiling against ``AerSimulator()`` refused anything wider than the
    statevector memory cap at build time, though MPS or a QPU could run it. The
    decomposed circuit must also keep only ops the chosen method runs natively.
    """
    from types import SimpleNamespace

    from qiskit_aer import AerSimulator

    from embasi_qiskit_integration.circuit_generator import sqdrift
    from embasi_qiskit_integration.circuit_run.aer import AerSampler

    core = _wide_core()
    assert core.num_qubits > AerSimulator().num_qubits
    fake = sqdrift.SqdriftBuildResult(circuits=[core], permutations=[None])
    monkeypatch.setattr(sqdrift, "build_sqdrift_circuits", lambda *a, **k: fake)

    sampler = AerSampler(method=method)
    ham = SimpleNamespace(norb=core.num_qubits // 2, nelec=(2, 2))
    (circuit,) = SQDSolver(sampler, seed=1, optimize=False).build_circuits(ham)

    assert circuit.num_qubits == core.num_qubits
    ops = set(circuit.count_ops())
    assert ops <= set(AerSimulator(method=method).operation_names) | {"barrier"}
    assert {"unitary", "diagonal"} <= ops and "opaque_fermionic" not in ops
    if method == "matrix_product_state":
        assert sum(sampler.run([circuit], shots=16, seed=1)[0].values()) == 16
