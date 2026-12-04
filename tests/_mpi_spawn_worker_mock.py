# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Driver run under ``mpirun`` by ``test_mpi.py``: a torch-sci worker must not
inherit the MPI launch environment.

Both torch-sci parallelism modes (``devices=`` and self-spawned
``distributed=``) create ``multiprocessing`` "spawn" workers that re-import
torch-sci's adapter, which imports qiskit-addon-sqd's process detection.  A
worker is not an MPI rank; inheriting ``OMPI_COMM_WORLD_SIZE`` etc. makes it
initialise mpi4py and hang before it is ready.  ``_hidden_addon_mpi_env`` must
cover the spawn window.
"""

from __future__ import annotations

import multiprocessing
import queue


def _child(q) -> None:
    try:
        # The import torch-sci's worker entry point performs at module level.
        import torch_sci_solver.torch_impl.qiskit_adapter  # noqa: F401
        from qiskit_addon_sqd import processes

        q.put(("ok", processes.is_mpi_execution(), processes.process_count()))
    except BaseException as exc:  # noqa: BLE001 -- report any failure to the parent
        q.put(("err", repr(exc)))


def main() -> None:
    from mpi4py import MPI

    from embasi_qiskit_integration.sqd.driver import _hidden_addon_mpi_env

    rank = MPI.COMM_WORLD.Get_rank()
    if rank != 0:
        print("RANK 1 idle", flush=True)
        return

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    # The spawn reads os.environ at Process.start(), so the context must cover it.
    with _hidden_addon_mpi_env():
        proc = ctx.Process(target=_child, args=(q,))
        proc.start()
    try:
        status = q.get(timeout=120)
    except queue.Empty:
        proc.terminate()
        proc.join(timeout=5)
        print("CHILD TIMEOUT", flush=True)
        return
    proc.join(timeout=10)
    print("CHILD", status, flush=True)


if __name__ == "__main__":
    main()
