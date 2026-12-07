# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Thin ``mpi4py`` helpers that degrade to single-process behaviour.

``mpi4py`` resolves its MPI runtime on import and raises
``RuntimeError("cannot load MPI library")`` when the package is installed but no
``libmpi`` is present -- an environment without a system MPI, which is
single-process by definition -- so every helper catches more than ``ImportError``.
"""

from __future__ import annotations

from typing import Any, TypeVar

T = TypeVar("T")


def _comm() -> Any | None:
    try:
        from mpi4py import MPI
    except (ImportError, RuntimeError, OSError):
        return None
    return MPI.COMM_WORLD


def rank_size() -> tuple[int, int]:
    """(rank, size) under MPI; (0, 1) when MPI is unusable (single process)."""
    comm = _comm()
    if comm is None:
        return 0, 1
    return comm.Get_rank(), comm.Get_size()


def broadcast(obj: T) -> T:
    """Broadcast ``obj`` from rank 0 to all ranks; identity when MPI is unusable."""
    comm = _comm()
    if comm is None or comm.Get_size() == 1:
        return obj
    return comm.bcast(obj, root=0)
