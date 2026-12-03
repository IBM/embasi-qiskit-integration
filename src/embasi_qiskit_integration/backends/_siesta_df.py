# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Density-fitted ERIs in SIESTA-QCOMP's Gaussian fit basis.

QCOMP's ``qcomp_setup_hfx`` reserves ``maxnhg**2`` ERI slots on every rank
before it screens anything, which is ~1.9 TB for a 40-atom Cu cluster in DZP.
Its stored integrals are 4-centre Coulomb integrals in the ``sphi`` basis, the
spherical Gaussian fit of each NAO written to ``ORB.GAUSS.*`` by nao2gto at
species setup (9 significant digits).  ``QComp.Workflow NOHF`` writes the fits
without ever reaching ``qcomp_setup_hfx``.  This provider rebuilds ``sphi`` as contracted Cartesian shells in
PySCF and serves :class:`~._siesta_qcomp.SiestaEriProvider`'s interface (``jk``
and the active-space transforms) from a 3-index fit ``(pq|rs) ~ sum_L B_pq^L
B_rs^L``.  The 3-index tensor scales as ``n_aux * n_ao**2``, not ``n_ao**4``.

Each SIESTA shell (``2l+1`` AOs) maps to one contracted Cartesian PySCF shell
through a fixed matrix ``T``, so ``sphi = cart @ T`` exactly; the only
approximation is the fit, set by the auxiliary basis.  On random densities the
fit error is ~1e-4 relative, as for any Coulomb-metric DF; it is not bit-exact
against QCOMP's stored integrals.  The 3-index tensor stays in memory below
``PYSCF_MAX_MEMORY`` (MB) and otherwise goes to ``PYSCF_TMPDIR``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

ORB_GAUSS_GLOB = "ORB.GAUSS.*"


@dataclass(frozen=True)
class GaussianShell:
    """One NAO shell's Gaussian fit, as nao2gto writes it to ``ORB.GAUSS.*``."""

    element: str
    n: int
    l: int  # noqa: E741 - the angular-momentum quantum number
    zeta: int
    exponents: tuple[float, ...]
    coefficients: tuple[float, ...]


def read_orb_gauss(directory: str | Path) -> list[GaussianShell]:
    """Parse every ``ORB.GAUSS.*`` file in ``directory``.

    The second line names ``label n l zeta n_gaussians``; the exponent and
    coefficient pairs start on the fourth.
    """
    shells = []
    for path in sorted(Path(directory).glob(ORB_GAUSS_GLOB)):
        lines = path.read_text(errors="replace").splitlines()
        try:
            head = lines[1].replace("#", " ").split()
            label, n, ell, zeta, n_gauss = head[0], *(int(x) for x in head[1:5])
            pairs = [line.replace("#", " ").split()[:2] for line in lines[3 : 3 + n_gauss]]
            exponents = tuple(float(p[0]) for p in pairs)
            coefficients = tuple(float(p[1]) for p in pairs)
        except (IndexError, ValueError) as exc:
            raise ValueError(f"{path} is not an ORB.GAUSS file") from exc
        if len(exponents) != n_gauss or n_gauss == 0:
            raise ValueError(f"{path}: expected {n_gauss} Gaussians, read {len(exponents)}")
        shells.append(GaussianShell(label.split(".", 1)[0], n, ell, zeta, exponents, coefficients))
    if not shells:
        raise RuntimeError(f"no {ORB_GAUSS_GLOB} files under {directory}")
    return shells


def _cartesians(ell: int) -> list[tuple[int, int, int]]:
    """Cartesian components in PySCF's (and QCOMP's) order."""
    return [(lx, ly, ell - lx - ly) for lx in range(ell, -1, -1) for ly in range(ell - lx, -1, -1)]


def _dfac(n: int) -> float:
    return float(math.prod(range(n, 0, -2))) if n > 0 else 1.0


def _binom(n: int, k: int) -> int:
    return math.comb(n, k) if 0 <= k <= n else 0


def c2s_matrix(ell: int) -> np.ndarray:
    """QCOMP's Schlegel-Frisch Cartesian-to-spherical matrix, ``(2l+1, n_cart)``."""
    if ell > 2:
        raise NotImplementedError(f"QCOMP's fit basis reaches l=2; got l={ell}")
    fac = math.factorial
    out = np.zeros((2 * ell + 1, (ell + 1) * (ell + 2) // 2))
    for ic, (lx, ly, lz) in enumerate(_cartesians(ell)):
        for m in range(-ell, ell + 1):
            ma = abs(m)
            j = lx + ly - ma
            if j < 0 or j % 2:
                continue
            j //= 2
            s1 = 0.0
            for i in range((ell - ma) // 2 + 1):
                s2 = 0.0
                for k in range(j + 1):
                    if (m < 0 and abs(ma - lx) % 2 == 1) or (m > 0 and abs(ma - lx) % 2 == 0):
                        sign = (-1.0) ** ((ma - lx + 2 * k) // 2) * math.sqrt(2.0)
                    elif m == 0 and lx % 2 == 0:
                        sign = (-1.0) ** (k - lx // 2)
                    else:
                        sign = 0.0
                    s2 += _binom(j, k) * _binom(ma, lx - 2 * k) * sign
                s1 += (
                    _binom(ell, i)
                    * _binom(i, j)
                    * (-1.0) ** i
                    * fac(2 * ell - 2 * i)
                    / fac(ell - ma - 2 * i)
                    * s2
                )
            norm = math.sqrt(
                fac(2 * lx)
                * fac(2 * ly)
                * fac(2 * lz)
                * fac(ell)
                * fac(ell - ma)
                / (fac(lx) * fac(ly) * fac(lz) * fac(2 * ell) * fac(ell + ma))
            )
            out[ell + m, ic] = norm * s1 / (2.0**ell * fac(ell)) * (-1.0) ** ma
    return out


def _shell_norms(shell: GaussianShell) -> np.ndarray:
    """nao2gto's per-Cartesian ``norm_cphi``, making each Cartesian contraction unit-norm."""
    z, c, ell = np.asarray(shell.exponents), np.asarray(shell.coefficients), shell.l
    radial = (
        0.5**ell
        * math.pi**1.5
        * float(np.sum(np.outer(c, c) / (z[:, None] + z[None, :]) ** (ell + 1.5)))
    )
    return np.array(
        [
            1.0 / math.sqrt(_dfac(2 * lx - 1) * _dfac(2 * ly - 1) * _dfac(2 * lz - 1) * radial)
            for lx, ly, lz in _cartesians(ell)
        ]
    )


def _match_shell(shells: Sequence[GaussianShell], element, n, ell, zeta) -> GaussianShell:
    """The one fit for ``(element, n, l, zeta)``."""
    hits = [s for s in shells if (s.element, s.n, s.l, s.zeta) == (element, n, ell, zeta)]
    if len(hits) != 1:
        raise RuntimeError(
            f"{len(hits)} ORB.GAUSS fits match {element} n={n} l={ell} zeta={zeta}; "
            "the fit files do not describe this basis"
        )
    return hits[0]


def _auxbasis(mol: Any, spec: Any) -> Any:
    from pyscf import df

    if spec is None:
        return df.make_auxbasis(mol)
    if isinstance(spec, str) and spec.lower().startswith("etb:"):
        return df.aug_etb(mol, beta=float(spec[4:]))
    return spec


class SiestaDFEriProvider:
    """Density-fitted ``(pq|rs)`` in QCOMP's ``sphi`` basis, built lazily.

    Args:
        atoms: the ASE system (positions in Angstrom); Gamma-point molecule.
        gauss_dir: directory with the species' ``ORB.GAUSS.*`` files.
        orbitals: SIESTA's AO table (``.ORB_INDX`` rows with ``atom``, ``species``,
            ``n``, ``l``, ``m``, ``zeta``, ``polarisation``), or a callable that reads
            it on first use.
        n_ao: expected number of AOs; checked against ``orbitals``.
        auxbasis: ``None`` (PySCF's even-tempered default, beta=2), ``"etb:<beta>"``
            for a denser even-tempered set, or any PySCF auxiliary basis.
    """

    def __init__(
        self,
        atoms: Any,
        *,
        gauss_dir: str | Path,
        orbitals: Sequence[Any] | Callable[[], Sequence[Any]],
        n_ao: int | None = None,
        auxbasis: Any = None,
    ):
        self.atoms = atoms
        self.gauss_dir = Path(gauss_dir)
        self._orbitals = orbitals
        self.n_ao = None if n_ao is None else int(n_ao)
        self.auxbasis = auxbasis
        self._df: Any = None
        self._t: np.ndarray | None = None

    def _ao_shells(self) -> list[tuple[int, str, tuple, list[int]]]:
        """Group SIESTA's AOs into shells: ``(atom, element, key, [m...])`` in AO order."""
        orbitals = self._orbitals() if callable(self._orbitals) else self._orbitals
        if self.n_ao is not None and len(orbitals) != self.n_ao:
            raise RuntimeError(f"the AO table has {len(orbitals)} rows, expected {self.n_ao}")
        self.n_ao = len(orbitals)
        groups: list[tuple[int, str, tuple, list[int]]] = []
        for o in orbitals:
            key = (o.species, o.n, o.l, o.zeta, bool(o.polarisation))
            if groups and groups[-1][0] == o.atom and groups[-1][2] == key:
                groups[-1][3].append(int(o.m))
            else:
                groups.append((int(o.atom), o.species.split(".", 1)[0], key, [int(o.m)]))
        for atom, _el, key, ms in groups:
            if sorted(ms) != list(range(-key[2], key[2] + 1)):
                raise RuntimeError(f"atom {atom} shell {key} has m values {ms}")
        return groups

    def _build(self) -> None:
        if self._df is not None:
            return
        from ase import units
        from pyscf import df, gto

        fits = read_orb_gauss(self.gauss_dir)
        groups = self._ao_shells()
        per_atom: dict[int, list[tuple[str, tuple, list[int], GaussianShell]]] = {}
        for atom, element, key, ms in groups:
            fit = _match_shell(fits, element, key[1], key[2], key[3])
            per_atom.setdefault(atom, []).append((key[0], key, ms, fit))
        if sorted(per_atom) != list(range(len(self.atoms))):
            raise RuntimeError("the AO table does not cover every atom exactly once")

        # One PySCF label per SIESTA species; atoms of a species share one shell list.
        labels: dict[str, str] = {}
        basis: dict[str, list] = {}
        mol_atoms = []
        for ia in range(len(self.atoms)):
            entries = per_atom[ia]
            species = entries[0][0]
            symbol = self.atoms.get_chemical_symbols()[ia]
            label = labels.setdefault(species, f"{symbol}{len(labels) + 1}")
            shell_list = [
                [
                    fit.l,
                    *(
                        [z, c / gto.gto_norm(fit.l, z)]
                        for z, c in zip(fit.exponents, fit.coefficients)
                    ),
                ]
                for _sp, _key, _ms, fit in entries
            ]
            if basis.setdefault(label, shell_list) != shell_list:
                raise RuntimeError(f"species {species} has different shells on different atoms")
            mol_atoms.append((label, tuple(self.atoms.positions[ia] / units.Bohr)))
        mol = gto.M(
            atom=mol_atoms,
            basis=basis,
            unit="Bohr",
            cart=True,
            spin=int(sum(self.atoms.get_atomic_numbers())) % 2,
            verbose=0,
        )

        # sphi_m = sum_c norm_c c2s[m, c] sum_p c_p g_pc, while PySCF's Cartesian AO
        # is K * sum_p c_p g_pc for every component; K follows from the x^l overlap.
        ao_loc = mol.ao_loc_nr()
        ovlp = mol.intor("int1e_ovlp")
        t = np.zeros((mol.nao, self.n_ao))
        col = ish = 0
        for ia in range(len(self.atoms)):
            entries = per_atom[ia]
            cols = col + np.cumsum([0] + [len(e[2]) for e in entries])
            # PySCF stably sorts an atom's shells by l; SIESTA's columns keep their order.
            by_l = sorted(range(len(entries)), key=lambda i: entries[i][3].l)
            for rank, i in enumerate(by_l):
                _sp, _key, ms, fit = entries[i]
                b = ish + rank
                if mol.bas_atom(b) != ia or mol.bas_angular(b) != fit.l:
                    raise RuntimeError(f"PySCF shell {b} is not atom {ia}'s l={fit.l} shell")
                off = ao_loc[b]
                norms = _shell_norms(fit)
                k = math.sqrt(ovlp[off, off]) * norms[0]
                c2s = c2s_matrix(fit.l)
                for j, m in enumerate(ms):
                    t[off : ao_loc[b + 1], cols[i] + j] = norms * c2s[m + fit.l] / k
            ish += len(entries)
            col = int(cols[-1])
        if ish != mol.nbas or col != self.n_ao:
            raise RuntimeError(f"mapped {col} AOs on {ish} shells; PySCF has {mol.nbas}")
        unit = np.sum(t * (ovlp @ t), axis=0)
        if not np.allclose(unit, 1.0, atol=1e-8):
            raise RuntimeError("rebuilt ORB.GAUSS functions are not unit-normalised")

        with_df = df.DF(mol, auxbasis=_auxbasis(mol, self.auxbasis))
        with_df.build()
        self._t, self._df = t, with_df

    def jk(self, dm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``J[p,q] = sum (pq|rs) dm[r,s]`` and ``K[p,q] = sum (pr|qs) dm[r,s]``."""
        self._build()
        dm = np.asarray(dm, dtype=float)
        if dm.shape != (self.n_ao, self.n_ao):
            raise ValueError(f"density is {dm.shape}, expected {(self.n_ao, self.n_ao)}")
        t = self._t
        hermi = 1 if np.allclose(dm, dm.T, rtol=0.0, atol=1e-12) else 0
        vj, vk = self._df.get_jk(t @ dm @ t.T, hermi=hermi)
        return t.T @ vj @ t, t.T @ vk @ t

    def eri_mo_block(self, mo_a, mo_b, mo_c, mo_d) -> np.ndarray:
        """Chemists' ``(p_a q_b | r_c s_d)`` for four independent orbital blocks."""
        self._build()
        blocks = [np.asarray(c, dtype=float) for c in (mo_a, mo_b, mo_c, mo_d)]
        for block in blocks:
            if block.ndim != 2 or block.shape[0] != self.n_ao:
                raise ValueError(f"orbital blocks need {self.n_ao} rows; got {block.shape}")
        out = self._df.ao2mo(tuple(self._t @ c for c in blocks), compact=False)
        return np.ascontiguousarray(out.reshape([c.shape[1] for c in blocks]))

    def eri_mo(self, mo_coeff: np.ndarray) -> np.ndarray:
        return self.eri_mo_block(mo_coeff, mo_coeff, mo_coeff, mo_coeff)

    def eri_mo_mixed(self, mo_a: np.ndarray, mo_b: np.ndarray) -> np.ndarray:
        return self.eri_mo_block(mo_a, mo_a, mo_b, mo_b)
