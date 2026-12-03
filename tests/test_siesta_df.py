# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Density-fitted ERIs in QCOMP's ``sphi`` basis against an independent rebuild.

The reference is ``tests/_qcomp_basis.py``: one PySCF shell per primitive with
QCOMP's own weights, validated against real QCOMP ERIs in the opt-in tests.  The
provider instead uses contracted Cartesian shells, so agreement of the overlap and
the exact 4-centre integrals checks the basis map; the DF tests then bound the fit.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pyscf")

from _qcomp_basis import Shell, c2s_matrix as ref_c2s, sphi_projection  # noqa: E402
from ase import Atoms  # noqa: E402

from embasi_qiskit_integration.backends._siesta_df import (  # noqa: E402
    SiestaDFEriProvider,
    c2s_matrix,
    read_orb_gauss,
)
from embasi_qiskit_integration.backends import siesta as S  # noqa: E402

# (species, n, l, zeta, polarisation, exponents, coefficients) in SIESTA's AO order.
# O carries a semicore-like 1s before its 2s, which a sort by (l, zeta) would swap.
SPECIES = {
    "O": [
        ("O.1", 1, 0, 1, False, [9.0, 2.1], [0.4, 0.7]),
        ("O.1", 2, 0, 1, False, [1.1, 0.4], [0.5, 0.6]),
        ("O.1", 2, 0, 2, False, [0.9], [1.0]),
        ("O.1", 2, 1, 1, False, [1.5, 0.5], [0.6, 0.5]),
        ("O.1", 2, 1, 2, False, [0.7], [1.0]),
        ("O.1", 3, 2, 1, True, [1.2, 0.6], [0.7, 0.4]),
    ],
    "H": [
        ("H.2", 1, 0, 1, False, [1.3, 0.3], [0.5, 0.6]),
        ("H.2", 1, 0, 2, False, [0.5], [1.0]),
        ("H.2", 2, 1, 1, True, [0.8], [1.0]),
    ],
}


# SIESTA need not list a species' shells l-major; PySCF always sorts them by l.
NOT_L_MAJOR = {
    "O": [SPECIES["O"][i] for i in (0, 3, 1, 5, 2, 4)],
    "H": [SPECIES["H"][i] for i in (0, 2, 1)],
}


def _write_fits(directory: Path, species: dict) -> None:
    for k, (label, n, ell, zeta, _pol, exps, coefs) in enumerate(
        shell for shells in species.values() for shell in shells
    ):
        lines = ["# label n l zeta ng", f"# {label} {n} {ell} {zeta} {len(exps)}", "# exp coef"]
        lines += [f"  {e:.16E}  {c:.16E}" for e, c in zip(exps, coefs, strict=True)]
        (directory / f"ORB.GAUSS.{k}.{label}").write_text("\n".join(lines) + "\n")


@pytest.fixture(scope="module", params=["l-major", "not-l-major"])
def system(request, tmp_path_factory):
    species = NOT_L_MAJOR if request.param == "not-l-major" else SPECIES
    root = tmp_path_factory.mktemp("orbgauss")
    _write_fits(root, species)
    atoms = Atoms("OH2", positions=[(0, 0, 0.12), (0, 0.76, -0.47), (0, -0.76, -0.47)])

    def table(spec):
        return [
            SimpleNamespace(atom=ia, species=label, n=n, l=ell, m=m, zeta=zeta, polarisation=pol)
            for ia, symbol in enumerate(atoms.get_chemical_symbols())
            for label, n, ell, zeta, pol, _e, _c in spec[symbol]
            for m in range(-ell, ell + 1)
        ]

    orbitals = table(species)
    # The helper hands PySCF shells in list order and so needs them l-major; build it
    # on SPECIES and permute its AOs into this table's order.
    shells = {
        symbol: [Shell(symbol, n, ell, zeta, e, c) for _lab, n, ell, zeta, _p, e, c in spec]
        for symbol, spec in SPECIES.items()
    }
    position = {tuple(vars(o).values()): i for i, o in enumerate(table(SPECIES))}
    order = [position[tuple(vars(o).values())] for o in orbitals]
    mol, weights = sphi_projection(atoms, shells)
    weights = weights[:, order]
    eri = np.einsum(
        "abcd,ap,bq,cr,ds->pqrs", mol.intor("int2e_cart"), *[weights] * 4, optimize=True
    )
    ref = SimpleNamespace(ovlp=weights.T @ mol.intor("int1e_ovlp") @ weights, eri=eri)
    provider = SiestaDFEriProvider(
        atoms, gauss_dir=root, orbitals=orbitals, n_ao=len(orbitals), auxbasis="etb:1.3"
    )
    return SimpleNamespace(root=root, atoms=atoms, orbitals=orbitals, ref=ref, df=provider)


@pytest.mark.parametrize("ell", [0, 1, 2])
def test_c2s_matches_reference(ell):
    np.testing.assert_array_equal(c2s_matrix(ell), ref_c2s(ell)[1])


def test_rebuilt_basis_is_the_reference_basis(system):
    """Overlap and exact 4-centre ERIs agree to round-off: only DF approximates."""
    system.df._build()
    mol, t = system.df._df.mol, system.df._t
    np.testing.assert_allclose(t.T @ mol.intor("int1e_ovlp") @ t, system.ref.ovlp, atol=1e-12)
    exact = np.einsum("abcd,ap,bq,cr,ds->pqrs", mol.intor("int2e_cart"), *[t] * 4, optimize=True)
    # libcint screens primitive pairs at mol.precision, so ~1e-10 is round-off here.
    np.testing.assert_allclose(exact, system.ref.eri, rtol=0, atol=1e-9)


def _jk_ref(eri, dm):
    return np.einsum("pqrs,rs->pq", eri, dm), np.einsum("prqs,rs->pq", eri, dm)


@pytest.mark.parametrize("symmetric", [True, False])
def test_df_jk_matches_exact(system, symmetric):
    rng = np.random.default_rng(1)
    n = system.df.n_ao
    dm = rng.normal(size=(n, n))
    dm = dm + dm.T if symmetric else dm
    for got, want in zip(system.df.jk(dm), _jk_ref(system.ref.eri, dm), strict=True):
        assert np.abs(got - want).max() < 1e-3 * np.abs(want).max()


@pytest.mark.parametrize("widths", [(3, 3, 3, 3), (2, 5, 4, 1)])
def test_df_block_transform_matches_exact(system, widths):
    rng = np.random.default_rng(2)
    blocks = [rng.normal(size=(system.df.n_ao, w)) for w in widths]
    want = np.einsum("pqrs,pi,qj,rk,sl->ijkl", system.ref.eri, *blocks, optimize=True)
    got = system.df.eri_mo_block(*blocks)
    assert got.shape == widths
    assert np.abs(got - want).max() < 1e-3 * np.abs(want).max()
    if widths[0] == widths[1] == widths[2] == widths[3]:
        np.testing.assert_allclose(
            system.df.eri_mo(blocks[0]), system.df.eri_mo_block(*[blocks[0]] * 4)
        )


def test_read_orb_gauss_keeps_n_and_element(system):
    fits = read_orb_gauss(system.root)
    assert {(f.element, f.n, f.l, f.zeta) for f in fits} >= {("O", 1, 0, 1), ("O", 2, 0, 1)}


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda orbs: [o for o in orbs if not (o.atom == 0 and o.l == 2 and o.m == 0)], "m values"),
        (
            lambda orbs: [
                SimpleNamespace(**{**vars(o), "zeta": 3}) if (o.l, o.zeta) == (1, 2) else o
                for o in orbs
            ],
            "fits match",
        ),
    ],
)
def test_mismatched_ao_table_is_refused(system, change, match):
    provider = SiestaDFEriProvider(
        system.atoms, gauss_dir=system.root, orbitals=change(system.orbitals)
    )
    with pytest.raises(RuntimeError, match=match):
        provider.jk(np.zeros((1, 1)))


def test_gaussian_fit_calculator_skips_qcomp_eris(monkeypatch, tmp_path):
    for element in ("H", "O"):
        (tmp_path / f"{element}.psml").write_text("")
    monkeypatch.setenv("SIESTA_PP_PATH", str(tmp_path))
    cfg = SimpleNamespace(siesta_basis="DZP", siesta_mesh_cutoff=200.0)
    calc = S.siesta_calculator(cfg, xc="PBE", require_asi=True, gaussian_fit=True)
    fdf = calc.parameters["fdf_arguments"]
    assert (fdf["QComp.Workflow"], fdf["QComp.Protocol"]) == ("NOHF", "FILE")
    assert not any(key.startswith("HFX.") for key in fdf)
    with pytest.raises(ValueError, match="alternative"):
        S.siesta_calculator(cfg, xc="PBE", require_asi=True, gaussian_fit=True, qcomp_eris=True)
