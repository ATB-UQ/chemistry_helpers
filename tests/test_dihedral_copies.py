"""``chemistry_helpers.geometry.dihedral`` and the sign of every installed library copy.

The copies stay (two formulas, last-ulp differences; the scan's labels grid points), but the
sign has drifted once: ``dihedral_gap_service.molgraph.dihedral_angle`` returned the negation
until 2026-09-05 and read the wrong profile point (14.7 against 21.2 kJ/mol). Each copy is
called on a +60 and a -120 degree geometry (and +15, -179.5) and must give the same angle as
this package's ``dihedral`` (review 2026-12, duplication A4c). A copy whose package is not
installed is skipped; one that is installed but fails to import fails.
"""
import importlib
import importlib.util
import math

import numpy as np
import pytest

from chemistry_helpers.geometry import dihedral

ANGLES = (60.0, -120.0, 15.0, -179.5)


def geometry(phi):
    """Four points whose IUPAC dihedral is ``phi`` degrees (central bond along x)."""
    p1 = np.array([0.0, 0.0, 0.0])
    p2 = np.array([1.5, 0.0, 0.0])
    p0 = p1 + np.array([-0.5, 1.0, 0.0])
    p3 = p2 + np.array([0.5, math.cos(math.radians(phi)), math.sin(math.radians(phi))])
    return np.array([p0, p1, p2, p3]) + np.array([0.3, -1.2, 2.1])   # off the origin


@pytest.mark.parametrize("phi", ANGLES)
def test_dihedral_is_the_constructed_angle(phi):
    assert dihedral(*geometry(phi)) == pytest.approx(phi, abs=1e-9)


def test_dihedral_range_and_degenerate_bond():
    assert dihedral(*geometry(180.0)) == pytest.approx(180.0, abs=1e-9)
    assert -180.0 < dihedral(*geometry(-180.0)) <= 180.0
    p = geometry(60.0)
    with pytest.raises(ValueError):
        dihedral(p[0], p[1], p[1], p[3])


@pytest.mark.parametrize("phi", ANGLES)
def test_dihedral_sign_is_rdkit_s(phi):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import rdMolTransforms
    from rdkit.Geometry import Point3D

    mol = Chem.RWMol()
    for _ in range(4):
        mol.AddAtom(Chem.Atom(6))
    conformer = Chem.Conformer(4)
    for i, point in enumerate(geometry(phi)):
        conformer.SetAtomPosition(i, Point3D(*map(float, point)))
    mol.AddConformer(conformer)
    assert rdMolTransforms.GetDihedralDeg(mol.GetConformer(), 0, 1, 2, 3) == pytest.approx(phi, abs=1e-9)


def _deg(radians):
    return math.degrees(radians)


#: (module, function, adapter(function, 4x3 points) -> degrees). 1-indexed callers take the
#: points as a coordinate list.
COPIES = [
    ("core.atb.helpers.dihedrals", "dihedral_angle", lambda f, p: f(*p)),
    ("dihedral_scan_service.geometry", "dihedral_angle", lambda f, p: f(list(p), 1, 2, 3, 4)),
    ("dihedral_gap_service.molgraph", "dihedral_angle", lambda f, p: f(list(p), 1, 2, 3, 4)),
    ("xTB_interface.constraints", "dihedral_angle", lambda f, p: f(list(p), 1, 2, 3, 4)),
    ("pyscf_interface.constraints", "dihedral_angle", lambda f, p: f(list(p), 1, 2, 3, 4)),
    ("atb_parameters.topology.energy", "dihedral", lambda f, p: _deg(f(*[tuple(x) for x in p]))),
    ("atb_convert.amber", "_dihedral", lambda f, p: _deg(f(np.asarray(p), 0, 1, 2, 3))),
    ("atb_convert.projection", "dihedral", lambda f, p: f([tuple(x) for x in p], 0, 1, 2, 3)),
    ("atb_bonded_motifs.formal_charge", "dihedral_angle", lambda f, p: f(*p)),
    ("gromacs_pipeline.structure", "dihedral", lambda f, p: f(*[tuple(x) for x in p])),
]


@pytest.mark.parametrize("module, name, call", COPIES, ids=[c[0] for c in COPIES])
@pytest.mark.parametrize("phi", ANGLES)
def test_installed_copy_has_the_same_sign(module, name, call, phi):
    if importlib.util.find_spec(module.split(".")[0]) is None:
        pytest.skip("{0} is not installed".format(module.split(".")[0]))
    function = getattr(importlib.import_module(module), name)
    points = geometry(phi)
    assert call(function, points) == pytest.approx(dihedral(*points), abs=1e-9)
