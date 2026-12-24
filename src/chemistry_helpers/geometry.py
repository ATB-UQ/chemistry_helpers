"""Pure-numpy rigid-body superposition (Kabsch), the one shared implementation.

Convention (read before swapping a local copy for this): **column vectors**. ``R`` is
applied as ``R @ x`` to a single point ``x`` (shape (3,)); for an (n, 3) array of points
that is ``points @ R.T``. A proper rotation only (det +1): the reflection correction
(sign of ``det(V U^T)`` on the smallest singular direction) means a mirror image never
superposes, so an enantiomer does not score a small RMSD.

``superpose(p, q)`` returns ``(R, centroid_p, centroid_q)`` such that
``R @ (x - centroid_p) + centroid_q`` moves a point of the ``p`` frame into the ``q`` frame.
A row-vector caller (``p_centred @ M``) uses ``M = R.T``.

Degenerate input: collinear points leave the rotation about the line free, planar points
are fine, three points are fine; the RMSD is still the optimum, the rotation is then one of
the optimal ones. Empty input gives the identity and zero centroids / RMSD 0.0.

``dihedral(p0, p1, p2, p3)`` is the signed torsion angle in degrees, IUPAC sign (as RDKit,
GROMACS and the platform's scan grid count it), in (-180, 180]. Several packages keep their
own copy (core, the scan and gap services, xTB_interface, pyscf_interface, atb_parameters,
atb_convert); ``tests/test_geometry.py`` holds every installed copy to this one on the sign.
"""
import numpy as np


def _as_points(p, q):
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != q.shape:
        raise ValueError("coordinate arrays must have the same shape")
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("coordinates must have shape (n, 3)")
    return p, q


def superpose(p, q):
    """``(R, centroid_p, centroid_q)``: the proper rotation (column-vector convention)
    that best superposes ``p`` onto ``q`` (same atom order) after centring both."""
    p, q = _as_points(p, q)
    if len(p) == 0:
        return np.eye(3), np.zeros(3), np.zeros(3)
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    u, _s, vt = np.linalg.svd((p - pc).T @ (q - qc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    return vt.T @ np.diag([1.0, 1.0, d]) @ u.T, pc, qc


def kabsch_rotation(p, q):
    """The 3x3 proper rotation ``R`` with ``R @ (p_i - mean p) ~= q_i - mean q``."""
    return superpose(p, q)[0]


def kabsch_rmsd(p, q):
    """RMSD of ``p`` onto ``q`` (same atom order) after optimal translation and proper
    rotation, in the input unit. 0.0 for empty input."""
    p, q = _as_points(p, q)
    if len(p) == 0:
        return 0.0
    rotation, pc, qc = superpose(p, q)
    diff = (p - pc) @ rotation.T - (q - qc)
    return float(np.sqrt((diff * diff).sum() / len(p)))


def dihedral(p0, p1, p2, p3):
    """Signed dihedral p0-p1-p2-p3 in degrees, in (-180, 180], IUPAC sign: positive when,
    looking from p1 along p1->p2, the p0 bond turns clockwise onto the p2-p3 bond.
    Raises ``ValueError`` when p1 and p2 coincide. Units of the points do not matter.

    The sign has been wrong once in a copy (dihedral_gap_service ``molgraph.dihedral_angle``
    returned its negation until 2026-09-05 and read the wrong point of a scan profile)."""
    p0, p1, p2, p3 = (np.asarray(p, dtype=float) for p in (p0, p1, p2, p3))
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    length = np.linalg.norm(b1)
    if length == 0.0:
        raise ValueError("dihedral is undefined: the two central points coincide")
    b1 = b1 / length
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    angle = float(np.degrees(np.arctan2(float(np.dot(np.cross(b1, v), w)), float(np.dot(v, w)))))
    return 180.0 if angle == -180.0 else angle
