"""Reference CMS Z -> mu+ mu- dimuon selection module."""

from __future__ import annotations

import math

MUON_PT_CUT = 25.0
MUON_ETA_CUT = 2.4
MASS_WINDOW_MIN = 60.0
MASS_WINDOW_MAX = 120.0


def dimuon_invariant_mass(
    pt1: float, eta1: float, phi1: float, pt2: float, eta2: float, phi2: float
) -> float:
    """Compute massless ultra-relativistic dimuon invariant mass in GeV."""
    arg = 2.0 * pt1 * pt2 * (math.cosh(eta1 - eta2) - math.cos(phi1 - phi2))
    return math.sqrt(max(0.0, arg))


def passes_baseline_selection(
    pt1: float,
    eta1: float,
    phi1: float,
    q1: int,
    pt2: float,
    eta2: float,
    phi2: float,
    q2: int,
) -> bool:
    """Apply baseline muon kinematics, opposite-sign charge, and [60, 120] GeV window."""
    if pt1 <= MUON_PT_CUT or pt2 <= MUON_PT_CUT:
        return False
    if abs(eta1) >= MUON_ETA_CUT or abs(eta2) >= MUON_ETA_CUT:
        return False
    if q1 * q2 != -1:
        return False
    m_ll = dimuon_invariant_mass(pt1, eta1, phi1, pt2, eta2, phi2)
    return MASS_WINDOW_MIN <= m_ll <= MASS_WINDOW_MAX
