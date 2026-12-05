#!/usr/bin/env python3
"""Deterministic pure-Python generator for synthetic Z -> mu+ mu- benchmark events."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path


def generate_events(n_signal: int = 320, n_bkg: int = 80, seed: int = 42) -> dict:
    """Generate deterministic synthetic dimuon events with Breit-Wigner peak + flat sidebands."""
    rng = random.Random(seed)
    events: list[dict] = []

    def _make_pair(idx: int, target_mass: float, is_signal: bool) -> dict:
        # Construct back-to-back muons with eta1 == eta2 == 0 and dphi == pi -> m = 2 * pt
        eta1 = round(rng.uniform(-2.1, 2.1), 4)
        eta2 = eta1 if is_signal else round(rng.uniform(-2.3, 2.3), 4)
        phi1 = round(rng.uniform(-math.pi, math.pi), 4)
        dphi = math.pi
        phi2 = round(((phi1 + dphi + math.pi) % (2 * math.pi)) - math.pi, 4)

        denom = max(0.2, math.cosh(eta1 - eta2) - math.cos(phi1 - phi2))
        pt = target_mass / math.sqrt(2.0 * denom)
        # Keep 10% below pT cut or same-sign for realistic cutflow drop-off
        if idx % 17 == 0:
            pt = 19.5
        q1 = 1 if idx % 2 == 0 else -1
        q2 = q1 if idx % 23 == 0 else -q1
        sf = 0.992 * 0.993 if pt > 25.0 else 1.0
        return {
            "event_id": idx + 1,
            "mu1_pt": round(pt, 4),
            "mu1_eta": eta1,
            "mu1_phi": phi1,
            "mu1_charge": q1,
            "mu2_pt": round(pt, 4),
            "mu2_eta": eta2,
            "mu2_phi": phi2,
            "mu2_charge": q2,
            "sf_weight": round(sf, 6),
            "is_signal": is_signal,
        }

    for i in range(n_signal):
        # Breit-Wigner-like sample around 91.19 GeV
        u = rng.uniform(-0.42, 0.42)
        mass = 91.1876 + (2.4955 / 2.0) * math.tan(math.pi * u)
        mass = max(72.0, min(110.0, mass))
        events.append(_make_pair(i, mass, True))

    for j in range(n_bkg):
        # Populate sidebands [60, 80] and [102, 120] as well as continuum
        mass = rng.choice(
            [
                rng.uniform(61.0, 79.0),
                rng.uniform(103.0, 119.0),
                rng.uniform(62.0, 118.0),
            ]
        )
        events.append(_make_pair(n_signal + j, mass, False))

    return {
        "tree": "Events",
        "metadata": {"lumi_pb": 1.0, "sqrt_s_tev": 13.0, "seed": seed},
        "events": events,
    }


def main() -> None:
    out_path = Path(__file__).resolve().parent / "events.json"
    payload = generate_events()
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(payload['events'])} benchmark events to {out_path}")


if __name__ == "__main__":
    main()
