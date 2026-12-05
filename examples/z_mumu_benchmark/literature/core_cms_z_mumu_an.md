---
tier: core
title: CMS Z -> mu+ mu- Inclusive Fiducial Cross Section Analysis Note (Benchmark)
---
# CMS Z -> mu+ mu- Inclusive Fiducial Cross Section Analysis Note

## 1. Dataset & Trigger Overview
This pinned Core Reference defines the baseline fiducial selection and systematic uncertainties for $pp \to Z/\gamma^* \to \mu^+\mu^-$ at $\sqrt{s} = 13\text{ TeV}$.

## 2. Object Definitions & Baseline Event Selection
- Leading and subleading muons must satisfy $p_T > 25.0\text{ GeV}$ and $|\eta| < 2.4$.
- Dimuon pair must have opposite electric charge ($q_1 \cdot q_2 = -1$).
- Fiducial invariant mass window: $60.0 \le m_{\mu\mu} \le 120.0\text{ GeV}$ (full sidebands required for background subtraction).

| Cut Stage | Requirement | Cumulative Efficiency |
| --- | --- | --- |
| Total Events | Pre-selected dimuon skim | 1.00 |
| Muon Kinematics | $p_T > 25.0$ GeV, $|\eta| < 2.4$ | 0.84 |
| Opposite Sign | $q_1 \cdot q_2 = -1$ | 0.81 |
| Mass Window | $60.0 \le m_{\mu\mu} \le 120.0$ GeV | 0.78 |

## 3. Signal Extraction
Perform a binned profile likelihood fit to $m_{\mu\mu}$ over $[60.0, 120.0]\text{ GeV}$ with $2\text{ GeV}$ bins around the $Z$ pole.

## 4. Systematic Uncertainties

| Source | Type | Magnitude |
| --- | --- | --- |
| Muon ID & Isolation SF | Normalization | 1.5% |
| Integrated Luminosity | Normalization | 1.6% |
| Muon Momentum Scale | Shape | 0.3% |
