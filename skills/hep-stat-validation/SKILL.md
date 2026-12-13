---
name: hep-stat-validation
description: Standard statistical checks (cutflow sanity, closure tests, pre-fit/post-fit pulls, nuisance parameter impacts, signal injection) independent of the specific fitting tool.
---

# HEP Statistical Validation Skill

Use this skill during `event_selection` and `stat_fit` phases to verify statistical health before submitting deliverables to Tier-1/Tier-2 gates.

## Required Checks
1. **Cutflow Sanity:** Sequential cutflow counts must be strictly non-increasing (`N_i >= N_{i+1}`) and non-negative.
2. **Closure Test:** Asimov/MC closure pull `|pull| = |(N_fit - N_true) / sigma| < 2.0`.
3. **Pre-fit / Post-fit Nuisance Pulls:** Every nuisance parameter pull `|theta_hat - theta_0| / sigma_0 < 2.0` unless justified by data constraints.
4. **Nuisance Parameter Impacts:** Rank top systematic impacts and confirm no single unconstrained nuisance dominates unexpectedly.
5. **Signal Injection Linearity:** Injected vs recovered signal slope within `[0.90, 1.10]`.

## Helper Script
Run `python skills/hep-stat-validation/scripts/run_stat_checks.py <stat_validation.json>` to evaluate all checks and exit non-zero on failure.

## Long-Running Fits & Toys
For toy throws or scans that may exceed `HEP_MAX_COMMAND_SECONDS`, launch them via `hep-run --detach --collect "Summarize toys and update deliverables" <cmd...>` and end the turn; the orchestrator polls `JOB_HANDLE.yaml` deterministically (`awaiting_job`) and invokes a collect turn upon completion.
