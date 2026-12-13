---
name: data-profiling
description: Experiment-agnostic, bounded read-only profiling of HEP ntuples (ROOT via uproot or JSON) and runtime stack without reading full datasets or flooding context with raw branch dumps.
---

# Data Profiling Skill (`sub_data_profiler`)

Use this skill when writing `DATA_PROFILE.md` during Planning gather.

## Procedure
1. **Prefer Bound Read-Only Tools:** If a read-only `compute` MCP server is bound, discover tools via `list_tools` first. Otherwise run bounded read-only Python through `hep-run`:
   ```bash
   hep-run python -c "import uproot, collections; f = uproot.open('<path>'); \
   print([(k, getattr(v, 'num_entries', None)) for k, v in f.items()]); \
   t = f['Events']; g = collections.Counter(k.split('_')[0] for k in t.keys()); \
   print(g.most_common(30))"
   ```
   If you write a reusable profiling script, save it under `scripts/` in the workspace (e.g. `scripts/profile_data.py`, never `/tmp/` or outside the workspace) and run it with `hep-run python scripts/profile_data.py`.
2. **Never Read Full Datasets or Loosen Blinding Rules:** Obey the authoritative `blinding_rules` from `ANALYSIS_INPUT.yaml` given in your assignment; architect notes may only make them stricter, never looser. Inspect tree metadata (`num_entries`, branch typenames) and at most a bounded slice (`entry_stop=10000` on one file). Inspect only the explicit files/globs or declared `blinded_view` paths passed in `data_paths` (if given a bare directory, inspect at most one bounded representative file and note the ambiguity).
3. **Group Large Schemas by Prefix:** Real ntuples often have 500–2,000+ branches. Record exact tree/collection names (including `Runs` / luminosity / metadata trees), total entries, and prefix-grouped counts + types (`Muon_*`, `Jet_*`, `HLT_*`, ...). List individual branch names only for core physics objects, weights, triggers, and event IDs.
4. **Sanity & Stack Inventory:** Check candidate weight/normalization branches, `NaN`/`Inf`/sentinel anomalies and duplicate event keys on the bounded slice, and list Python + installed HEP package versions (`uproot`, `awkward`, `iminuit`, `scipy`, `numpy`, ...). If blinding is active, note explicitly that `DATA_PROFILE.md` covers visible / `blinded_view` data only.
5. **Fail Closed (Headless):** You run without a human; never ask questions or request permission. If datasets are missing, cannot be opened, commands fail, or `uproot` is absent, write `DATA_PROFILE.md` starting with `Status: BLOCKED — <reason>` and exit.
