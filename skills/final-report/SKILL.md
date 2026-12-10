---
name: final-report
description: Shape of the last message every role writes when its turn ends (status, files written, open items, claims to verify) so the orchestrator, evaluator and human reader get a complete, scannable summary.
---

# Final Report Skill

Use this skill for the **last message of every turn**, whatever the role. The orchestrator stores that message verbatim in the turn log and `DECISION_LOG.jsonl`, and the Tier-2 evaluator reads it. It is not a substitute for the files you wrote: all content others depend on goes in workspace files, and this message only reports on them.

## Format

Plain markdown, in this order, no preamble:

1. `Status: OK | PARTIAL | BLOCKED — <one line reason if not OK>`
2. **Files written:** one bullet per file, workspace-relative path, with a few words on what it holds. Write `none` if you wrote nothing.
3. **Findings:** at most 5 bullets, the results someone must know. Cite the source for each number (`[doc_id §section]`, `[repo:path#Lstart-Lend]`, or a data profile line).
4. **Open items:** what you could not do or verify, and what is needed to resolve it.
5. **Claims to verify:** anything stated from your own knowledge (label `[expert-prior: verify]`; `[standard-method]` textbook methods are exempt) or from an unverified source. Write `none` if there are none.

## Rules

- Finish every section. If you are running out of room, shorten the earlier sections, never cut off mid-sentence.
- Do not restate file contents; point to the file.
- Do not claim a check you did not run. Say "not run" under Open items instead.
- When `Status` is BLOCKED, the first line is the only thing that must be right: use exactly `Status: BLOCKED — <reason>` so the orchestrator can detect it.
