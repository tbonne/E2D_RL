---
name: decision
description: Record a design decision in docs/dev/DECISIONS.md, or the lead's ruling on an assumption in docs/dev/ASSUMPTIONS.md.
disable-model-invocation: true
argument-hint: "<what was decided>"
---

Record: $ARGUMENTS

1. Work out whether this is a **decision** (technical or design) or a **ruling on an assumption** (approve, reject or revise an A-number). Use the conversation for context. If it is unclear, ask.
2. **Decision:** append the next D-number to `docs/dev/DECISIONS.md` with the date (today), the decision, the alternatives considered, why, and the related block. If it supersedes an earlier entry, mark the old entry `superseded by D-xxx` and leave the rest of it unchanged.
3. **Assumption ruling:** update the entry's status in `docs/dev/ASSUMPTIONS.md` only to what the lead explicitly said, and add `(lead, <date>)` with any reason they gave. If they revised it, record the new wording and mark the old wording `superseded`. Never mark an assumption `approved` on your own judgement.
4. If the change affects a planned or built block, or the roadmap, point out which ones. Don't edit code.
5. Reply with the entry exactly as written.
