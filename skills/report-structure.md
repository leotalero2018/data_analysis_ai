---
name: report-structure
description: Use when assembling a final markdown report that combines multiple sub-agent findings.
when_to_use: Report writer is composing the user-facing answer at end of turn.
---

# Report Structure

- Headline: one sentence that directly answers the user's question.
- Evidence: short bullets with the supporting numbers/quotes. Cite source (filename + page or row range).
- Caveats: anything the user should know about data quality, sample size, or assumptions you made.
- Next: at most 2 follow-up questions the user might want to ask next. Optional.
- No filler ("In this report we will..."). No closing pleasantries.
