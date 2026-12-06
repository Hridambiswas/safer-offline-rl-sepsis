# 0010 — The τ frontier is descriptive, never used for selection

*Date: 2026-10-05*

## Context
Run 1 had already evaluated the final method on the test sets; choosing τ from test results afterwards would leak the test set into the method.

## Decision
The frontier re-uses κ, δ, n_min selected on validation and varies only τ; it is reported as a figure/table, and the final method's τ stays the validation choice.

## Consequence
Goal G4 of the [roadmap](../paper/roadmap.md).
