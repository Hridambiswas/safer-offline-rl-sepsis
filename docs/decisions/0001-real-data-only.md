# 0001 — Real data only; simulator only for method validation

*Date: 2026-10-01 (revised 2026-10-05)*

## Context
Results must come from the credentialed MIMIC-IV / eICU data. Demo subsets and a simulator were removed from the pipeline; the open demo data are used for nothing.

## Decision
The user ruled that no reported number may come from synthetic data.

## Consequence
Revised 2026-10-05 (TNNLS roadmap, goal G3): one controlled-simulator experiment is allowed **as method validation only** (ground truth known), never mixed into clinical tables.
