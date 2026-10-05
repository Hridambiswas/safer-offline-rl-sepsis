# 0002 — eICU respiratoryCare read crashed under pandas 3.0

*Date: 2026-10-02*

## Context
`pd.read_csv(..., usecols=...)` on `respiratoryCare.csv.gz` raised `IndexError` inside pandas while building its mixed-dtype warning (default chunked parser + usecols).

## Decision
Pass `dtype={'airwaytype': str}` and `low_memory=False`. The airway regex now also counts double-lumen tubes and cricothyrotomy as artificial airways (25 rows).

## Consequence
Extraction completes; 865,381 rows read in < 1 s.
