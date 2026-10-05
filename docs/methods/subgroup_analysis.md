# Subgroup and hospital analysis

Subgroups (defined at or before sepsis onset): female / male, age < 65 / ≥ 65, heart failure, renal
disease, septic shock at onset (vasopressor and lactate > 2) / no shock, race (White, Black, Hispanic,
Asian, other/unknown), SOFA tertiles; for eICU also every hospital with ≥ 30 stays.

- Estimates are re-weighted subsets of the full-split OPE (no refit); subgroups with < 20 stays are
  skipped.
- **Run 2:** 95 % CIs by paired bootstrap **within** the subgroup, for Ours (final), the dead-end
  ablation, SPIBB and CQL; Δ against the clinicians' policy under the same estimator.
- About 20 subgroups → one CI excluding 0 is expected by chance. Subgroups were not pre-specified as
  hypotheses; a single significant subgroup is hypothesis-generating only.

Run 1 (point estimates, no CI): Ours showed Δ −4.9 pp (MIMIC-IV) and −5.9 pp (eICU) in **septic shock
at onset**; run 2 adds the CIs needed to judge it.
