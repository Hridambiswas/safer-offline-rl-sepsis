# Roadmap to IEEE TNNLS — primary goals

Adopted 2026-10-05. Run 1 (2026-10-02) showed that no method, including ours, beats the clinicians
under honest off-policy evaluation, that contributions A–C have no measurable effect, and that the
final method behaves almost like the clinician model. TNNLS is a methods journal: it needs a method
with **proven guarantees**, **validated where the ground truth is known**, and an honest real-data
demonstration of **where** the method helps. These four goals replace "beat the clinicians" as the
paper's target.

| # | Goal | Deliverable | Done when |
|---|---|---|---|
| G1 | **Certified deferral as a theorem.** High-probability guarantee that the D policy is never worse than the clinicians' policy (up to a stated slack). | Theorem + complete proof (paper appendix), assumptions stated (coverage threshold n_min, confidence level δ, estimation error) | proof written and checked; the empirical certificate in the pipeline matches the theorem's quantities |
| G2 | **Complete proofs for B and C.** | Proposition 2 (coverage-adaptive α(s): pointwise lower bound, minimal guaranteed pessimism) and the lower-bound result for the dose-aware prior ρ_λ (Eq. 12–13) | full proofs, no "to be proved" left in the blueprint |
| G3 | **One controlled-simulator experiment — method validation only.** | Simulator with known true policy values; all methods trained and evaluated there; check (a) that OPE rankings match true rankings, (b) that B, C and D behave as the theory predicts | results reported in a separate section labelled *method validation*, never as clinical evidence |
| G4 | **Use the τ frontier to show where certified improvement is possible.** | Deviation–benefit frontier on MIMIC-IV test and eICU, plus the states/subgroups where the validation lower bound of the improvement is positive | frontier figure + table in the paper; claims limited to what the CIs certify |

## Rules that stay in force
- Real-data results come from MIMIC-IV / eICU only. Simulator results are labelled *method validation*
  and never mixed into clinical tables.
- All selection on validation; the test sets are only re-evaluated, never used to choose τ, κ, δ or
  n_min.
- Proofs are written out in full before any claim appears in the paper.

## Status
- G4: frontier evaluated (run 2, 2026-10-05). The data support moving ~4–6 % of the clinicians' dosing
  probability (τ 2–3) before ESS collapses; estimated benefit grows inside that band (eICU τ = 3:
  −1.37 [−2.62, −0.39]). Open: CIs that include FQE re-fit noise (decision 0011) and a validation
  selection rule that can reach that band.
- G1–G3: not started.
