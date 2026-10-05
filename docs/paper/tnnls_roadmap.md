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

## Status (2026-10-05, night)

| Goal | Status | Done |
|---|---|---|
| Step 1 — honest CIs (decision 0011) | seed-combined CIs; coverage test; run 3 | 100 % |
| G1 — theorem for D | Theorem 1 + proof; Theorem 2 (η-robust) + Corollary 3 (robustness value) + A2 guard; validity tests; pipeline step s12; written into the manuscript appendix | ~95 % |
| G2 — proofs for B and C | Proposition 2, Corollary B2 (average vs worst-case caution), Proposition 3; numerical check on 300 MDPs; manuscript appendix | ~95 % |
| G3 — simulator (method validation) | 10 datasets complete: the τ frontier is real (monotone in every dataset), OPE intervals over-confident under clinician-model error (coverage ≤ 20 %), certificate valid in every setting (0 of 27 certificates truly worse), power governed by η — [results](theory/G3_simulator_validation.md) | 100 % |
| G4 — certified range | pre-registered plan + Amendments 1–2; P1–P3 complete (0/5 certified, non-inferior); **Amendment 2 (cross-fitted, η = 0.02) committed and running** — endpoints C1–C3 pending | ~90 % |
| Manuscript | IEEE LaTeX draft (`paper/manuscript/`): all sections, proofs appendix, 6 publication figures (`paper/figures_pub/`); placeholders for the cross-fit result and the author list | ~65 % |

Overall progress toward TNNLS level (same weights as the 36 % estimate): about **88 %**
(pipeline 27 + G4 9 + G1 19 + G2 14 + G3 10 + writing 9). Remaining: cross-fit endpoints C1–C3 into the
paper, author list, compile on Overleaf and proof-read, internal review, cover letter.
