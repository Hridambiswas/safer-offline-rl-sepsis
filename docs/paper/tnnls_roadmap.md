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

## Status (2026-10-05, late night)

| Goal | Status | Done |
|---|---|---|
| Step 1 — honest CIs (decision 0011) | seed-combined CIs; coverage test; run 3 | 100 % |
| G1 — theorem for D | Theorems 1–2, Corollary 3 (robustness value), guard; **Remark 4 (deferral localises A2), Remark 5 (guard power vs truncation), Corollary 6 (inverting the guard: a 95 % lower bound on the clinician model's error)**; validity tests; manuscript appendix | ~97 % |
| G2 — proofs for B and C | Propositions 2–3, Corollary B2; numerical check on 300 MDPs; manuscript appendix | ~95 % |
| G3 — simulator (method validation) | 10 datasets; frontier real, OPE CIs over-confident, certificate valid (0 / 27 wrong) — [results](theory/G3_simulator_validation.md) | 100 % |
| G4 — certified range | all analyses complete — [results](paper/G4_results_certified_deferral.md): attempt 2 (0 / 5), Amendment 2 cross-fitted (0 / 10; guard blocked 10 / 10), Amendment 3 post hoc (18 certificates, none robust to the clinician-model error η_L = 0.070–0.080 the data establish); conclusion: no certified improvement, the clinician model is the bottleneck | 100 % |
| Manuscript | IEEE LaTeX draft complete (all results in, abstract 228 words, 6 figures, proofs appendix); author list / affiliations to fill; not yet compiled (no LaTeX on the lab PC — use Overleaf) | ~75 % |

Overall progress toward TNNLS level (same weights as the 36 % estimate): about **91 %**
(pipeline 27 + G4 10 + G1 19 + G2 14 + G3 10 + writing 11). Remaining: author list, compile and
proof-read on Overleaf, internal review, cover letter; optional but valuable — a better-specified clinician
model (the bottleneck the inverted guard identified) and a rerun of the certificate with it.

## Reviewer-readiness plan (user-approved 2026-10-06; all training before 2026-10-10)

| # | Reviewer issue | Fix | Status (2026-10-08) |
|---|---|---|---|
| 1 | negative real-data result | clinician model rebuilt (s17); final rule + test; final protocol pre-registered and run (s18): 0/10 certified, guard passes, bounds +0.13 to +0.20 pp; simulator validation of the final rule (s20): 58 certificates, none wrong, power 50–90 %; corrected-model re-evaluation (s21–s22) | **done** — outcome C (clean null); version B adopted 2026-10-08 (corrected clinician model throughout) |
| 2 | novelty positioning | 12 verified references + "what is new" paragraph | done |
| 3 | messy story | final rule = the method; earlier attempts as evidence (all-analyses table); history with commit hashes in the supplement | done |
| 4 | B and C without effect | demoted; propositions + proofs in the supplement | done |
| 5 | length | 10 pages, Times, supplement 5 pages (compiled with Tectonic) | done |
| 6 | writing | language pass of introduction, method, setup done; results/discussion rewritten today; humanising by the authors | partly |

New theory today: Remark (an average, outcome-weighted condition suffices for Theorem 2; the worst-case
bound fails by an order of magnitude in the simulator) and the average form of Corollary 6.

**Decisions (2026-10-08):** version B adopted — it is now `paper/manuscript/` (version A remains in the
repository history); corresponding authors: all three authors; submission contact: Hridam Biswas.
Overleaf: `python paper/make_overleaf_zip.py` builds `paper/overleaf_upload.zip` (New Project > Upload
Project; IEEE two-column Transactions format). **Still open:** Anjan Bandyopadhyay's affiliation.

**Full version (2026-10-08):** [`paper/manuscript_full/`](../paper/manuscript_full/) — every analysis without a
page limit (32 pages, 24 figures, 26 tables, all proofs), the source to cut from for any venue; tables generated
from the results by `build_tables.py`, 18 new figures by `paper/figures_pub/make_figures_ext.py`, rankings with
the corrected clinician model by `pipeline/s23_rankings_v5.py`; Overleaf upload `paper/overleaf_full_upload.zip`.
Layout fixes in the 10-page version: four equations no longer overrun the column, and the indicator
$\mathbb{1}$ is set with `dsfont` (the blackboard font of newtxmath has no digit 1 and printed another glyph).

Overall readiness for submission: about **87 %** (remaining: Anjan Bandyopadhyay's affiliation, a full
read-through and humanising by the authors, internal review, cover letter).
