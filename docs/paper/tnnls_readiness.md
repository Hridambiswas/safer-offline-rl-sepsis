# Is the work at IEEE TNNLS level? (assessment of 2026-10-05, after run 1)

TNNLS is a methods journal. Reviewers check four things:

| Criterion | Status | Evidence |
|---|---|---|
| The proposed method beats strong baselines | ✗ not shown | no method beats the clinicians; A, B, C have no measurable effect in the ablation; the final method ≈ the clinician model |
| Rigorous theory | ✗ incomplete | Proposition 2 (B) is a sketch; C's lower bound "must be written out"; D has no formal guarantee |
| Novelty against close work | ⚠ needs sharp positioning | A = potential shaping (Ng 1999; medR 2026 uses potentials clinically); B, C, D relate to adaptive CQL, CQL(ρ) and SPIBB |
| Validation where the ground truth is known | ✗ missing | the simulator check was removed by the real-data-only rule |
| Real data, rigorous evaluation | ✓ strong | two databases with external validation, paired CIs, ESS, safety metrics, E-values, falsification, guideline audits, 5 seeds |

**Verdict:** not yet. The evaluation is at journal level; the method and theory are not. With the
current results IEEE J-BHI is the more realistic target. The [roadmap](tnnls_roadmap.md) lists the four
goals that would close the gap; they are now the project's primary goals.

## The paper TNNLS could accept
"Certified offline policy improvement for treatment dosing": a decision rule (D) with a
high-probability guarantee of being no worse than the clinicians (G1), conservative training whose
pessimism adapts to coverage and dose distance with proofs (G2), validated in a simulator where the
true values are known (G3), and on 47,857 real ICU stays showing exactly where improvement can be
certified and where unconstrained deep RL claims cannot be verified (G4).
