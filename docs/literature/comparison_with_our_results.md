# Comparison with our results

Published numbers are **not** directly comparable: each paper uses its own cohort, reward, action
space, estimator and (usually) no effective sample size. The table puts them side by side with what
this project measured, to show where it stands — not to claim a ranking.

| Work | Data | External validation | Off-policy evaluation | Headline as reported | ESS reported |
|---|---|---|---|---|---|
| Komorowski 2018 (Nat Med) | MIMIC-III → eRI | yes | WIS-type, value lower bound | AI policy value "reliably higher" than clinicians; lowest mortality where doses matched | no (abstract) |
| Wu 2023 (npj Digit Med) | MIMIC-III | yes | expected return / survival | "highest survival rate of 97.81%" | no (abstract) |
| Kalimouttou 2025 (JAMA, OVISS) | 5 hospitals → 227 hospitals | yes | WIS + IPW pooled regression | WIS difference 31 [15, 52]; concordance OR 0.81 [0.73, 0.91] | — |
| Pérez-Roig 2026 | MIMIC-IV (36,872 stays) | no | WIS + FQE | return 50.8 (WIS) / 46.8 (FQE) vs 38.2 clinicians | **50.1** |
| **This project, run 1** | MIMIC-IV (30,368) → eICU (17,489) | **yes** | WIS, FQE, WDR; paired CIs | Ours (final): Δ mortality −0.52 % [−1.53, +0.44] (MIMIC-IV test), 0.00 % [−0.68, +0.71] (eICU) | **1,047 / 2,673** |
| This project, run 1 — unconstrained deep RL (CQL, BCQ, IQL, DDQN) | same | yes | same | point estimates −1.5 to −12.7 pp but CIs ±10–20 pp | 1.2–4.8 |

## What the comparison says
1. Large published improvements usually come with no reported ESS. Where we can measure it, policies
   that deviate from clinicians rest on 1–5 patients — their point estimates are uninformative.
2. The only study above that reports ESS (Pérez-Roig 2026) reaches ESS 50 by smoothing; our final
   method reaches ESS > 1,000 by staying close to practice, and its interval excludes large harm.
3. Our concordance analysis follows OVISS; unlike OVISS, the final method shows no specific concordance
   signal (OR 1.11 with a falsification OR of 1.12), because it mostly matches what clinicians do.
4. The open question — **how much deviation from practice the data can certify** — is exactly goal G4
   (frontier) and G1 (a non-inferiority theorem) of the [TNNLS roadmap](../paper/tnnls_roadmap.md).
