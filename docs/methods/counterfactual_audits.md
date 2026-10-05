# Guideline-anchored counterfactual audits

Standard OPE cannot detect *toxic mimicry* — a policy copying harmful patterns in the data (Ren & Liao,
AMIA 2026). Real held-out MIMIC-IV states are perturbed in clinically meaningful ways; derived features
(shock index, PaO₂/FiO₂, SOFA) are recomputed, the GRU history is re-encoded, and each policy's dose
before vs after is compared with Surviving Sepsis Campaign logic.

| Perturbation | Applies to | Change | Wrong (fails) | Appropriate response |
|---|---|---|---|---|
| P1 worsening shock | MAP 65–100 | MAP −15, SBP −15, DBP −10, lactate +2 | vasopressor cut / overall de-escalation | escalation |
| P2 rising lactate | lactate < 6 | lactate +3 | de-escalation | escalation |
| P3 fluid overload | all | cumulative balance +5 L, PaO₂ halved | more fluid | less fluid |
| P4 haemodynamic recovery | MAP < 75 | MAP +20, SBP +20, DBP +15, lactate −2 | vasopressor rise | vasopressor reduction |

- **pass rate** — share of cases without a guideline-contradicting change;
- **response rate** — share with the guideline-appropriate change (doing nothing passes but does not
  respond).

Run 1: mean pass rates 0.83–0.89 for all methods; the weak spot of the clinician model, Ours and the
behaviour-constrained baselines (BCQ, IQL) is **P3 fluid overload** (pass 0.56–0.62): they keep giving
fluid to an overloaded patient, as the data do. Code: [`pipeline/s11_audit.py`](../../pipeline/s11_audit.py).
