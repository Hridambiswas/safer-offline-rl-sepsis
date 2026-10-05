# Evaluation workflow (blueprint Fig. 7)

```mermaid
flowchart LR
    P["Trained policy π_e<br/>(each method, 5 seeds)"] --> WIS["WIS + ESS<br/>uses clinician model"]
    H["Held-out test stays<br/>MIMIC-IV test, eICU"] --> WIS
    P --> FQE["FQE<br/>learned value model"]
    H --> FQE
    WIS --> WDR["WDR<br/>combines both"]
    FQE --> WDR
    P --> SAF["Safety: CVaR, OOD rate,<br/>extreme doses, dead-ends"]
    P --> DIS["Severity-adjusted<br/>discordance analysis"]
    WDR --> B["Bootstrap 95 % CIs<br/>over patients and seeds"]
    SAF --> B
    DIS --> B
    B --> T["Tables and figures in the paper<br/>a method is better only if CIs separate<br/>and safety is not worse"]
```

The same workflow is applied identically to every method. Additions in the implementation:
- paired comparison with the clinicians' policy under the **same** estimator (run 2);
- TOPSIS ranking with SMAA robustness over random criterion weights;
- OVISS-style concordance (IPTW, E-values, falsification) and counterfactual guideline audits;
- subgroups (sex, age, race, heart failure, renal disease, septic shock, SOFA tertiles) and eICU
  hospitals with ≥ 30 stays, with 95 % CIs for the key methods (run 2).

Method details: [docs/methods](../methods).
