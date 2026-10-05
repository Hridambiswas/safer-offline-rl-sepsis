# 1. The project in one page

## The medical problem
Sepsis is when the body's reaction to an infection starts damaging its own organs. In intensive care,
doctors repeatedly decide two doses:

- **IV fluids** — too little and organs starve of blood; too much and fluid floods the lungs.
- **Vasopressors** (blood-pressure drugs) — too little and blood pressure collapses; too much strains
  the heart and cuts blood flow elsewhere.

There is no exact rulebook, and different doctors give very different doses to similar patients.

## What we build
A model that studies tens of thousands of past ICU patients — vitals, labs, the doses they received
every 4 hours, and whether they survived — and learns which dosing, for which kind of patient, is
associated with better survival. It never experiments on real patients: it learns only from existing
records (**offline reinforcement learning**).

## The danger
If a dose was almost never given in the records, the model has no evidence about it and may wrongly
believe it is excellent. Rare doses are often rare *because* they are dangerous.

## The contributions
Mathematical fixes that make the model more honest about what it does not know:

| | Contribution | One line |
|---|---|---|
| A | Policy-invariant, potential-based reward | a correct scoring system |
| B | Coverage-adaptive conservatism α(s) | caution that adapts to how much evidence exists for each patient |
| C | Dose-distance-aware conservative penalty | a small dose change is less risky than a big jump |
| D | Certified deferral *(added during implementation)* | change a dose only where the data support it |

## Pipeline (blueprint Fig. 1)
See [docs/system/01_end_to_end_pipeline.md](../system/01_end_to_end_pipeline.md): MIMIC-IV v3.1 →
Sepsis-3 cohort → 4-h windows → MDP (state, 25 doses, reward) → train baseline + A + B + C →
offline evaluation (WIS, WDR, FQE, safety) → external test on eICU-CRD v2.0 (208 hospitals) →
figures and tables auto-generated for the paper.

## Is it worth training models for this?
Yes — as research. The model will **not** treat patients: bedside use would need prospective trials
and regulatory approval. It does produce (1) a safer, better-justified method others can reuse for
other ICU drugs; (2) evidence from two large real databases about which dosing patterns go with
better outcomes; (3) a direct answer to the best-known criticisms of sepsis AI (overconfidence and
unsafe rare recommendations). The paper's value depends on the methods beating the replicated
baseline **under honest evaluation**; if an improvement does not help, that is reported too.
