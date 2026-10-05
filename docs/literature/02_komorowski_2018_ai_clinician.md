# Komorowski et al. 2018 — The Artificial Intelligence Clinician learns optimal treatment strategies for sepsis in intensive care

- **Authors:** M. Komorowski, L. A. Celi, O. Badawi, A. C. Gordon, A. A. Faisal
- **Venue:** Nature Medicine 24:1716–1720, 2018 (PMID 30349085)
- **Source:** <https://doi.org/10.1038/s41591-018-0213-5>
- **Data:** MIMIC-III for development, eICU Research Institute database for external validation
- **Method:** 750 k-means patient states, 25 dose actions (5 × 5 fluids × vasopressors), tabular policy iteration

## Reported (from the abstract)
"the value of the AI Clinician's selected treatment is on average reliably higher than human clinicians"; "In a large validation cohort independent of the training data, mortality was lowest in patients for whom clinicians' actual doses matched the AI decisions."

## Gap it leaves
crude clustered states; later criticised as fragile (Jeter et al. 2019)

## How this project uses or answers it
re-implemented as **AI Clinician** (same 750 clusters, 25 actions); our action grid and evaluation follow it. Run 1: ESS 1.8, OOD rate 0.45.
