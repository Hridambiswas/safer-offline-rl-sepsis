# Sepsis-3 cohort definition

## Suspected infection (onset t₀)
An antibiotic within 72 h **after** a body-fluid culture, or a culture within 24 h **after** an
antibiotic (Seymour/Singer Sepsis-3 operationalisation, as in MIT-LCP mimic-code); t₀ is the earlier of
the two times. eICU: antibiotic–culture pairs from `medication` and `microLab`; when a stay has no
pair, a sepsis diagnosis (`diagnosis` table) plus the first antibiotic is used.

## Organ dysfunction
SOFA ≥ 2 in some 4-h step overlapping [t₀ − 24 h, t₀ + 24 h], baseline SOFA assumed 0 (mimic-code
convention). SOFA components: respiration (PaO₂/FiO₂, ventilation), coagulation (platelets), liver
(bilirubin), cardiovascular (MAP < 70, or vasopressor — **previous** window, to avoid leaking the
current action), CNS (GCS), renal (creatinine, and urine output **only where charted** — see
[decision 0005](../decisions/0005-sofa-urine-missing-not-anuria.md)). Missing components score 0.

## Inclusion
Adults (≥ 18 y); suspected infection between ICU admission − 24 h and ICU discharge; ≥ 3 usable 4-h
steps; **first qualifying ICU stay per patient**.

## Windows
Step k covers [t₀ − 24 + 4k, t₀ − 20 + 4k), k = 0..17 (t₀ − 24 h … t₀ + 48 h); steps outside the
ICU stay are dropped; steps renumbered 0..T−1.

## Outcome
90-day mortality from the date of death (MIMIC-IV); hospital mortality (eICU has no post-discharge
date).

## Result

| | Candidate stays (suspected infection) | Sepsis-3 cohort | 4-h steps | mean steps / stay | mortality |
|---|---|---|---|---|---|
| MIMIC-IV | 42,435 | **30,368** | 346,705 | 11.4 | 27.0 % (90-day) |
| eICU-CRD | 25,268 | **17,489** | 196,658 | 11.2 | 21.2 % (hospital) |

Code: [`src/rlsepsis/data/mimic.py`](../../src/rlsepsis/data/mimic.py),
[`eicu.py`](../../src/rlsepsis/data/eicu.py), [`windows.py`](../../src/rlsepsis/data/windows.py).
