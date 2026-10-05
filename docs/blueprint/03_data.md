# 3. Data

We use two large, de-identified ICU databases: train on one hospital (MIMIC-IV) and test on 200+
different hospitals (eICU) to check that the model is not memorising one hospital's habits.

| | MIMIC-IV v3.1 | eICU-CRD v2.0 |
|---|---|---|
| Source | Beth Israel Deaconess Medical Center, Boston | 208 US hospitals |
| Years | 2008–2022 | 2014–2015 |
| Expected sepsis cohort | ≈ 30,000–37,000 ICU stays | to be extracted |
| Role | train / validation / test (70/10/20 by patient) | external test only |
| Access | PhysioNet credentialed: CITI "Data or Specimens Only" + signed DUA | same |

**Access rule.** The licence is personal: each researcher holds their own PhysioNet credential;
credentials and data are never shared. **No data, and nothing patient-level derived from it, is in this
repository** — see [docs/data/01_data_access_and_dua.md](../data/01_data_access_and_dua.md).

**Cohort (Sepsis-3).** Adult ICU stays with suspected infection (antibiotic and body-fluid culture
within a matched time window) and an acute SOFA increase ≥ 2. Onset t₀ = time of suspected infection.
Data from t₀ − 24 h to t₀ + 48 h in 4-hour windows (up to 18 decision steps per stay), as in the AI
Clinician.

**Outcome.** 90-day mortality (MIMIC-IV); hospital mortality for eICU (no post-discharge date).

**Achieved** (after the fixes in [docs/decisions](../decisions)): MIMIC-IV **30,368** stays (27.0 %
90-day mortality), eICU **17,489** stays (21.2 % hospital mortality) — inside the blueprint's expected
range. Details: [docs/data/06_cohort_statistics.md](../data/06_cohort_statistics.md).
