# Kalimouttou et al. 2025 (OVISS) — Optimal Vasopressin Initiation in Septic Shock: The OVISS Reinforcement Learning Study

- **Authors:** A. Kalimouttou, J. N. Kennedy, J. Feng, H. Singh, S. Saria, D. C. Angus, C. W. Seymour, R. Pirracchio
- **Venue:** JAMA 2025 (PMID 40098600)
- **Source:** <https://doi.org/10.1001/jama.2025.3046>
- **Data:** 3,608 Sepsis-3 shock patients, 5 California hospitals (2012–2023); validation 628 + 10,217 patients from 227 US hospitals
- **Method:** RL for vasopressin initiation; weighted importance sampling and IPW pooled logistic regression

## Reported (from the abstract)
Model suggested vasopressin "in more patients (87% vs 31%), earlier ... and at lower norepinephrine doses"; WIS difference 31 [95% CI, 15–52]; adjusted odds of hospital mortality lower when initiation matched the rule, "odds ratio, 0.81 [95% CI, 0.73-0.91]", consistent across external sets.

## Gap it leaves
single decision (initiation of a second agent), not continuous dosing

## How this project uses or answers it
our **concordance analysis** follows its design (IPTW pooled logistic regression), adding E-values and a falsification test.
