# Actions and dose bins

## IV fluids
Crystalloids + colloids + boluses (mL), prorated over the overlap of each infusion with the window;
single charted entries above 5,000 mL are treated as charting errors.

## Vasopressors — norepinephrine equivalents (Goradia et al. 2021)
Maximum NE-equivalent rate in the window (mcg/kg/min): norepinephrine × 1, epinephrine × 1,
phenylephrine × 0.1, dopamine × 0.01, vasopressin × 2.5 per U/min. Rates above 5 mcg/kg/min are
charting errors. eICU `ml/hr` rates use the bag concentration, else standard US concentrations; running
infusions without a convertible rate get the stay's (else the drug's) median dose; weight for the
conversion falls back to the sex-specific median.

Conversion coverage: MIMIC-IV 100 % of 523,032 vasopressor rows; eICU 92.9 % converted directly, 7.1 %
imputed, of 436,216 rows.

## The 5 × 5 grid
Bin 0 = no drug; bins 1–4 = quartiles of the **non-zero** doses in the MIMIC-IV training split; action
$a = 5v + f$. The same edges encode the previous window's doses (encoder history) and are applied
unchanged to eICU.

| Edge | IV fluid (mL / 4 h) | Vasopressor (mcg/kg/min NE-eq.) |
|---|---|---|
| bin 1 \| 2 | 40 | 0.050 |
| bin 2 \| 3 | 199 | 0.100 |
| bin 3 \| 4 | 500 | 0.200 |

## Clinician dose distribution (% of 4-h steps)

MIMIC-IV training split:

| | F0 | F1 | F2 | F3 | F4 |
|---|---|---|---|---|---|
| **V0** | 25.6 | 12.5 | 14.0 | 14.0 | 10.1 |
| **V1** | 0.7 | 1.1 | 1.6 | 0.9 | 1.6 |
| **V2** | 0.8 | 1.1 | 1.4 | 0.9 | 1.7 |
| **V3** | 0.7 | 0.9 | 1.4 | 1.0 | 2.0 |
| **V4** | 0.6 | 0.8 | 1.1 | 0.9 | 2.6 |

eICU (quality-filtered hospitals):

| | F0 | F1 | F2 | F3 | F4 |
|---|---|---|---|---|---|
| **V0** | 26.0 | 4.3 | 9.9 | 14.7 | 13.7 |
| **V1** | 2.1 | 0.8 | 1.9 | 2.8 | 2.4 |
| **V2** | 2.2 | 0.5 | 1.4 | 1.9 | 2.1 |
| **V3** | 1.5 | 0.4 | 1.0 | 1.5 | 1.8 |
| **V4** | 2.2 | 0.4 | 1.0 | 1.3 | 2.4 |

Figure: [`figures/features/action_heatmap.png`](../../figures/features/action_heatmap.png).
