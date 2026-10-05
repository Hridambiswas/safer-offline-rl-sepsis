# ⑤ Coverage estimator n̂(s)

How many training states lie close to $s$ in the frozen encoder space:
$$\hat n(s) = \#\{\,s' \in \text{reference}: \|z(s) - z(s')\| \le R\,\},\qquad \hat n(s)\ge1$$
- reference: up to 50,000 training states (random subsample);
- radius $R$ = median distance to the $k$-th nearest neighbour (k = 20) over 2,000 probe states;
- **leave-own-stay-out:** for training states, neighbours from the same ICU stay are ignored both for
  $R$ and for the counts (consecutive 4-h states of one stay sit close together, which held-out states
  never benefit from) — [decision 0003](../decisions/0003-coverage-leave-own-stay-out.md).

Combined with the clinician model, $\hat n(s,a)\approx\hat n(s)\,\hat\pi_b(a|s)$ estimates how often dose
$a$ was given in states like $s$.

**Used by** Contribution B (density α and bound-matched α), Contribution D (deferral threshold
$n_{\min}$), the SPIBB baseline ($n_\wedge$) and the audits.

## Achieved (median n̂; share with n̂ < 5)

| Split | median | n̂ < 5 |
|---|---|---|
| MIMIC-IV train | 20 | 33.7 % |
| MIMIC-IV validation | 22 | 32.8 % |
| MIMIC-IV test | 19 | 34.0 % |
| eICU (quality-filtered) | 1 | 68.9 % |
| eICU (all hospitals) | 1 | 69.5 % |

The eICU gap is already present in the raw 47 features (not created by the encoder); its main drivers
are the Charlson index (eICU's diagnosis table under-codes comorbidities) and undocumented urine
output — [decision 0007](../decisions/0007-eicu-distribution-shift.md).
