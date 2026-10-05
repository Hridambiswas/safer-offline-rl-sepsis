# When can an importance-sampling estimate be trusted?

$$\mathrm{ESS} = \frac{(\sum_i\rho_i)^2}{\sum_i\rho_i^2}$$
is the number of patients an importance-sampling estimate effectively rests on. In run 1 every
deterministic learned policy had ESS between 1 and 5 on MIMIC-IV test (6,073 stays): their WIS/WDR
point estimates (e.g. −7.6 pp for CQL, −12.7 pp for BCQ on eICU) rest on a handful of patients.

## Why softening does not fix it
Tested on the **validation** split: mixing a deterministic policy with the clinician model,
π = (1 − ε)·greedy + ε·π̂_b, leaves ESS at 1–4 even for ε = 0.5 (CQL 1.7, DDQN 1.1, BCQ 3.7, dead-end
variant 2.3). These policies disagree with the clinicians on 64–90 % of decisions over ~11 steps, so
the product of ratios is degenerate whatever the softening ([decision 0009](../decisions/0009-softening-deterministic-policies-rejected.md)).

## Reporting rule (run 2)
- ESS < 30 → marked † in every table; WIS and WDR are unreliable for that row and the **FQE** column
  (model-based, no importance weights) is the readout.
- Only policies that stay close enough to practice to keep ESS high (Ours, SPIBB, clinicians) can have
  their WDR interpreted — which is the motivation for Contribution D.
