# Clinician-model study (s17) — choice by validation NLL only

| variant   | input      |   floor |   val_nll |   val_acc |   val_ece |   p_repeat_model |   p_repeat_observed |   eta_L_nodefer_tau1 |   eta_L_defer_tau1_q95 | chosen   |
|:----------|:-----------|--------:|----------:|----------:|----------:|-----------------:|--------------------:|---------------------:|-----------------------:|:---------|
| V0        | z          |   0.001 |    1.5555 |    0.4774 |    0.0114 |           0.3841 |               0.566 |               0.0625 |                      0 | False    |
| V1        | z          |   0     |    1.5499 |    0.4774 |    0.0062 |           0.389  |               0.566 |               0.055  |                      0 | False    |
| V2        | z+prev     |   0     |    1.3237 |    0.5845 |    0.011  |           0.5531 |               0.566 |               0.0075 |                      0 | False    |
| V3        | z+prev+X+M |   0     |    1.3059 |    0.5887 |    0.012  |           0.5565 |               0.566 |               0.0025 |                      0 | False    |
| V4        | z+prev+X+M |   0     |    1.3026 |    0.5884 |    0.0166 |           0.5419 |               0.566 |               0.0025 |                      0 | False    |
| V5        | z+prev+X+M |   0     |    1.2871 |    0.5916 |    0.0185 |           0.5478 |               0.566 |               0.0025 |                      0 | True     |

Chosen (pre-specified rule: lowest validation NLL, ties within 0.005 → simpler): **V5**.

η_L: 95 % lower bound on the per-decision error of the clinician model, from the A2 guard (c = 50) inverted over η on validation for two reference policies of D — descriptive only; p_repeat: mean predicted vs observed probability of repeating the previous dose.