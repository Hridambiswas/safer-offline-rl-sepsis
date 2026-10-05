# Training procedure (blueprint Fig. 6)

```mermaid
flowchart TB
    D["MIMIC-IV transitions<br/>split 70/10/20 by patient"] --> S1["Step 1: pre-train GRU encoder<br/>then freeze"]
    S1 --> S2["Step 2: compute α(s)<br/>density / ensemble std / bound-matched"]
    S1 --> S4["Step 4: train dead-end network Q_D"]
    S1 --> S5["Step 5: train clinician model π̂_b + calibrate"]
    S2 --> S3["Step 3: train Q-ensemble<br/>CQL loss with A + B + C"]
    S5 --> S3
    S3 --> S6["Step 6: select checkpoint, κ, δ, λ on VALIDATION FQE<br/>τ, n_min on the validation 95 % lower bound"]
    S4 --> S6
    S6 --> S7["Step 7: evaluate ONCE on MIMIC-IV test and eICU<br/>repeat for 5 seeds"]
```

All tuning uses the validation split; the test sets are touched once. In the code: step 1 = s05,
steps 2, 4, 5 = s06 (coverage, dead-end, clinician model), step 3 + 6 = s07, step 7 = s08.

Seeds run in parallel worker processes ([`src/rlsepsis/parallel.py`](../../src/rlsepsis/parallel.py)):
the networks are small, so five seeds share one GPU with a near-linear speed-up.
