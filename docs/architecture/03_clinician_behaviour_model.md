# ③ Clinician (behaviour) model π̂_b

MLP classifier on the frozen encoder state $z_t$ predicting the clinician's dose (25 classes):
2 hidden layers × 128, ReLU, dropout 0.1; Adam 1e-3 (weight decay 1e-5), early stopping on
validation NLL (patience 15, ≤ 200 epochs); **temperature scaling** on validation (Guo et al. 2017);
probability floor $10^{-3}$.

**Used only** for importance weights in WIS / WDR, the out-of-distribution metric, the behaviour-
cloning baseline, the bound-matched α (Contribution B) and as the anchor of the decision rule (D) —
never to choose doses on its own for the proposed method.

**External validation.** eICU clinicians differ from MIMIC-IV clinicians, so the eICU behaviour
policy is a separate **5-fold cross-fitted** model: every eICU stay is scored by a model that never saw
it.

## Achieved (MIMIC-IV validation)
NLL 1.544, top-1 accuracy 0.481, temperature 1.03
([support_models.json](../../results/training_logs/support_models.json)).
A top-1 accuracy of 48 % on 25 doses is typical: clinicians disagree with each other, which is the
variation offline RL learns from.
