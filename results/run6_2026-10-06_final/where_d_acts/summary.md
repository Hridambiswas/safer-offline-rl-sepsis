# Where does certified deferral act? (MIMIC-IV test, descriptive)

Per (fold, seed) pair: the policy deployed at η = 0.02 (or, if not certified, the candidate selected on half A).

|   fold |   seed | certified   | selected                                         |   changed_decisions_pct |   stays_with_a_change_pct |   mean_fluid_bin_shift |   mean_vaso_bin_shift |   share_less_fluid |   share_more_vaso |
|-------:|-------:|:------------|:-------------------------------------------------|------------------------:|--------------------------:|-----------------------:|----------------------:|-------------------:|------------------:|
|      1 |      0 | False       | tau=30|n_min=607|margin=1.6056|kappa=1|delta=0.5 |                   0.253 |                     1.959 |                 -0.006 |                -0.012 |              0     |                 0 |
|      1 |      1 | False       | tau=10|n_min=607|margin=1.5926|kappa=1|delta=0.5 |                   0.356 |                     3.31  |                 -0.005 |                -0.019 |              0.012 |                 0 |
|      1 |      2 | False       | tau=10|n_min=607|margin=1.4311|kappa=0|delta=0.5 |                   0.326 |                     2.931 |                 -0.007 |                -0.023 |              0.018 |                 0 |
|      1 |      3 | False       | tau=30|n_min=607|margin=1.5729|kappa=1|delta=0.5 |                   0.151 |                     1.021 |                 -0.006 |                -0.016 |              0     |                 0 |
|      1 |      4 | False       | tau=30|n_min=607|margin=1.5297|kappa=1|delta=0.5 |                   0.131 |                     1.153 |                 -0.003 |                -0.014 |              0     |                 0 |
|      2 |      0 | False       | tau=30|n_min=699|margin=1.6283|kappa=1|delta=0.5 |                   0.239 |                     1.91  |                 -0.002 |                -0.015 |              0     |                 0 |
|      2 |      1 | False       | tau=30|n_min=699|margin=1.6167|kappa=1|delta=0.5 |                   0.27  |                     1.482 |                 -0.006 |                -0.017 |              0     |                 0 |
|      2 |      2 | False       | tau=30|n_min=699|margin=1.6935|kappa=1|delta=0.5 |                   0.437 |                     4.018 |                 -0.001 |                -0.008 |              0     |                 0 |
|      2 |      3 | False       | tau=30|n_min=699|margin=1.6882|kappa=1|delta=0.5 |                   0.391 |                     3.326 |                 -0.002 |                -0.01  |              0     |                 0 |
|      2 |      4 | False       | tau=10|n_min=699|margin=1.7065|kappa=1|delta=0.5 |                   0.464 |                     4.215 |                 -0.006 |                -0.023 |              0.018 |                 0 |

State at the decisions changed by at least one pair's policy (medians; % = mean):

|                         |   changed decisions |   all decisions |
|:------------------------|--------------------:|----------------:|
| MAP (mmHg)              |               79.8  |           76.25 |
| lactate (mmol/L)        |                1.6  |            1.7  |
| SOFA                    |                1    |            5    |
| vasopressor running (%) |               40.99 |           23.15 |

Dose shifts: expected bin under the policy minus expected bin under the clinicians' model, at changed decisions (negative fluid shift = less fluid).