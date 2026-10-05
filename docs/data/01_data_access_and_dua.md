# Data access and the data use agreement

MIMIC-IV v3.1 and eICU-CRD v2.0 are **credentialed** PhysioNet databases. Every user needs their own
credential (CITI "Data or Specimens Only" training) and must sign each database's data use agreement
(DUA). The DUA forbids sharing the data, or anything derived from it at the patient level, with anyone
who is not credentialed — and uploading it to a third-party service (including a private GitHub
repository) is sharing.

## What this repository contains
- all **code** to download, extract and process the data (pipeline steps s01–s04);
- full **documentation** of the cohort, features, actions and rewards (this folder);
- **aggregate** results only: cohort counts, Table 1 medians, rates, model metrics, confidence
  intervals, figures, training curves.

## What it never contains
- raw tables (`*.csv.gz`), windowed cohorts (`*.pkl`), tensors (`*.npz`, `*.npy`);
- per-patient model outputs (recommended doses, importance weights, FQE values per stay);
- trained model weights (`*.pt`) — weights can memorise training data; share them only through
  PhysioNet's own model-sharing route if needed.

The [`.gitignore`](../../.gitignore) blocks every such file type.

## Citations required by PhysioNet
- Johnson A. E. W. et al., "MIMIC-IV, a freely accessible electronic health record dataset",
  *Scientific Data* 10:1, 2023.
- Pollard T. J. et al., "The eICU Collaborative Research Database, a freely available multi-center
  database for critical care research", *Scientific Data* 5:180178, 2018.
- Goldberger A. et al., "PhysioBank, PhysioToolkit, and PhysioNet", *Circulation* 101(23), 2000.
