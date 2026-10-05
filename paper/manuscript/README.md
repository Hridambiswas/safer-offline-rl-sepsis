# Manuscript draft — IEEE TNNLS

LaTeX sources of the paper, IEEEtran journal class. LaTeX is not installed on the lab PC; compile on
Overleaf (upload this folder together with `../figures_pub/`) or locally:

    pdflatex main && bibtex main && pdflatex main && pdflatex main

| File | Content |
|---|---|
| `main.tex` | title, abstract, keywords, section includes |
| `sections/01_introduction.tex` | problem, why off-policy estimates are fragile, contributions |
| `sections/02_related_work.tex` | RL for sepsis, critiques and evaluation, safe offline improvement |
| `sections/03_problem.tex` | decision process, assumptions A1–A3, goal |
| `sections/04_method.tex` | learner and reward (A), α(s) (B, Prop. 2), dose prior (C, Prop. 3), certified deferral (D, Lemmas 1–2, Theorems 1–2, Corollary 3, Algorithm 1) |
| `sections/05_setup.tex` | cohorts, methods, off-policy evaluation, pre-registration, simulator |
| `sections/06_results.tex` | simulator validation, all methods, frontier, certification (attempts 1–2, cross-fit) |
| `sections/07_discussion.tex` | what is guaranteed, frontier, failed attempt, limitations, conclusion |
| `sections/appendix_proofs.tex` | full proofs (from `docs/theory/G1_*.md`, `G2_*.md`) |
| `refs.bib` | references (sepsis-RL papers from `docs/literature/`, methods papers) |

Text in red (`\pending{...}`) is filled in when the cross-fitted certification (Amendment 2) finishes,
plus the author list and affiliations. Every number in the text comes from `results/` (run 3 for the
method comparison, run 4 for the certificate, `results/simulator/` for the simulator).
