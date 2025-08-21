# Technical Note: Concept-Centric Pilot

**Goal.** Provide a minimal, dependency-free artefact that demonstrates (i) explicit concept
attributes, (ii) a transparent, human-readable decision rule learned from data, and (iii) an
ID vs OOD robustness signal under a controlled distribution shift.

**Data.** Synthetic JSONL records with attributes `color`, `shape`, `size` and a binary label.
The latent rule used to generate labels for ground-truth is:
```
 (shape == 'square' AND color == 'red') OR (size == 'large')
```
The in-distribution (ID) split reflects typical frequencies; the OOD split reduces the
prevalence of the positive-rule combinations and shifts marginal attribute frequencies.

**Baselines.**
- **Majority class**: predicts the most frequent label from training data.
- **Greedy predicate rule**: selects up to *k* attribute==value predicates that maximise F1
  on the training set (disjunctive form: predicate1 OR predicate2 ...). The learned rule is
  printed verbatim in the report for transparency.

**Metrics.** Accuracy and F1 on ID and OOD test sets. Seeds fixed for reproducibility.
