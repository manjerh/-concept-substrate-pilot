# Concept-Substrate Pilot (Reproducible)

This repository demonstrates a concept-centric, interpretable reasoning baseline with an in-distribution (ID) vs out-of-distribution (OOD) evaluation split. It is a lightweight, dependency-free artefact showing a transparent rule learner and a simple robustness signal under distribution shift.


## What this shows
- **Concept-centric features**: samples have explicit attributes (`color`, `shape`, `size`).  
- **Transparent rule**: a learned, human-readable rule (built from attribute-value predicates).  
- **Robustness signal**: ID vs OOD accuracy/F1 with a controlled distribution shift.  
- **Reproducibility**: fixed random seeds; standard-library only; metrics saved to disk.

## How to run
1. (Optional) Create a virtual environment (Python 3.9+).
2. From the repo root:
   ```bash
   python src/prepare_data.py
   python src/run_baselines.py
   ```
   or use the `Makefile`:
   ```bash
   make prepare
   make run
   ```

Outputs are written to:
- `results/metrics.json`
- `results/report.md`

## Files
- `src/prepare_data.py`: generates synthetic ID/OOD datasets under `data/`
- `src/run_baselines.py`: trains/evaluates a majority baseline and a greedy concept-rule learner
- `docs/technical_note.md`: short technical rationale
- `CITATION.cff`: citation metadata
- `LICENSE`: MIT
- `Makefile`: handy shortcuts for prepare/run/clean

## Cite
If you use this repository, please cite:

M A Shaikh (2025). *Concept-Substrate Pilot (Reproducible)* (Version 1.0.0). MIT License.  
Repository: https://github.com/manjerh/concept-substrate-pilot
