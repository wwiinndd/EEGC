# EEG-Council: paper-reported experiments

This archive (packaged 2026-12-26) collects the material behind the paper's reported results.

## What is included

- `results/nine/` — per-unit predictions, probabilities/decision scores and metrics for the nine main results (TUAB, TUEV, SEED, TDBrain, ADFTD, BCIC-IV-2a, Workload, HMC, TUSL).
- `results/source-runs/` — source-run evidence for those results and the ADFTD traceability case.
- `results/ablation/` — the SEED and TUSL candidate-space ablation.
- `results/paper-values.json` — the nine reported values with their protocol qualifiers.
- `data-provenance/` — dataset sources, splits and licence notes.
- `code/` — the DSH/analagent environment, role prompts, rules, candidate spaces, task cards, schemas and the numerical toolchain.
- `paper/` — the manuscript snapshot packaged with the archive (`paper/paper1-2col/`) and the figure-regeneration data and scripts (`paper/paper1-figure-regen/`).
- `scripts/` — manifest and reported-value verification; `EXPERIMENTS.md` maps items to files.

## Verification

Run from this directory:

```bash
python3 scripts/verify_manifest.py
python3 scripts/verify_reported_numbers.py
```

Both pass: all 921 manifest-listed files match their SHA-256 checksums, and the nine reported values recompute exactly from `results/nine/<dataset>/predictions.jsonl`.
