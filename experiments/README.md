# EEG-Council: paper-reported experiments

This archive (packaged 2026-12-26) collects the material behind the paper's reported results. It is a strict, paper-reported subset: raw EEG recordings, pretrained weights, API keys and full agent transcripts are not included.

## What is included

- `results/nine/` — per-unit predictions, probabilities/decision scores and metrics for the nine main results (TUAB, TUEV, SEED, TDBrain, ADFTD, BCIC-IV-2a, Workload, HMC, TUSL).
- `results/source-runs/` — source-run evidence for those results and the ADFTD traceability case.
- `results/ablation/` — the SEED and TUSL candidate-space ablation.
- `results/paper-values.json` — the nine reported values with their protocol qualifiers.
- `docs/` — protocol, metric, audit, environment and agent notes.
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

Both pass: all 952 manifest-listed files match their SHA-256 checksums, and the nine reported values recompute exactly from `results/nine/<dataset>/predictions.jsonl`.

## Scope

The archive covers the nine main results, the ablation and the audit evidence. The packaged manuscript snapshot predates the later UBM baseline comparison, the channel-attribution heatmap and the new appendix, which are not part of this archive. Unreported development runs and variants were intentionally omitted.
