# Data provenance, authenticity and protocol notes

This file records **which real datasets** the reported numbers come from, how they were accessed, what the evaluation unit is, and what the reported protocol is. It does not replace the paper or the per-run records.

> **No synthetic data are used for any number in the nine main tables.** The `synthetic_smoke` / plugin-smoke runs are engineering checks only and are not part of the reported results. No representation-pretraining weights are used for the reported numbers.

## 1. Dataset sources

| Dataset | Task (classes) | Local snapshot | Official source / access |
|---|---|---|---|
| TUAB | 2-class abnormal/normal | `Abnormal/TUAB` | TUH EEG Corpus / TUH Abnormal EEG Corpus; registration via <https://isip.piconepress.com/projects/nedc/html/tuh_eeg/> |
| TUEV | 6-class event | `Event/TUEV` | TUH EEG Event Corpus 2.0.1; same TUH/NEDC access route |
| SEED | 3-class emotion | `Emotion/SEED dataset/Preprocessed_EEG` | SJTU BCMI SEED; license agreement via <https://bcmi.sjtu.edu.cn/home/seed/> |
| TDBrain | 2-class (healthy vs patient; multiple label definitions) | `TDBRAIN_Dataset_V3_1_Encr/TDBRAIN_Dataset_V3_1` | TDBRAIN V3.1; Brainclinics / Synapse; DOI <https://doi.org/10.1038/s41597-022-01409-z> |
| ADFTD | 2-class A/C in the paper protocol (88-subject dataset has A/F/C) | `ADFTD` | OpenNeuro ds004504; DOI <https://doi.org/10.3390/data8060095>; <https://openneuro.org/datasets/ds004504/versions/1.0.7> |
| BCIC-IV-2a | 4-class motor imagery | `Action/BNCI2014_001` | BCI Competition IV 2a (Graz); <https://bbci.de/competition/iv/download/> |
| Workload (Zyma) | 2-class rest vs mental arithmetic | `Mental load/eeg-during-mental-arithmetic-tasks-1.0.0` | PhysioNet `eegmat` 1.0.0; <https://physionet.org/content/eegmat/1.0.0/> |
| HMC | 5-class sleep staging | `hmc-sleep-staging-1.1/haaglanden-medisch-centrum-sleep-staging-database-1.1` | PhysioNet HMC sleep staging 1.1; DOI 10.13026/t79q-fr32; <https://physionet.org/content/hmc-sleep-staging/1.1/> |
| TUSL | 3-class background/slowing/seizure | `Epolepsy/TUSL/edf` | TUH EEG Slowing Corpus 2.0.1; same TUH/NEDC access route |

The local raw-data snapshot (file counts and sizes) is in [`raw-data-snapshot.md`](raw-data-snapshot.md); the nine local directory paths are in [`raw-data-paths.txt`](raw-data-paths.txt).

**Raw data are not included in this package.** Most datasets require registration, a license agreement, or controlled access. Do not redistribute raw signals, and do not publicly redistribute per-subject predictions/features until each dataset's terms are confirmed. The per-unit predictions in `results/nine/` are included for internal verification; treat them as **internal** until the license check is complete.

## 2. What each reported number is

The values below are the nine values printed in the paper's main tables. They are exact re-computations from `results/nine/<dataset>/predictions.jsonl` (`scripts/verify_reported_numbers.py`). Protocol fields follow the paper's appendix and the project's `notes/dataset-cards-2026-11-14.md`, `notes/metrics-full-2026-11-26.md`, and `notes/ours-numbers-audit-2026-11-17.md`.

| Dataset | Paper value (3 dp) | Full precision | n (unit) | Protocol |
|---|---:|---:|---:|---|
| TUAB | .846 | .8461 | 2,990 (recording) | full 5-fold OOF; includes 276 official test recordings |
| TUEV | .674 | .6737 | 112,237 (window) | full 5-fold OOF; includes 28,305 official test windows |
| SEED | .791 | .7911 | 675 (clip) | full 5-fold OOF over 15 subjects (incl. 4 E-test); transductive subject×session z |
| TDBrain | .850 | .8498 | 147 (subject) | fixed 70/30 development split, reused; healthy-vs-patient axis |
| ADFTD | .810 | .8099 | 65 (subject) | 65-subject A/C LOSO, development; no held-out test |
| BCIC-IV-2a | .585 | .5851 | 1,152 (trial) | pre-registered transductive test (EA + CORAL + self-training + LDA); test reused |
| Workload (Zyma) | .769 | .7690 | 290 (window) | pre-registered transductive test; test reused |
| HMC | .733 | .7334 | 23,871 (epoch) | one-shot test (CSBrain 100/25/26 split) |
| TUSL | .763 | .7625 | 299 (segment) | full patient-grouped LOSO, pooled OOF; includes 105 reserved test segments |

Machine-readable form: [`results/paper-values.json`](../results/paper-values.json).

**Important:** these are the values **as reported in the paper**, with the protocols above. Several are not held-out test scores (they are full-OOF, development, or transductive/reused-test values). The paper's appendix `tab_datasets` states the same protocols. If you quote a value, carry its protocol/qualifier with it. This package does not change the paper's numbers; it makes the underlying records and predictions available.

## 3. Per-dataset details (short form)

- **TUAB** — 2,990 recordings / 2,328 patients; 16 bipolar derivations; 10 s windows; features `all128` (bp + spectral shape); HGB classifier. The paper value is a recording-level full 5-fold OOF. The one-shot official-test value (`final_numbers.yaml`, 276 recordings) is `.8356`.
- **TUEV** — 112,237 windows; 16 bipolar; 5 s; morphology 224 + band/synchrony 166; `morph224 ⊕ morph2` equal-weight logreg. The paper value is window-level full 5-fold OOF. The one-shot final-test value is `.5546`.
- **SEED** — 675 clips / 15 subjects; 62 channels; 1 s segments; 310-D log bandpower + per-subject×session z + clip mean + LDA. The paper value is full 5-fold OOF and transductive; it includes the four E-test subjects.
- **TDBrain** — 147 test subjects in a fixed 70/30 split (490 cases); 26 EEG; 5-band tangent space + bandpower; selected logreg plan. Development split was reused; the axis is healthy-vs-patient, not the official MDD-vs-non-MDD definition (`.5601`).
- **ADFTD** — 65 A/C subjects; 1 s / 256 Hz; 5-band bandpower; within-subject z ⊕ raw mean; logreg; LOSO. Development LOSO, no held-out test.
- **BCIC-IV-2a** — A08–A09 (1,152 trials); 22 channels; EA + CORAL + self-training + LDA; pre-registered transductive test, reused.
- **Workload (Zyma)** — 290 windows from 10 test files (5 subjects); 19 EEG; 4 s/hop 2 s; per-subject centering + logreg; pre-registered transductive test, reused.
- **HMC** — 23,871 epochs (26 test patients); 4 EEG × 5 bands + EMG/EOG; HGB/logreg equal-weight; one-shot test under the CSBrain 100/25/26 split.
- **TUSL** — 299 segments / 38 patients; 8 longitudinal bipolar pairs × 5 bands; SVC(C=3); full patient-grouped LOSO, pooled OOF.

## 4. What is **not** included

- Raw EEG signals (hundreds of GB; licensed/controlled).
- Large feature/token caches (some local caches are hundreds of MB to GB; not needed to recompute the reported metrics from the included per-unit predictions).
- Pretrained model weights (the reported numbers use no representation pretraining).
- Agent session transcripts and credentials (agent metadata is included separately; no API keys or credentials are present).
- The dataset license texts. Before any public release, verify the license/DUA of each dataset and of derived per-subject outputs; the project's environment note tracks this as gap G8.
