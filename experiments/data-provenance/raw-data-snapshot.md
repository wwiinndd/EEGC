# Raw-data snapshot (2026-12-23)

> Local `DataDisk` snapshot taken while packaging. Raw EEG is **not** included in this bundle. 
> Counts/sizes are filesystem facts for the dataset directories; they are not claims that every file entered every run. 
> The exact split and unit used by each reported number are in the paper and in `data-provenance/DATA-PROVENANCE.md`. 

| Dataset | Local path under `/home/argonaut/DataDisk` | Files | Size | Source / access |
|---|---|---:|---:|---|
| TUAB | `Abnormal/TUAB` | 412,450 | 157G | TUH EEG Corpus / TUH Abnormal EEG Corpus (registered access) |
| TUEV | `Event/TUEV` | 250,536 | 47G | TUH EEG Event Corpus 2.0.1 (registered access) |
| SEED | `Emotion/SEED dataset/Preprocessed_EEG` | 46 | 7.0G | SJTU BCMI SEED (license agreement) |
| TDBrain | `TDBRAIN_Dataset_V3_1_Encr/TDBRAIN_Dataset_V3_1` | 9,215 | 19G | TDBRAIN V3.1 (encrypted distribution; Brainclinics/Synapse) |
| ADFTD | `ADFTD` | 359 | 5.4G | OpenNeuro ds004504 (BIDS; ADFTD) |
| BCIC-IV-2a | `Action/BNCI2014_001` | 3 | 872M | BCI Competition IV 2a / BNCI2014-001 (Graz) |
| Workload (Zyma) | `Mental load/eeg-during-mental-arithmetic-tasks-1.0.0` | 76 | 176M | PhysioNet eegmat 1.0.0 |
| HMC | `hmc-sleep-staging-1.1/haaglanden-medisch-centrum-sleep-staging-database-1.1` | 458 | 16G | PhysioNet HMC sleep staging 1.1 |
| TUSL | `Epolepsy/TUSL/edf` | 1,648 | 1.6G | TUH EEG Slowing Corpus 2.0.1 (registered access) |

These are the local copies used by the project; no synthetic signals were substituted. Only the per-unit predictions and metrics derived from them are redistributed in this package.
