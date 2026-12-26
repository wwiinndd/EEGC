# EEG-Council — Experiment Environment

Status: public-artifact draft (2026-12-10)
Scope: the environment needed to reproduce the reported EEG-Council results.
Code/tools are released separately; raw EEG data and reference PDFs are **not** part of this artifact.

This document describes what was actually used, not an idealized setup. Known gaps are listed in §8.

---

## 0. At a glance

| Item | Value |
|---|---|
| Machine | Single workstation, `argonaut-Precision-7820-Tower` |
| OS | Ubuntu 26.04.1 LTS (kernel `7.0.0-48-generic`, x86_64) |
| CPU | Intel Xeon Silver 4215R @ 3.20 GHz, 16 vCPU (8 cores × 2 threads, 1 socket), 11 MiB L3 |
| RAM | 30 GiB, 2.0 GiB swap |
| GPU | NVIDIA Quadro RTX 4000, 8 GB, driver 580.196.07 |
| Storage | 938 GB root volume; separate 1.8 TB data volume (1.1 TB used) |
| Python | 3.14.8 (`.python-version` pins 3.14) |
| Package manager | uv 0.13.1 |
| Node.js | v24.21.0 |
| Agent harness | DeepSeek Harness (DSH); paper runs used 0.2.1-rc.5, 0.2.2-rc.1, 0.2.2-rc.3; current checkout verifies on 0.2.2-rc.5 |
| Model | `deepseek-official` / `deepseek-flash` (DeepSeek-V4.1-Flash) |
| Reported results | CPU-only, from cached features; GPU only for side DL experiments not used in the paper |

The reported numbers in the main tables do **not** use PyTorch, CUDA, or pretrained weights. They are computed by the Python numeric layer from cached features; the DL environment exists only for the separate arm-D representation experiments.

---

## 1. Hardware

```
CPU          Intel(R) Xeon(R) Silver 4215R CPU @ 3.20GHz
             16 logical CPUs / 8 physical cores / 2 threads per core / 1 socket
             L1d 256 KiB, L2 8 MiB, L3 11 MiB
Memory       30 GiB RAM, 2.0 GiB swap
GPU          NVIDIA Quadro RTX 4000, 8192 MiB, driver 580.196.07
Disk         /dev/nvme0n1p2 938G, 120G used (root)
             /dev/sda2 1.8T, 1.1T used (raw EEG data volume)
OS           Ubuntu 26.04.1 LTS, kernel 7.0.0-48-generic
```

The machine is a single workstation. No cluster, no multi-node run, and no GPU parallelism is involved in the reported results. Multi-process runs consume more core-hours than the wall-clock numbers below, but the paper reports wall-clock only.

---

## 2. Host toolchain

| Tool | Version | Purpose |
|---|---|---|
| Ubuntu | 26.04.1 LTS | host OS |
| kernel | 7.0.0-48-generic | host kernel |
| Python | 3.14.8 | all Python environments |
| uv | 0.13.1 | environment and lockfile management |
| Node.js | v24.21.0 | DSH and plugin packages |
| DSH | 0.2.2-rc.5 (verified); paper runs 0.2.1-rc.5 / 0.2.2-rc.1 / 0.2.2-rc.3 | agent harness |
| Git | 2.53.0 | source control |
| pdfTeX | TeX Live 2026 | paper build |
| BibTeX | 0.99e (TeX Live 2026) | bibliography |

The DSH version is not a single constant across the paper: different runs were produced under three release candidates. The exact version is recorded in `runs/<run_id>/meta.json` for plugin-orchestrated runs. For direct numeric runs (no `meta.json`), the DSH version is not applicable because no agent session was involved.

---

## 3. Python environments

Three isolated environments are used. They are deliberately separate so that the numeric layer cannot silently depend on the DL stack.

| Environment | Path | Purpose | Lock file |
|---|---|---|---|
| Root / tooling | `.venv` | schema checks, repository tools, tests | `uv.lock` |
| Numeric analysis | `.venv-analysis` | feature extraction, metrics, figures | **none** (see §8) |
| DL side experiments | `.venv-dl` | frozen encoders, linear probes | `dl-env/uv.lock` |

### 3.1 Root environment (`.venv`)

Created with `uv sync` (or `uv sync --extra dev`). Key versions:

```
Python 3.14.8
numpy 2.5.4
scipy 1.18.1
scikit-learn 1.9.1
pandas 3.0.6
mne 1.13.2
matplotlib 3.11.2
joblib 1.6.0
jsonschema 4.26.0
PyYAML 6.0.3
pytest 9.1.1
edfio 0.4.18
```

`pyproject.toml` declares the heavy science stack as an optional `science` group; the root environment is intended for tooling and contract checks, not for the analysis itself.

### 3.2 Numeric analysis environment (`.venv-analysis`)

This is the environment that produced the reported features and metrics. Key versions:

```
Python 3.14.8
numpy 2.5.4
scipy 1.18.1
scikit-learn 1.9.1
mne 1.13.2
matplotlib 3.11.2
joblib 1.6.0
edfio 0.4.18
pandas: not installed
```

It contains no PyTorch/CUDA. Its package set is close to the root environment but is **not** derived from `uv.lock`; this is the main reproducibility gap (§8, G1). A version-pin snapshot is included as `analysis-requirements.txt` (generated with `uv pip freeze`, not hash-locked).

### 3.3 DL environment (`.venv-dl`)

Created with `uv sync --project dl-env` (setting `UV_PROJECT_ENVIRONMENT` to `.venv-dl`). Key versions:

```
Python 3.14.8
torch 2.9.1 (CUDA 12.8 wheel; import string 2.9.1+cu128)
torchaudio 2.9.1
braindecode 2.0.0
huggingface_hub 1.4.0
safetensors 0.7.0
numpy 2.5.4
scipy 1.18.1
scikit-learn 1.9.1
mne 1.13.2
edfio 0.4.18
pandas 3.1.1
```

`dl-env/uv.lock` pins the full dependency graph with hashes. `make dl-env-check` verifies torch/CUDA/braindecode, weights, and a forward-pass shape.

> The paper's reported numbers do **not** depend on this environment. It is included because the repository contains arm-D experiments and the paper's cost discussion references them.

---

## 4. Agent layer (DSH + `analagent`)

### 4.1 Profile

The agent experiments run under an isolated DSH home and the `analagent` profile:

```
profile name      analagent
base profile      headless
patch             dsh-env/profile.patch.yml
patch sha256      209c5aa132ddc7dcd644db8ea017cc340afcd12cc8afa11ecb3541f098277c7a
bundle patch      plugins/packages/analagent-bundle/cordis.patch.yml
bundle sha256     e9289d060703caecbe9d1c4d27c4253dbc4bed606d4ff5668ccd1d55b6e8865e
```

Setup:

```bash
DSH_HOME=$PWD/.dsh-home ./dsh-env/bootstrap.sh
make verify-plugin-env
```

`bootstrap.sh` creates an isolated `DSH_HOME`, installs the profile patch, links the four plugin packages, and merges the bundle patch. It does not copy or store credentials.

Of the roughly 550 run directories in the repository, only 33 contain `meta.json` (the plugin-orchestrated subset). The remaining runs are direct numeric, diagnostic, or auxiliary runs; they do not carry a DSH/model record. This is the main reason the environment document distinguishes plugin runs from direct runs in §5.

### 4.2 Plugin packages

| Package | Role |
|---|---|
| `@analagent/core` | spec → run directory; command/role/plan/report/vote/asset steps; built-in five role prompts |
| `@analagent/assets` | `asset_bundle/v1` canonical hashing and validation |
| `@analagent/corpus` | offline corpus index queries |
| `@analagent/eval` | calls existing gate/metric tools |
| `@analagent/bundle` | install unit (bundle patch) |

Peer dependencies (from `@analagent/core`):

```
@deepseek-ai/cordis    ~4.0.5
@deepseek-ai/dsh-tools >=0.2.1-rc.5 <0.3.0
```

The packages are currently installed with `pnpm link` from the local monorepo, not from a published npm tarball or registry. See §8, G4.

### 4.3 Roles and prompts

Five roles share the same model, temperature, tool set, context setting, and permission. The only intended difference is the prompt:

| Role | Responsibility | Prompt SHA-256 (from manifest) |
|---|---|---|
| `captain` | decompose goal, produce/validate `plan.json`, decide call order | `28a39f691ef91c950be88e138099407931f2eed236f7ddbb11d2a84ef5a4d4d3` |
| `carpenter` | build assets (skill/tool/knowledge) with tests, provenance, license | `1f5385da9179dd0ff1a4e6f7301a885760cd0ffd7adae55a6ef2941e945cb069` |
| `sailor0` | execute analysis, produce candidate report and evidence pointers | `650cd6255031bd1014dac80c5e2d044257a7f77976bce579c3738088f43a1e96` |
| `sailor1` | independent review (evidence view), produce `verdict.json` | `eefa899c11d9159b366e21b7d382742f7755d90f91a66eca282625659d126105` |
| `sailor2` | independent review (method view), produce `verdict.json` | `cd436dad95d8f7af8eaf6b2e47ece76dfd930ebc01fe7939193f32b1bd81341f` |

Paper names map to code ids as: Coordinator = `captain`, Asset Builder = `carpenter`, Analyst = `sailor0`, Evidence Auditor = `sailor1`, Method Auditor = `sailor2`.

### 4.4 Model and execution settings

| Setting | Value |
|---|---|
| provider | `deepseek-official` |
| model | `deepseek-flash` (DeepSeek-V4.1-Flash) |
| temperature | model default (not overridden; `null` in run metadata) |
| context | model default; no extra cap |
| tools mode | `native` (PTC disabled) |
| permission | `workspace-write` |
| session | one cold session per role (no warm continuation in the main MVE) |
| role cwd | `runs/<run_id>/roles/<role>/` |
| budget cap | none; only actual consumption is recorded |
| credentials | injected via `DEEPSEEK_API_KEY` or read-only from `~/.dsh/.credentials.yaml`; never copied into the repo |

Because no budget cap is imposed, the paper does **not** claim that compared arms received equal budgets or equal token counts. Cost comparisons are descriptive, not budget-matched.

### 4.5 Sandbox boundary

The plugin is host code, not a security sandbox. The environment uses `workspace-write` and keeps data/assets read-only outside the role cwd, but it does not claim isolation from a malicious plugin. Only pinned, reviewed plugin packages should be installed.

---

## 5. Run record contract

A plugin-orchestrated run is a directory under `runs/<run_id>/`. The authoritative schema is `analagent/plugin-run/v1`; the trace contract is `docs/analagent/03-trace.md`.

Core files:

```
runs/<run_id>/
  meta.json               # run conditions, DSH/Node/model versions, input hashes, code commit
  plan.json               # captain output, plan schema
  splits.json             # frozen split assignment
  transcript.jsonl        # append-only messages/tool calls
  predictions.jsonl       # per-unit predictions
  null_distribution.json  # permutation null, when applicable
  report.json             # report.v2, written only after the vote gate passes
  report.md               # generated from report.json
  verdicts/               # per-reviewer structured verdicts
  metrics.json            # calls/tokens/wall-clock/failures
  timing.json             # run_timing/v1: start/end, wall clock, milestones, quality
  artifacts/              # figures, tables, intermediate evidence
```

Environment-related fields in `meta.json`:

- `dsh_version`, `node_version`, `profile`
- `tools_mode`, `permission_mode`, `session_lifespan`
- `model.provider`, `model.model`, `model.temperature`
- `budget.max_tool_calls`, `budget.max_revision_rounds`
- `inputs.*.sha256` for spec, split manifests, rules, assets
- `inputs.code.commit` and `inputs.code.dirty`

Checks:

```bash
make verify-plugin-env
make verify-plugin-run RUN=runs/<run_id>
make verify-run-timings
```

Important distinction:

- **Plugin-orchestrated runs** have `meta.json` and therefore record the agent environment.
- **Direct numeric runs** (for example, `runs/exp219-adftd-spatial-20261117`) have `arm.json` and `timing.json` but no `meta.json`; they do not record DSH/model versions because no agent session was involved. The exact numeric environment for these runs is only the Python layer.

`meta.json` also records absolute workspace paths and, in some historical runs, `dirty: true` for the code commit. These fields must be sanitized before public release; they are not secrets, but they leak local paths and unreproducible working-tree state.

---

## 6. Data environment

Nine public datasets are used: TUAB, TUEV, SEED, TDBrain, ADFTD, BCIC-IV-2a, Workload (Zyma), HMC, TUSL. Raw data are **not** redistributed. The artifact contains only:

- dataset metadata and split manifests (`data/dataset_task_map.yaml`, `data/subsets/*.json`)
- preprocessing parameters and frozen method priors (`pipelines/primitives.manifest.yaml`; 18-plan candidate space, `candidate_space_hash e1fc0090…`)
- task cards (`experiments/EXP-210-arm-t-tuning/items/task_cards/*.yaml`)
- candidate spaces (`spaces/*.yaml`; global space plus per-task spaces)
- license notes to be completed before release

| Dataset | Task | Evaluation unit | Chance | Raw data |
|---|---|---|---|---|
| TUAB | 2-class abnormal/normal | recording | .500 | TUH EEG Corpus; external access |
| TUEV | 6-class event | 5 s window | .167 | TUH EEG Event Corpus; external access |
| SEED | 3-class emotion | clip | .333 | official SEED release; external access |
| TDBrain | 2-class (four label definitions) | subject | .500 | TDBrain; external access |
| ADFTD | 2-class A/C (paper protocol) | subject | .500 | ADFTD; external access |
| BCIC-IV-2a | 4-class motor imagery | trial | .250 | BNCI Horizon 2020; external access |
| Workload (Zyma) | 2-class rest/arithmetic | window | .500 | PhysioNet `eegmat`; external access |
| HMC | 5-class sleep staging | 30 s epoch | .200 | PhysioNet HMC; external access |
| TUSL | 3-class background/slow/seizure | segment | .333 | TUH EEG Slowing Corpus; external access |

No dataset is bundled. Each has its own license or data-use agreement; do not redistribute raw signals, subject-level derived features, or per-subject predictions unless the dataset's terms explicitly allow it. A per-dataset license table must be completed before the public release.

Storage context: the data volume holds roughly 1.1 TB of raw EEG data (including datasets beyond the nine used in the paper; do not infer the nine-dataset size from this figure). Cached features used by the reported numeric runs are much smaller but are not part of the minimal artifact.

---

## 7. Reproduction outline

### 7.1 Host and Python

```bash
# uv 0.13.1 and Python 3.14.x are required.
uv sync --extra dev
.venv/bin/python --version        # 3.14.8
```

### 7.2 DL environment (optional; not needed for the paper's main numbers)

```bash
UV_PROJECT_ENVIRONMENT=$PWD/.venv-dl uv sync --project dl-env
make dl-env-check
```

### 7.3 Agent environment (optional; needed for the audit/agent replay, not for numeric reproduction)

```bash
DSH_HOME=$PWD/.dsh-home ./dsh-env/bootstrap.sh
make verify-plugin-env
```

The agent layer requires DSH and an API credential. Numeric reproduction does not.

### 7.4 Verification

```bash
make verify-plugin-env       # manifest/patch/prompt/plugin hashes and dsh/node versions
make verify-plugin-run RUN=runs/<run_id>
make verify-run-timings      # timing.json coverage and self-consistency
make verify-space            # candidate spaces and primitive manifest hashes
make verify-final-numbers    # numeric registry consistency
make verify-figures          # figures are consistent with the registry
```

A one-command synthetic demo that requires no restricted data is **not yet present**; it should be added before public release.

### 7.5 Cost/time context

The wall-clock accounting on 2026-11-17: 235 runs had complete experiment notes, 77 recorded a wall-clock duration. The 46 recorded runs on the nine datasets total 7.83 h; adding plugins, figures, and audits gives 10.55 h. These are single-machine wall-clock times, exclude human design and agent planning, and are a lower bound on machine time. They are not CPU-hours and not comparable to GPU-hours.

---

## 8. Known gaps and honest notes

**G1 — no lock file for the numeric environment.**
`.venv-analysis` is the environment that produced the reported numbers, but it has no `uv.lock`/`pip freeze` equivalent with hashes. A version snapshot is included as `analysis-requirements.txt`, but a fresh install could still resolve differently. This is the highest-priority fix before claiming full reproducibility. (`TODO-ENV-5` in `docs/ENVIRONMENT.md`.)

**G2 — direct runs do not record the agent environment.**
Only plugin-orchestrated runs have `meta.json` with `dsh_version`, model, roles, and permission. Direct numeric runs (e.g. `exp219-adftd-spatial-20261117`) have only `arm.json` and `timing.json`. This is expected—no agent is involved—but it means the paper's sentence "the DSH version is recorded in every run's metadata" is too strong and should be scoped to plugin runs.

**G3 — DSH version drift is real.**
The paper's runs span 0.2.1-rc.5, 0.2.2-rc.1, and 0.2.2-rc.3. `dsh-env/manifest.yaml` declares 0.2.2-rc.1 and a compatible range `>=0.2.1-rc.5 <0.3.0`; the current checkout verifies on 0.2.2-rc.5. The gate checks the range, not an exact version, so exact-version reproduction requires reading each run's `meta.json`.

Observed distribution across the 33 `meta.json` runs: 19 on 0.2.2-rc.1, 7 on 0.2.1-rc.5, 1 on 0.2.2-rc.3, and 6 with no `dsh_version` recorded. The three versions named in the paper are real, but they are not uniformly recorded.

**G4 — plugin installation is not a release artifact yet.**
Plugins are installed with `pnpm link` from the local monorepo. There is no published tarball or registry entry. Reproducing the agent layer currently requires the repository checkout and `dsh-env/bootstrap.sh`; this is tracked as `T-093`.

**G5 — paths and dirty commits in run metadata.**
`meta.json` contains absolute paths under `/home/argonaut/WeeklyRepo` and some runs record `dirty: true`. Sanitize before release: replace the workspace root with a relative placeholder, and either pin a commit or mark the run as non-reproducible from a clean checkout.

**G6 — wall-clock only.**
`timing.json` records wall clock, not CPU-hours. Some historical timings are `derived` from filesystem birth/mtime and are not summable with `measured` runs. The paper uses them only as lower-bound context.

**G7 — GPU is not used for the reported numbers.**
The Quadro RTX 4000 and the `.venv-dl` stack are for side DL experiments. The main table numbers are CPU-only from cached features. A reproduction claim should not require a GPU.

**G8 — data licenses are not yet verified.**
No raw data are redistributed. A per-dataset license/DUA table must be completed before publishing any derived artifacts (including per-subject predictions or features). Until then, treat all data as "access external, no redistribution".

**G9 — no equal-budget claim.**
DSH imposes no token/tool-call budget; only actual consumption is recorded. Do not describe the arms as budget-matched.

---

## 9. Machine-readable manifest

See `release/environment/environment.yaml` for the same facts in a form suitable for release checks. It is a snapshot of this machine and the current checkout; the authoritative per-run source is each run's `meta.json`/`arm.json`/`timing.json`.

`release/environment/files.sha256` pins the environment-definition files (Python pins, lock files, DSH manifest/profile/roles, plugin package manifests, primitives, candidate spaces, task cards, and the analysis snapshot). Verify from the repository root with:

```bash
sha256sum -c release/environment/files.sha256
```

---

## 10. What is deliberately not included

- Raw EEG recordings (`.edf`, `.bdf`, `.set`, `.mat`, `.npy`) and subject-level features.
- API keys, credentials, `.dsh-home`, `.agent-teams`, session logs.
- Reference PDFs (`refs/**/*.pdf`) and corpus PDFs (`corpus/raw/*.pdf`).
- Large feature caches and DL window tensors under `runs/`.
- Internal notes, weekly reports, `HANDOFF.md`, `TODO.md`, and unrelated `studio/` application code.
