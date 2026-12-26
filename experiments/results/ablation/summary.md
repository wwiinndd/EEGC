# Ablation: knowledge space (K) vs generic space (G)

Datasets: SEED (5-fold grouped by subject, 675 clips) and TUSL (LOSO, 29 valid patients / 299 segments).

Selection: inner 3-fold grouped on the training set; outer test only for scoring/oracle.

K = task-card / round-specific knowledge space; G = generic union of normalisations/features/classifiers.


## Main metrics (OOF)

| Dataset | Arm | #plans | OOF BA | macro-F1 | κ | per-class recall | AUC | ECE |
|---|---|---:|---:|---:|---:|---|---:|---:|
| SEED | K | 7 | 0.7911 | 0.7921 | 0.6867 | [0.76, 0.724, 0.889] | 0.9267 | 0.1411 |
| SEED | G | 27 | 0.7956 | 0.7956 | 0.6933 | [0.751, 0.72, 0.916] | 0.9337 | 0.0551 |
| SEED | Fixed | 1 | 0.6874 | 0.6885 | 0.5311 | [0.627, 0.613, 0.822] | 0.859 | 0.2076 |
| TUSL | K | 18 | 0.7622 | 0.7519 | 0.6177 | [0.64, 0.768, 0.879] | — | — |
| TUSL | G | 60 | 0.7116 | 0.6908 | 0.5394 | [0.65, 0.606, 0.879] | 0.8699 | 0.0993 |
| TUSL | Fixed | 1 | 0.6965 | 0.6893 | 0.5200 | [0.63, 0.657, 0.803] | 0.821 | 0.2972 |

## Fold-mean / control arms

| Dataset | Arm | #plans | BA (fold mean ± sd) |
|---|---|---:|---:|
| SEED | K | 7 | 0.7911 ± 0.0341 |
| SEED | G | 27 | 0.7956 ± 0.0350 |
| SEED | Fixed | 1 | 0.6874 ± 0.0702 |
| SEED | Random | 20×5 | 0.7209 ± 0.0388 |
| SEED | Oracle | 27 | 0.8207 ± 0.0572 |
| TUSL | K | 18 | 0.6833 ± 0.2736 |
| TUSL | G | 60 | 0.6733 ± 0.2802 |
| TUSL | Fixed | 1 | 0.6570 ± 0.2051 |
| TUSL | Random | 20×5 | 0.5525 ± 0.1080 |
| TUSL | Oracle | 60 | 0.9353 ± 0.0932 |

## Selection diagnostics

| Dataset | Arm | oracle gap | mean rank | dev–test ρ |
|---|---|---:|---:|---:|
| SEED | K | 0.0296 | 3.6 | 0.709 |
| SEED | G | 0.0252 | 2.8 | 0.709 |
| SEED | Fixed | 0.1333 | — | — |
| TUSL | K | 0.2520 | 14.21 | 0.096 |
| TUSL | G | 0.2620 | 15.14 | 0.096 |
| TUSL | Fixed | 0.2783 | — | — |

## Notes

- SEED K = 7 pre-declared normalisation/aggregation variants; G = K + 20 clip-level variants (LDA/logreg/HGB/SVM) = 27.
- TUSL K = 18 plans (bipolar all-band / 5 single bands × {SVM C=3, LDA, logreg}); G = 60 plans (12 feature blocks × 5 classifiers).
- TUSL has 9 single-class LOSO folds excluded from fold means; OOF uses all 299 segments across valid folds.
- K AUC/ECE on TUSL are “—” (SVM decision scores, not calibrated probabilities); G/Fixed AUC/ECE are fold means.
- Oracle gap on TUSL is fold-level and inflated by tiny folds; use only as a loose upper bound.
- Random = 20 random plans × 5 seeds per fold, fold mean.

## Key findings

1. **Per-task selection is essential.** A single generic plan (all-band + logreg) is 10.4 pp (SEED) and 6.6 pp (TUSL) below K-selected; random plans are 7.0 pp / 21.0 pp below (fold mean). Fixed/random are not competitive.
2. **The knowledge space is sufficient.** K matches the 3–4× larger generic space G: SEED −0.4 pp, TUSL +1.0 pp fold mean; both paired CIs include 0. K evaluates 7 vs 27 plans (SEED) and 18 vs 60 plans (TUSL).
3. **The larger space does not add systematic accuracy.** On TUSL the nominal OOF gap (K .7622 vs G .7116, +5.05 pp) is driven by **one 46-segment fold** (fold 28: K .887 vs G .596; 46/265 × .292 ≈ .051). Excluding it, K≈G. G sometimes selects ExtraTrees/LDA on tiny inner folds and those plans fail on test; this is a variance cost, not evidence that K is more accurate.
4. **Dev selection reliability differs by dataset.** SEED: mean dev–test Spearman .709, K's selected plan ranks 3.6/27 on test. TUSL: mean ρ ≈ .096, K's selected plan ranks 14.2/60; the selected plan is stable (bip_all+SVM on 28/29 folds) but dev cannot reliably identify the best plan.
5. **Cost.** K uses 1/4–1/3 of the plans; the full ablation (all G plans × folds) took 167 s (SEED) / 614 s (TUSL). Per-arm selection cost scales with #plans.

## Caveats

- SEED: single 5-fold split; 15 subjects (11 G-dev + 4 original E-test); OOF is not a fresh test.
- TUSL: 9 single-class LOSO folds excluded from fold means; fold-level BA is noisy (1–46 segments per fold); OOF is the paper's metric.
- TUSL K AUC/ECE are “—” (SVM decision scores, not calibrated probabilities). SEED K has lower ECE (.141) than G (.055): LDA is overconfident; a calibration step is a separate issue.
- TUSL oracle gap (.252) is fold-level and inflated by tiny folds; do not interpret it as a selection gap.
