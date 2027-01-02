# `herg-uncertainty-ivive` — Uncertainty-Aware Kv11.1 (hERG) Cardiotoxicity Screening & FDA CiPA IVIVE Bridge

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)[![Release](https://img.shields.io/badge/Release-v1.1.0-blue)](https://github.com/david-albrecht-phd/herg-uncertainty-ivive/releases)
[![Workflow](https://img.shields.io/badge/Workflow-Human--Directed_AI_%2B_Adversarial_Audit-teal.svg)](#development-workflow--ai-transparency)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25810561.svg)](https://doi.org/10.5281/zenodo.25810561)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://herg-uncertainty-ivive.streamlit.app/)

> **Research, Educational, and Methodological Use Only — Not a Medical Device (SaMD):** This software, associated machine learning models, and documentation are provided strictly as an open-source preclinical research prototype and methodological benchmark ("AS IS", without warranty of any kind, per Apache License 2.0 Sections 7–8). It is **not** a Software as a Medical Device (SaMD), is **not** validated or cleared by the FDA, EMA, or any regulatory authority, and must **not** be used for clinical diagnosis, patient care, medical decision-making, or standalone regulatory IND/NDA submissions. All outputs are computational hypotheses requiring independent experimental and domain-expert verification; users assume sole responsibility for any downstream use.
> 
> **Research Question & Translational Impact:** Standard 2D hERG classifiers optimize headline AUROC while failing two real-world drug-discovery tests: they produce overconfident errors on novel chemical scaffolds, and they flag clinically safe multi-channel drugs like **verapamil** and **ranolazine** as cardiotoxic false alarms. This project separates those two distinct pharmacology problems into an audited, zero-leakage two-stage pipeline: **(Stage A)** mechanistic Kv11.1 pore-binding ML paired with **MAPIE Marginal and Mondrian conformal abstention** and **Tanimoto applicability-domain gating**, followed by **(Stage B)** an illustrative **12-drug FDA CiPA multi-channel IVIVE bridge** integrating unbound exposure (`Cmax,free`) and counterbalancing `Cav1.2` / `Nav1.5-late` Hill curves.

---

<details>
<summary><strong>Glossary of Pharmacology &amp; Machine Learning Terms (Click to Expand)</strong></summary>

#### Safety Pharmacology, Electrophysiology & Cheminformatics

| Term / Acronym | Plain-English Meaning |
| :--- | :--- |
| **hERG (K<sub>v</sub>11.1 / I<sub>Kr</sub>)** | A cardiac potassium channel that repolarizes ("resets") heart muscle cells after each beat; blocking it delays electrical recovery (QT prolongation). |
| **IC<sub>50</sub>** | Half-maximal inhibitory concentration—the drug concentration that blocks 50% of channel current in a patch-clamp assay (lower IC<sub>50</sub> = more potent blocker; TDC labels compounds with IC<sub>50</sub> &lt; 10 μM as blockers). |
| **TdP (Torsades de Pointes)** | A rare, potentially fatal polymorphic ventricular arrhythmia triggered when unopposed hERG block delays cardiac repolarization. |
| **IVIVE** | *In Vitro–to–In Vivo Extrapolation*—translating lab dish measurements (like patch-clamp IC<sub>50</sub>) into human clinical risk by accounting for real unbound drug exposure. |
| **C<sub>max,free</sub>** | Peak *unbound* (free, active) drug concentration in human blood plasma at therapeutic doses; only unbound drug can access the cardiac channel. |
| **Redfern Safety Margin** | Ratio of in vitro hERG potency to clinical free exposure (IC<sub>50,hERG</sub> / C<sub>max,free</sub>); historically, a ≥ 30× margin separates most safe drugs from torsadogens. |
| **FDA CiPA & MICE** | *Comprehensive in Vitro Proarrhythmia Assay* & *Multiple Ion Channel Effects*—the regulatory paradigm showing that blocking inward calcium (Ca<sub>v</sub>1.2) or late sodium (Na<sub>v</sub>1.5-late) currents offsets hERG block, rescuing safe drugs like verapamil and ranolazine. |
| **LogP / TPSA / MolMR** | Core 2D physicochemical descriptors: lipophilicity (`LogP`, fat solubility), topological polar surface area (`TPSA`, polarity), and molar refractivity (`MolMR`, steric bulk/polarizability). |
| **PAINS** | *Pan-Assay Interference Compounds*—chemical substructures known to trigger false assay signals across screens. |
| **Bemis–Murcko Scaffold** | The core ring-and-linker backbone of a molecule; splitting data by scaffold ensures the model is tested strictly on novel chemical series it has never seen. |
| **T<sub>max</sub> (Tanimoto Similarity)** | Structural similarity (`0` to `1`) between a test molecule and its closest neighbor in the training set; molecules below `0.30` are Out-of-Domain (OOD). |
| **InChIKey** | A standardized, fixed-length chemical identifier hash used to catch exact duplicate molecules across different datasets regardless of how their SMILES strings are drawn. |

#### Machine Learning, Calibration & Uncertainty Quantification

| Term / Acronym | Plain-English Meaning |
| :--- | :--- |
| **ROC-AUC** | *Area Under the Receiver Operating Characteristic Curve* (`0.5` = random coin flip, `1.0` = perfect ranking); measures how well the model ranks blockers above non-blockers across all cutoffs. |
| **PR-AUC** | *Area Under the Precision–Recall Curve*; more informative than ROC-AUC on imbalanced datasets because it focuses on accurately identifying the positive (blocker) class. |
| **MCC** | *Matthews Correlation Coefficient* (`-1` to `+1`, `0` = random); a strict balanced summary of all four confusion-matrix cells (TP, TN, FP, FN) at a fixed cutoff (here `p ≥ 0.50`). |
| **Brier Score** | Mean squared error of predicted probabilities (`0` = perfect, lower is better); penalizes confident wrong predictions. |
| **ECE** | *Expected Calibration Error*; average gap between a model's predicted blocker percentage (e.g., 80%) and how often those drugs are actually blockers in reality. |
| **CV & OOF** | *Cross-Validation* & *Out-of-Fold* predictions—evaluating models strictly on held-out folds inside the training set so no test data leaks during development. |
| **Conformal Prediction (MAPIE / LAC)** | A distribution-free framework wrapping any classifier to output prediction sets (`{0}`, `{1}`, or `{0,1}`) with finite-sample coverage guarantees using a separate calibration set (`cal_val`). *LAC* (*Least Ambiguous Set-Valued Classifier*) uses `1 − P(class)` as its uncertainty score. |
| **Mondrian Conformal** | Class-conditional conformal prediction that computes separate uncertainty cutoffs for safe drugs (`Y=0`) and blockers (`Y=1`) to prevent minority-class undercoverage. |
| **Abstention (`{0,1}`)** | When the model's uncertainty exceeds its conformal budget and it outputs *both* labels—explicitly saying *"I don't know; run patch-clamp"* instead of guessing. |
| **TreeSHAP** | Exact game-theoretic feature attribution for tree models showing how much each descriptor pushed an individual drug's predicted probability up (`+`) or down (`-`). |
| **Y-Randomization** | A negative control that shuffles the true labels (`Y`) before training; a leak-free pipeline must collapse to random chance (`ROC-AUC ≈ 0.50`). |
| **Clopper–Pearson 95% CI** | Exact statistical confidence interval for small-sample proportions (used on our 12-drug CiPA reference panel to avoid overstating `8/8` or `4/4` ratios). |
| **SHA-256 Hash** | A cryptographic digital fingerprint sealing the train, calibration, and test CSV files so any accidental edit is detected immediately. |

</details>

## Governance & Spent-Test Declaration

> **TEST SET PERMANENTLY SPENT (`v1.0.0`):** `herg_test_sealed.csv` (`n = 92` compounds, 53 unseen 2D Bemis–Murcko scaffolds, SHA-256 `fa1d846a429801a8...`) was unsealed **exactly once** under a pre-registered protocol (`Kv11_Desc + RandomForest`, `Raw_RF` probabilities, `p >= 0.50`, 90% conformal target). No post-unblinding tuning, threshold adjustment, or comparator switching was performed, and this test split is now **permanently retired**. See [`CONTEXT_OF_USE.md`](CONTEXT_OF_USE.md) for the full regulatory-style Model Card.

---

## Executive Scorecard (Zero-Overlap Scaffold Split, `n = 607` Curated Compounds)

### 1. Data Curation & SHA-256 Vault Splits (`Notebook 01`)
655 raw rows from the TDC `hERG` mirror (`scikit-fingerprints/TDC_herg`) were audited non-destructively via RDKit salt-stripping, uncharging, tautomer verification (`0` cross-split collisions), and conservative removal of all 9 conflicting-label canonical SMILES groups (`18` rows), yielding **607 unique compounds** (414 blockers / `68.2%`, 193 non-blockers / `31.8%`) partitioned into zero-overlap 2D Bemis–Murcko scaffold splits:

| Split | Compounds (`n`) | Unique 2D Scaffolds | Blocker Rate (`Y=1`) | Role & Firewall Status | SHA-256 Prefix |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`herg_train.csv`** | 424 | 253 | 68.6% | Feature engineering, 5-fold scaffold CV, tuning, calibration selection, training diagnostics | `e19f02bc4327b7b4...` |
| **`herg_cal_val.csv`** | 91 | 61 | 64.8% | Reserved **exclusively** for MAPIE Marginal & Mondrian conformal quantiles (never tuned on) | `4d18f1baf40bb254...` |
| **`herg_test_sealed.csv`** | 92 | 53 | 69.6% | One-time sealed exam under pre-registered protocol (**permanently spent at `v1.0.0`**) | `fa1d846a429801a8...` |

*Chemotype Quarantine Caveat:* Oversized generic bins (`c1ccccc1`, `n=30`; `ACYCLIC_NO_RING`, `n=17`; 7.7% of data) were pinned strictly to `train` to prevent bucket dominance. Consequently, the model is **uncalibrated and unevaluated** on monocyclic phenyl and acyclic chemotypes. *Comparability Caveat:* Because this is a single denoised split (`607` vs. `648` raw drugs, `n_test=92`) with generic buckets quarantined, scores are **not** directly leaderboard-comparable to TDC's 5-seed 648-drug benchmark.

![Figure 1: Scaffold Split & Tanimoto Shift Audit](results/figures/fig01_split_balance_and_tanimoto_shift.png)


---

### 2. Why Classical Mechanistic Features Beat Pure Fingerprints at `n = 424` (`Notebook 02`)
Across 5-fold `StratifiedGroupKFold` scaffold CV (`0` shared scaffolds per fold; scalers fit strictly inside `Pipeline`), replacing 2,048 chirality-aware Morgan fingerprint bits with **26 mechanistic Kv11.1 pore-binding, ADME, and PAINS descriptors** (`src/features.py`) boosted novel-scaffold ROC-AUC by **`+0.0669`** (`0.8238 -> 0.8907`):

- **Baseline (`Morgan_FP + LogReg_L2`):** ROC-AUC `0.8238 ± 0.0594` | PR-AUC `0.9186` | MCC `0.4646` | Brier `0.1495`
- **Locked Champion (`Kv11_Desc + RandomForest`, 500 trees, `max_depth=10`, `min_samples_leaf=2`):** ROC-AUC **`0.8907 ± 0.0404`** (OOF `0.8930`) | PR-AUC **`0.9513`** | MCC **`0.6016`** | Brier **`0.1204`**
- **Conditional Soft-Blend Rule:** A 50/50 `RF + XGBoost` probability blend scored `0.8884 ± 0.0416` (did not beat RF alone), so the simpler single Random Forest was retained.
- **Negative & Overfitting Controls:** 10-seed **Y-randomization** collapsed cleanly to chance (`ROC-AUC = 0.5039 ± 0.0245`, `MCC = 0.0334 ± 0.0781`). Whole-scaffold **learning curves** rose monotonically (`0.8598 -> 0.8907`, `+0.0166` from 60% to 100% of scaffolds, proving the model is data-limited), RF **tree-count curves** plateaued from 200 to 500 trees (`val log-loss = 0.3798`), and XGBoost **boosting curves** showed negligible late-round drift (`+0.0034`).

*Why No Deep GNN or Foundation Model at `n = 424`?* Recent 2024–2026 cheminformatics audits (e.g., Koleiev et al., 2026 *JCIM*) demonstrate that engineered descriptors + tree ensembles match or outperform molecular foundation models (`MolE`: `0.835`) on small scaffold splits while avoiding pretraining test-set contamination.

![Figure 2: Scaffold-CV Progression & Top-15 Feature Contributions](results/figures/fig02_cv_ladder_and_feature_contributions.png)

![Figure 2B: Mandatory Training Diagnostics — Learning & Convergence Curves](results/figures/fig02b_learning_and_convergence_curves.png)

---

### 3. One-Time Sealed Test Exam, Conformal Safety Paradox & Applicability Domain (`Notebook 03`)

#### Sealed Test Scorecard (`n = 92`, 53 Unseen Scaffolds, 2,000 Bootstrap Resamples)
| Model | ROC-AUC (95% CI) | PR-AUC (95% CI) | MCC @ `p>=0.50` (95% CI) | Brier (95% CI) | ECE |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **CHAMPION: `Kv11_Desc + RF` (Compound CI)** | **0.8566** `[0.7678, 0.9322]` | **0.9300** `[0.8698, 0.9743]` | **0.4098** `[0.1933, 0.6033]` | **0.1459** `[0.1038, 0.1937]` | **0.0895** |
| **CHAMPION (Scaffold-Cluster CI)** | **0.8566** `[0.7302, 0.9409]` | **0.9300** `[0.8251, 0.9797]` | **0.4098** `[0.0966, 0.6135]` | **0.1459** `[0.0904, 0.2183]` | **0.0895** |
| Baseline: `Morgan_FP + LogReg_L2` | 0.7640 `[0.6364, 0.8769]` | 0.8436 `[0.7360, 0.9370]` | 0.5394 `[0.3438, 0.7119]` | 0.1619 `[0.1115, 0.2178]` | 0.1331 |
| Comparator: `Kv11_Desc + XGBoost` | 0.8382 `[0.7379, 0.9240]` | 0.9001 `[0.8095, 0.9699]` | 0.4777 `[0.2699, 0.6589]` | 0.1521 `[0.1031, 0.2067]` | 0.0988 |
| Comparator: `Kv11_Desc + LogReg_L2` | 0.8343 `[0.7407, 0.9158]` | 0.9211 `[0.8611, 0.9647]` | 0.4777 `[0.2730, 0.6589]` | 0.1597 `[0.1161, 0.2091]` | 0.1309 |
| Comparator: `Combined + RF` (Chiral)* | 0.8856 `[0.8008, 0.9511]` | 0.9444 `[0.8918, 0.9806]` | 0.3448 `[0.1231, 0.5277]` | 0.1458 `[0.1060, 0.1909]` | 0.1193 |

*\*Governance Note:* `Combined + RF` is reported strictly for transparency—its scaffold-cluster CI overlaps the Champion broadly, its MCC (`0.3448`) and ECE (`0.1193`) are worse, and the pre-registered Champion was **not** switched post-unblinding.

- **Decision Threshold & Operating Point Caveat:** At the locked `p >= 0.50` cutoff, the Champion catches **95.3%** of hERG blockers (`TP=61, FN=3`) but yields only **35.7%** specificity (`TN=10, FP=18`; PPV `77.2%`, NPV `76.9%`, Accuracy `77.2%`, MCC `0.4098`, trailing the linear baseline's `0.5394`). Because `Raw_RF` trained under a `68.6%` blocker prior pulls uncertain predictions toward the base rate, default `0.50` thresholding systematically over-calls blockers. Future versions on external data should pre-register a cost-weighted OOF threshold rather than re-tuning on this spent split.
- **Applicability Domain Qualification (`Tmax` Stratification):**
  - **Near (`Tmax >= 0.70`, `n=12`):** Champion AUC **`1.000`** (Baseline `0.778`), Brier `0.158`.
  - **Moderate (`0.30–0.70`, `n=50`):** Champion AUC **`0.908`** (Baseline `0.905`), Brier **`0.091`**, MAPIE 90% coverage `92.0%` (`90.9%` singleton accuracy, `12.0%` abstention).
  - **Out-of-Domain (`Tmax < 0.30`, `n=30`):** Champion AUC drops to **`0.697`** (Baseline `0.624`) and Brier degrades to **`0.233`** (worse than a ~`0.212` constant-prior predictor). **Predictions below `Tmax = 0.30` are uninformative without abstention and experimental testing.**

#### Conformal Prediction Coverage & Safety-Pharmacology Trade-Off (`MAPIE 1.6.0` vs. Mondrian)
| Method | Target | Overall Cov | `Y=0` (Safe) Cov | `Y=1` (Blocker) Cov | Abstain `{0,1}` | Empty `{}` | Singletons (`n`) | Singleton Acc | Singleton MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAPIE_Marginal`** | 80% | 75.0% | 28.6% | 95.3% | 0.0% | 9.8%* | 83 | 83.1% | 0.510 |
| **`MAPIE_Marginal` (Primary)** | **90%** | **84.8%** | **53.6%** | **98.4%** | **17.4%** | **0.0%** | **76** | **81.6%** | **0.367** |
| **`MAPIE_Marginal`** | 95% | 93.5% | 78.6% | 100.0% | 41.3% | 0.0% | 54 | 88.9% | 0.470 |
| **`Mondrian_ClassCond`** | 80% | 83.7% | 71.4% | 89.1% | 13.0% | 0.0% | 80 | 81.2% | 0.548 |
| **`Mondrian_ClassCond` (Primary)** | **90%** | **95.7%** | **96.4%** | **95.3%** | **63.0%** | **0.0%** | **34** | **88.2%** | **0.771** |
| **`Mondrian_ClassCond`** | 95% | 98.9% | 100.0% | 98.4% | 80.4% | 0.0% | 18 | 94.4% | 0.894 |

*\*Empty sets (`9.8%`) under Marginal 80% are a standard LAC artifact when quantile `q = 0.429 < 0.50` (`min_p = 0.571`).*

- **Critical Conformal Safety Paradox:** Marginal 90% undercovers minority non-blockers (`53.6%`). Symmetric Mondrian 90% fixes class balance (`96.4%` `Y=0`, `95.3%` `Y=1`), lifts confident-singleton MCC to **`0.771`**, and intercepts **12/18 False Positives**—but because `cal_val` has only `n = 32` non-blockers (producing `q_Y0 = 0.9536`), it forces `63.0%` abstention and raises `min_p(Y=1)` from `0.3531` to `0.5763`. As a result, symmetric Mondrian 90% abstained on **`0/3` False Negatives** (vs. **`2/3`** under Marginal LAC). Because False Negatives carry clinical TdP risk, future safety deployments should use **asymmetric Mondrian budgets** (`alpha_Y1 < alpha_Y0`) on larger calibration sets or scaffold-grouped `CV+`.

![Figure 3: Sealed Test Reliability, Conformal Coverage & Tmax Domain Audit](results/figures/fig03_sealed_test_calibration_and_conformal.png)

---

### 4. TreeSHAP Biophysical Audit & Sealed-Test Error Modes (`Notebook 03, Cell 4`)
Exact `TreeExplainer` attributions passed additivity (`max |base + sum(SHAP) - P(Blocker)| = 1.58e-15`) and confirmed canonical Kv11.1 Tyr652/Phe656 cavity physics across unseen scaffolds:

| Feature | Mean `\|SHAP\|` (Magnitude) | Spearman `rho` (Feature Value vs. SHAP Direction) | Biophysical Role |
| :--- | :---: | :---: | :--- |
| `mol_mr` | `0.0427` | `+0.852` | Polarizability / steric bulk (`+ Blocker`) |
| `mol_logp` | `0.0415` | `+0.612` | Lipophilic cavity partitioning (`+ Blocker`) |
| `basic_to_arom_max_bonds` | `0.0346` | `+0.829` | Basic-N to aromatic Tyr652/Phe656 spacing (`+ Blocker`) |
| `tpsa` | `0.0318` | `-0.943` | Polar desolvation penalty (`- Protective`) |
| `est_charge_ph74` | `0.0227` | `+0.749` | Cationic pH 7.4 charge (`+ Blocker`, SMARTS heuristic) |
| `num_aromatic_rings` | `0.0208` | `+0.877` | Pi-stacking with Tyr652/Phe656 (`+ Blocker`) |
| `num_acidic_groups` | `0.0198` | `-0.393` | Electrostatic cavity repulsion (`- Protective`) |

- **Interpretation & Error Notes:** Path-dependent TreeSHAP distributes credit across collinear descriptors (`mol_mr`, `mol_wt`, `mol_logp`, `tpsa`), reflecting biophysical consistency rather than independent causal weights. All 3 missed blockers (`HERG_0474`, `HERG_0546`, `HERG_0358`) are ultra-polar/hydrophilic outliers (`LogP = -3.43` to `0.21`, `TPSA` up to `206.6 A^2`), likely reflecting non-canonical binders, macrocycles, or indirect hERG trafficking inhibitors rather than classic lipophilic-cationic pore blockers.

![Figure 4: TreeSHAP Biophysical Drivers & Sealed-Test Error/Abstention Map](results/figures/fig04_shap_biophysical_audit.png)

---

### 5. Illustrative 12-Drug FDA CiPA Clinical IVIVE Bridge (`Notebook 03, Cell 5`)
To demonstrate why acute hERG flags do not equal clinical Torsades de Pointes (TdP), we evaluated the 12 FDA CiPA reference training drugs using published 37 deg C patch-clamp `IC50` values (`hERG`, `Cav1.2`, `Nav1.5-late`) and clinical unbound `Cmax,free` (Redfern 2003; Crumb 2016; Li 2019; static Hill `h = 1.0`). **Provenance disclosure:** `10/12` drugs overlap `herg_train.csv` by InChIKey (tagged `IN_TRAIN`), and `2/12` (`d,l-Sotalol`, `Mexiletine`) lie in the quarantined `c1ccccc1` bucket (`OUTSIDE_CAL_DOMAIN`); Stage B is strictly an **in-sample illustrative translational demonstration** decoupled from Stage A ML.

- **Binary Collapse Grouping:** High TdP (`n=4`: Dofetilide, Quinidine, Bepridil, d,l-Sotalol) + Intermediate TdP (`n=4`: Cisapride, Terfenadine, Chlorpromazine, Ondansetron) = **8 Positives** vs. Low TdP (`n=4`: Verapamil, Ranolazine, Diltiazem, Mexiletine) = **4 Negatives**.
- **Single-Channel Redfern (`IC50_hERG / Cmax,free < 30x`):** Sensitivity **100.0%** (`8/8`; exact Clopper–Pearson 95% CI: `63.1%–100%`) | Specificity **25.0%** (`1/4`; misflags **Verapamil** `6.16x`, **Ranolazine** `4.25x`, and **Mexiletine** `20.0x`).
- **Illustrative Multi-Channel Triage (`Redfern < 30x` AND `MICE offset < -0.25`):** Sensitivity **100.0%** (`8/8`; Clopper–Pearson 95% CI: `63.1%–100%`) | Specificity **100.0%** (`4/4`; Clopper–Pearson 95% CI: `39.8%–100%`), rescuing **Verapamil** (`28.6%` `Cav1.2` vs. `14.0%` hERG block at `1x Cmax,free`) and **Ranolazine** (`19.8%` `Nav1.5-late` vs. `19.1%` hERG block).
- **Exposure-Driven False Negative Highlight:** Stage A 2D ML scored **d,l-Sotalol** as `p = 0.037` (Non-Blocker) because its hERG `IC50` (`81.3 uM`) sits above TDC's `10 uM` potency cutoff—yet Stage B immediately flags it via its high therapeutic exposure (`Cmax,free = 14.69 uM`, Redfern margin `5.53x`, unopposed `I_Kr` block).

![Figure 5: FDA CiPA 12-Drug IVIVE Bridge & Multi-Channel Hill Curves](results/figures/fig05_cipa_ivive_safety_margins_and_hill_curves.png)

---

## What Didn't Work & Why (Honest Post-Mortem)
1. **Default `0.50` Cutoff Under Class Imbalance:** Dragged Champion specificity down to `35.7%` (MCC `0.4098`), proving OOF cost-weighted thresholding is essential before unsealing future tests.
2. **Symmetric Mondrian on Small `n_Y0 = 32`:** Caused `63.0%` abstention and `0/3` FN abstention—motivating asymmetric Mondrian (`alpha_Y1 < alpha_Y0`) and scaffold-grouped `CV+`.
3. **2D Achiral Descriptors on Enantiomeric Cliffs:** Even though `Morgan_FP` separated chiral cliffs in `train`, the winning `Kv11_Desc` set is 2D-achiral, and `Combined + RF` could not resolve unseen chiral cliffs in `cal_val`.
4. **Isotonic Calibration & RF+XGB Blending:** Isotonic regression overfit `n = 424` (`Brier 0.1257` vs. `Raw_RF 0.1208`), and soft-blending RF + XGBoost (`0.8884`) did not beat RF alone (`0.8907`).

---

## Repository Structure & Roadmap
```text
herg-uncertainty-ivive/
├── README.md                                  # Executive summary, caveats & embedded figures
├── CONTEXT_OF_USE.md                          # Regulatory-style Model Card & operating limits
├── CITATION.cff                               # Machine-readable citation metadata (Zenodo DOI)
├── LICENSE                                    # Apache License 2.0
├── requirements.txt                           # Exact pinned dependencies
├── metadata/split_manifest_sha256.json        # SHA-256 hashes sealing train/cal_val/test_sealed
├── src/features.py                            # Reusable RDKit standardizer, chiral Morgan FPs & 26 Kv11.1 descriptors
├── notebooks/
│   ├── 01_hERG_Data_Audit_and_Splits.ipynb    # Raw audit, salt/tautomer checks, zero-overlap scaffold split
│   ├── 02_hERG_Features_and_Models.ipynb      # Feature audit, 3-model scaffold CV, Y-rand & learning/convergence curves
│   └── 03_hERG_Uncertainty_SHAP_and_IVIVE.ipynb # Nested calibration, MAPIE/Mondrian, sealed test, TreeSHAP & CiPA IVIVE
└── results/
    ├── figures/                               # Publication-ready PNG visuals (Figures 1–5)
    └── tables/                                # Audited scorecards, conformal tables, SHAP & CiPA bridge CSVs
```

- **`v1.1.0` (Live):** Hosted unified single-screen [Interactive Streamlit Explorer](https://herg-uncertainty-ivive.streamlit.app/) (`app.py`, modular `src/inference.py`, `5/5` automated `pytest` checks, plain-English Overview/How-To/Glossary, and Batch CSV screening) built on frozen `v1.0.0` weights with zero changes to the permanently spent sealed test vault (`n = 92`).
- **`v1.2` (Next — Prospective External Check):** Read-only temporal and clinical evaluation of frozen `v1.0.0` weights across the 16 held-out FDA CiPA validation drugs, recent FDA-approved small molecules, clinical QTc trial holds, and historical market withdrawals (strictly InChIKey- and scaffold-audited for overlap).
- **`v2.0` (Future Rebuild):** Continuous assay-aware pIC<sub>50</sub> regression across multi-channel cardiac ion channels (hERG, Na<sub>v</sub>1.5, Ca<sub>v</sub>1.2) on deduplicated ChEMBL, right-censored solubility-cap handling, asymmetric Mondrian `CV+`, OOF cost-weighted thresholding, and Monte Carlo IVIVE margin propagation.

## Development Workflow, AI Transparency & License

> **AI Assistance & Verification Disclosure:** Generative AI tools (Google Gemini) were used as a coding, literature-synthesis, and editorial collaborator under a structured human-directed Builder / context-isolated blind Reviewer 2 governance workflow. Blind AI auditing served exclusively as internal methodological stress-testing and does **not** constitute external human peer review. The human author formulated all scientific questions, domain features, and validation protocols, independently executed and verified all code, SHA-256 split audits, statistical checks, and literature citations, and assumes full responsibility for all content and conclusions.

Every methodological claim is backed directly by executable verification artifacts in this repository—SHA-256 vault hashes, `0` scaffold-overlap assertions, 10-seed Y-randomization, whole-scaffold learning curves, exact TreeSHAP additivity checks, and permanently retired sealed-test logs.

**License & Warranty Disclaimer:** Released under **Apache License 2.0** ([`LICENSE`](LICENSE)), provided strictly **"AS IS"** without warranty of any kind and with explicit limitation of liability per **Apache-2.0 Sections 7–8**.
