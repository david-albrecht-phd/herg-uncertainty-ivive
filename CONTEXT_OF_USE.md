# Context of Use (COU) & Regulatory-Style Model Card — `herg-uncertainty-ivive` (v1.0.0)

> **Research, Educational, and Methodological Use Only — Not a Medical Device (SaMD):** This software, associated machine learning models, and documentation are provided strictly as an open-source preclinical research prototype and methodological benchmark ("AS IS", without warranty of any kind, per Apache License 2.0 Sections 7–8). It is **not** a Software as a Medical Device (SaMD), is **not** validated or cleared by the FDA, EMA, or any regulatory authority, and must **not** be used for clinical diagnosis, patient care, medical decision-making, or standalone regulatory IND/NDA submissions. All outputs are computational hypotheses requiring independent experimental and domain-expert verification; users assume sole responsibility for any downstream use.

---

## 1. Intended Context of Use (FDA-NIH BEST Taxonomy: *Safety Biomarker / Preclinical Screening Aid*)
- **Stage A (2D Mechanistic ML + Conformal Uncertainty):** Early lead-optimization virtual triage of small-molecule candidates for acute in vitro Kv11.1 (hERG) pore blockade (`IC50 < 10 uM` binary endpoint) **prior to** manual patch-clamp prioritization.
- **Stage B (FDA CiPA Multi-Channel IVIVE Bridge):** Educational and translational demonstration showing why structure-only hERG flags require unbound human exposure (`Cmax,free`) and counterbalancing inward-current profiling (`Cav1.2` / `Nav1.5-late`) before making clinical Torsades de Pointes (TdP) go/no-go calls.
- **Stage A / Stage B Decoupling Notice:** Stage A predicts acute in vitro hERG blockade from 2D chemical structure; Stage B uses published experimental 37 deg C patch-clamp `IC50` values and unbound clinical `Cmax,free` across the 12 FDA CiPA training drugs (`10/12` overlap `herg_train.csv` by InChIKey). They are presented as a conceptual two-stage translational framework, **not** an end-to-end ML-to-TdP predictor.
- **Prohibited Uses (Non-Clinical / Non-SaMD Boundary):** Must **not** be used as a Software as a Medical Device (SaMD), for patient-level clinical risk scoring, prescribing, clinical trial safety monitoring, or as a standalone replacement for ICH S7B/E14 patch-clamp assays, Thorough QT (TQT) studies, or regulatory IND/NDA filings.

---

## 2. Operating Point & Applicability Domain Rules
| Dimension | Locked v1.0.0 Specification | Operational Interpretation & Guardrail |
| :--- | :--- | :--- |
| **Champion Model** | `Kv11_Desc + RandomForest` (500 trees, `max_depth=10`, `min_samples_leaf=2`, `Raw_RF` probabilities) | Pre-registered before unsealing `herg_test_sealed.csv`; not altered post-unblinding. |
| **Locked Decision Threshold** | `p >= 0.50` | Under the 68.6% blocker training prior, `p >= 0.50` prioritizes screening sensitivity (**95.3%**) at the expense of specificity (**35.7%**, MCC **0.4098**). Future `v2.0` builds on external data should pre-register a cost-weighted OOF threshold. |
| **Tanimoto Applicability Domain** | `Tmax >= 0.30` (chirality-aware Morgan ECFP4 vs. `herg_train.csv`) | Strong performance in Moderate (`0.30-0.70`: AUC `0.908`, Brier `0.091`) and Near (`>=0.70`: AUC `1.000`) space. **Do NOT trust point probabilities when `Tmax < 0.30`:** OOD Brier degrades to `0.233` (worse than a ~`0.212` constant-prior baseline). |
| **Quarantined Chemotypes** | `c1ccccc1` (monocyclic phenyl, `n=30`) & `ACYCLIC_NO_RING` (`n=17`) pinned exclusively to `train` | Model is **uncalibrated and unevaluated** on monocyclic phenyl and acyclic chemotypes (7.7% of curated library, including CiPA drugs `d,l-Sotalol` and `Mexiletine`). |
| **Conformal Prediction (90% Target)** | `MAPIE 1.6.0` Marginal LAC vs. Symmetric Mondrian LAC on untouched `cal_val` (`n=91`: 32 `Y=0`, 59 `Y=1`) | **Safety Paradox Caveat:** Marginal 90% undercovers non-blockers (`53.6%`), while symmetric Mondrian 90% restores balanced coverage (`96.4%` `Y=0`, `95.3%` `Y=1`, singleton MCC `0.771`) at `63.0%` abstention (driven by small `n_Y0=32`, `q_Y0=0.9536`) and missed `0/3` polar-outlier FNs (vs. `2/3` abstained under Marginal). Future iterations should use **asymmetric Mondrian** (`alpha_Y1 < alpha_Y0`) on larger calibration sets or group-aware `CV+`. |

---

## 3. Known Scientific & Structural Failure Modes
1. **2D Achirality (Blind to Stereoisomeric Cliffs):** Although `src/features.py` supports chirality-aware Morgan fingerprints (`includeChirality=True`), the winning `Kv11_Desc` feature set uses 26 achiral 2D descriptors (`num_chiral_centers` is a count only). The deployed Champion assigns identical probabilities to enantiomer pairs (structural 50% Bayes error floor on chiral activity cliffs such as *d*- vs. *l*-sotalol or quinidine vs. quinine).
2. **Non-Canonical & Trafficking-Mediated Blockers:** All 3 sealed-test False Negatives (`HERG_0474`, `HERG_0546`, `HERG_0358`) were ultra-polar/hydrophilic compounds (`LogP = -3.43` to `0.21`, `TPSA` up to `206.6 A^2`) outside the classic lipophilic-cationic Tyr652/Phe656 pharmacophore—consistent with non-canonical binders, macrocycles, or indirect hERG trafficking inhibitors pooled into literature labels.
3. **Biophysical & PK Approximations:** `est_charge_ph74` uses RDKit SMARTS heuristics rather than experimental/quantum `pKa`; Stage A omits active hepatic metabolites (e.g., CYP3A4 DDIs for terfenadine, desmethylastemizole) and myocardial lysosomal trapping (`Kp`); Stage B Hill curves assume uniform Hill slope `h = 1.0`, ignoring channel-specific slopes and dynamic closed-state hERG trapping kinetics (`CiPAORdv1.0`).
4. **Conformal Exchangeability & LAC Boundary Artifacts:** Bemis–Murcko scaffold splitting yields scaffold-cluster exchangeability rather than strict compound-level exchangeability. Under Marginal 80% (`q = 0.429 < 0.50`), LAC produces `9.8%` empty sets `{}` whenever neither class reaches `min_p = 0.571`.

---

## 4. Governance & Spent-Test Declaration (`v1.0.0`)
- **Test Set Permanently Spent:** `herg_test_sealed.csv` (`n=92`, SHA-256 `fa1d846a429801a8...`) was unsealed **exactly once** on 2026-12-29 after pre-registration and is now **permanently spent for `v1.0.0`**. No threshold tuning, model switching, or feature edits will ever be re-evaluated on these 92 compounds. Any future modeling upgrade (`v2.0+`) must use a newly curated, InChIKey- and scaffold-deduplicated external dataset.
- **AI Assistance & Verification Disclosure:** Generative AI tools (Google Gemini) were used as a coding, literature-synthesis, and editorial collaborator under a structured human-directed Builder / context-isolated blind Reviewer 2 governance workflow. Blind AI auditing served exclusively as internal methodological stress-testing and does **not** constitute external human peer review. The human author formulated all scientific questions, domain features, and validation protocols, independently executed and verified all code, SHA-256 split audits, statistical checks, and literature citations, and assumes full responsibility for all content and conclusions.
---

## 5. Upstream Data & Literature Attribution
- **TDC hERG Dataset:** Curated from `scikit-fingerprints/TDC_herg` mirror of Therapeutics Data Commons (`hERG`, originally Wang et al. / Karim et al., 2021, *J Cheminform* 13:60).
- **FDA CiPA 12-Drug Panel & IVIVE References:** Redfern et al. (2003) *Cardiovasc Res* 58:32–45; Kramer et al. (2013) *Sci Rep* 3:2100; Crumb et al. (2016) *J Pharmacol Toxicol Methods* 81:251–262; Li et al. (2019) *Clin Pharmacol Ther* 105:466–475.
