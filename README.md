# hERG Cardiotoxicity Uncertainty-Aware ML & CiPA IVIVE Bridge (`herg-uncertainty-ivive`)

> **Status:** Active Development (v1.0 Target: January 2027) | **Citable Zenodo DOI:** *Pending v1.0.0 release*

## Research Question & Translational Impact
**Can a leak-free, scaffold-split machine learning pipeline accurately flag acute $K_v11.1$ (hERG) channel blockers—while explicitly abstaining on out-of-domain chemistry via conformal prediction—and bridge in vitro potency to clinical Torsades de Pointes (TdP) risk through FDA CiPA multi-channel safety margins?**

Standard preclinical hERG QSAR models suffer from two costly failure modes: (1) random train/test splits and hidden duplicate/salt leakage inflate validation scores while failing on novel chemical scaffolds, and (2) single-channel hERG $\text{IC}_{50}$ cutoffs generate false clinical alarms on safe multi-channel blockers such as **verapamil** and **ranolazine**. This repository unites patch-clamp electrophysiology, reproducible cheminformatics (`RDKit`), uncertainty quantification (`MAPIE`), and mechanistic PK/PD safety margins ($\text{IC}_{50}/C_{\max,\text{free}}$, $\text{Ca}_v1.2$/hERG offset, and Hill dose–response curves) into an auditable preclinical safety workflow.

## Frozen v1.0 Architecture
1. **`notebooks/01_hERG_Data_Audit_and_Splits.ipynb`** *(Complete & Reviewer-2 Audited)* — Non-destructive TDC `hERG` audit, RDKit salt stripping & canonicalization, conflict logging (`655 -> 607` unique compounds), zero-overlap 2D Bemis–Murcko scaffold splits (`train` / `cal_val` / `test_sealed`) with SHA-256 vault seals, and nearest-neighbor Tanimoto shift audit.
2. **`notebooks/02_hERG_Features_and_Models.ipynb`** *(In Progress)* — Chirality-aware Morgan fingerprints vs. $K_v11.1$ pharmacophore/ADME/PAINS descriptors across a 3-model scaffold-CV ladder (`Logistic Regression`, `Random Forest`, `XGBoost`) plus Y-randomization control.
3. **`notebooks/03_hERG_Uncertainty_SHAP_and_IVIVE.ipynb`** *(Planned)* — Brier calibration, `MAPIE` conformal abstention stratified by Tanimoto domain, one-time sealed test evaluation (95% bootstrap CIs), SHAP biophysical audit, and a curated CiPA clinical IVIVE bridge.
4. **`src/features.py`** *(Planned)* — Refactored, importable SMILES curation and RDKit descriptor module.
