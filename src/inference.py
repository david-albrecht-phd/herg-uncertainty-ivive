"""
Frozen v1.0.0 inference, conformal uncertainty, TreeSHAP attribution,
RDKit SVG rendering, and Stage B FDA CiPA multi-channel IVIVE calculations.

Project : herg-uncertainty-ivive (v1.1)
License : Apache-2.0 ("AS IS", non-clinical research prototype only; not SaMD)
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from src.features import (
    compute_kv11_descriptors,
    compute_morgan_fingerprints,
    standardize_smiles,
)

COMPACT_DISCLAIMER = (
    "Non-Clinical Research Prototype Only: Preclinical methodological benchmark "
    "(Apache-2.0, 'AS IS'). Not a medical device (not SaMD), not FDA/EMA validated, "
    "and not for clinical, patient, or standalone regulatory decisions. "
    "Independent experimental verification is required."
)

# Plain-English labels for top Kv11.1 biophysical features in TreeSHAP charts
FEATURE_LABELS = {
    "mol_mr": "Molar Refractivity (Steric Bulk / Polarizability)",
    "mol_logp": "Lipophilicity (LogP)",
    "basic_to_arom_max_bonds": "Basic-N to Aromatic Max Bond Distance",
    "tpsa": "Topological Polar Surface Area (TPSA)",
    "est_charge_ph74": "Estimated Charge at pH 7.4 (SMARTS)",
    "num_aromatic_rings": "Aromatic Ring Count",
    "num_acidic_groups": "Acidic Group Count (Electrostatic Repulsion)",
    "mol_wt": "Molecular Weight (Da)",
    "num_basic_nitrogens": "Basic Aliphatic Nitrogen Count",
    "num_aromatic_carbocycles": "Aromatic Carbocycle Count",
    "num_aromatic_heterocycles": "Aromatic Heterocycle Count",
    "has_basic_arom_motif": "Basic-N + Aromatic Pharmacophore Motif",
    "cad_lysosomotropic_flag": "Cationic Amphiphilic (CAD) Flag",
    "high_logp_basic_flag": "High LogP (>3.6) + Basic Amine Flag",
    "fraction_csp3": "3D Saturation (Fraction Csp3)",
    "num_hbd": "H-Bond Donors (HBD)",
    "num_hba": "H-Bond Acceptors (HBA)",
    "num_rotatable_bonds": "Rotatable Bonds",
    "num_heavy_atoms": "Heavy Atom Count",
    "num_rings": "Total Ring Count",
    "num_halogen_atoms": "Halogen Atom Count",
    "qed": "Drug-Likeness (QED)",
    "bertz_ct": "Topological Complexity (Bertz CT)",
    "num_chiral_centers": "Chiral Center Count (2D Achiral)",
    "num_quaternary_n": "Quaternary Ammonium Count",
    "has_pains_alert": "PAINS Assay-Interference Alert",
}


def load_inference_bundle(bundle_path: str | Path) -> dict[str, Any]:
    """Load the frozen v1.0.0 inference bundle and pre-unpack training fingerprints."""
    bundle = joblib.load(Path(bundle_path))
    bundle["_train_fp_unpacked"] = np.unpackbits(bundle["train_fp_packed"], axis=1).astype(np.uint8)
    bundle["_train_inchikey_set"] = set(bundle["train_inchikeys"])
    bundle["_train_ik14_set"] = {ik.split("-")[0] for ik in bundle["train_inchikeys"] if ik}
    bundle["_train_scaffold_set"] = set(bundle["train_scaffolds"])
    bundle["_quarantined_set"] = set(bundle["quarantined_scaffolds"])
    return bundle


def build_shap_explainer(bundle: dict[str, Any]) -> shap.TreeExplainer:
    """Create a cached TreeExplainer on the frozen RandomForest estimator."""
    pipe = bundle["model_pipeline"]
    rf_estimator = pipe[-1] if hasattr(pipe, "steps") else pipe
    return shap.TreeExplainer(rf_estimator)


def _format_conformal_set(inc0: bool, inc1: bool) -> str:
    if inc0 and inc1:
        return "ABSTAIN {0,1}"
    if inc1 and not inc0:
        return "Blocker {1}"
    if inc0 and not inc1:
        return "Non-Blocker {0}"
    return "Empty {}"


def _classify_domain(tmax: float) -> tuple[str, str]:
    if tmax >= 0.70:
        return "Near (Tmax >= 0.70)", "near"
    if tmax >= 0.30:
        return "Moderate (0.30 <= Tmax < 0.70)", "moderate"
    return "Out-of-Domain (Tmax < 0.30)", "ood"


def compute_tmax_to_train(canonical_smiles: str, bundle: dict[str, Any]) -> float:
    """Compute exact chirality-aware Morgan ECFP4 Tmax similarity against herg_train (n=424)."""
    mp = bundle["morgan_params"]
    fp = compute_morgan_fingerprints(
        [canonical_smiles],
        radius=mp["radius"],
        fp_size=mp["fp_size"],
        include_chirality=mp["include_chirality"],
    )[0].astype(np.uint8)
    train_fp = bundle["_train_fp_unpacked"]
    inter = (train_fp & fp).sum(axis=1)
    union = (train_fp | fp).sum(axis=1)
    sims = np.where(union > 0, inter / union, 0.0)
    return float(np.max(sims))


def render_mol_svg(canonical_smiles: str, width: int = 340, height: int = 230) -> str:
    """Render a crisp, Linux-cloud-safe vector SVG 2D chemical structure via RDKit."""
    mol = Chem.MolFromSmiles(canonical_smiles)
    if mol is None:
        return ""
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = True
    opts.padding = 0.08
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def predict_single_compound(
    raw_smiles: str,
    bundle: dict[str, Any],
    conf_level: str = "90",
    explainer: shap.TreeExplainer | None = None,
) -> dict[str, Any]:
    """Run full frozen v1.0.0 Stage A screening, conformal sets, domain checks & TreeSHAP."""
    std = standardize_smiles(raw_smiles)
    if not std["valid_mol"]:
        return {"valid": False, "error": std.get("error", "Invalid SMILES string")}

    can_smi = std["canonical_smiles"]
    scaff = std["murcko_scaffold_2d"]
    ik = std["inchikey"]

    desc_cols = bundle["descriptor_columns"]
    df_desc = compute_kv11_descriptors([can_smi])[desc_cols]
    X_desc = df_desc.to_numpy(dtype=np.float32)

    p1 = float(bundle["model_pipeline"].predict_proba(X_desc)[0, 1])
    p0 = 1.0 - p1
    thresh = float(bundle["decision_threshold"])
    point_call = "Blocker (p >= 0.50)" if p1 >= thresh else "Non-Blocker (p < 0.50)"

    # Conformal sets (exact frozen v1.0.0 quantiles)
    q = bundle["conformal_quantiles"][str(conf_level)]
    marg_inc0 = p0 >= q["marginal_min_p"]
    marg_inc1 = p1 >= q["marginal_min_p"]
    mond_inc0 = p0 >= q["mondrian_min_p_y0"]
    mond_inc1 = p1 >= q["mondrian_min_p_y1"]

    marginal_set = _format_conformal_set(marg_inc0, marg_inc1)
    mondrian_set = _format_conformal_set(mond_inc0, mond_inc1)

    # Applicability domain & provenance flags
    tmax = compute_tmax_to_train(can_smi, bundle)
    domain_label, domain_code = _classify_domain(tmax)
    ik14 = ik.split("-")[0] if ik else ""
    in_train_exact = ik in bundle["_train_inchikey_set"]
    in_train_conn = ik14 in bundle["_train_ik14_set"]
    in_train = in_train_exact or in_train_conn
    in_train_match_type = (
        "exact_inchikey" if in_train_exact
        else ("connectivity_stereoisomer" if in_train_conn else "none")
    )
    in_quarantined = scaff in bundle["_quarantined_set"]
    seen_scaffold = scaff in bundle["_train_scaffold_set"]

    # Exact TreeSHAP attribution (optional for fast batch scoring)
    shap_df = None
    shap_base = None
    shap_additivity_err = None
    if explainer is not None:
        sv = explainer.shap_values(X_desc)
        if isinstance(sv, list):
            shap_y1 = np.asarray(sv[1])[0]
            shap_base = float(np.asarray(explainer.expected_value)[1])
        elif sv.ndim == 3:
            shap_y1 = sv[0, :, 1]
            shap_base = float(np.asarray(explainer.expected_value)[1])
        else:
            shap_y1 = sv[0]
            shap_base = float(np.ravel(explainer.expected_value)[0])
        shap_additivity_err = float(abs((shap_base + float(np.sum(shap_y1))) - p1))
        shap_df = pd.DataFrame({
            "feature": desc_cols,
            "label": [FEATURE_LABELS.get(c, c) for c in desc_cols],
            "value": [float(df_desc.iloc[0][c]) for c in desc_cols],
            "shap_value": [float(v) for v in shap_y1],
            "abs_shap": [abs(float(v)) for v in shap_y1],
        }).sort_values("abs_shap", ascending=False).reset_index(drop=True)

    return {
        "valid": True,
        "canonical_smiles": can_smi,
        "inchikey": ik,
        "murcko_scaffold_2d": scaff,
        "had_salt_stripped": bool(std["has_salt_or_mixture"]),
        "p_blocker": p1,
        "p_nonblocker": p0,
        "point_call": point_call,
        "conf_level": str(conf_level),
        "marginal_set": marginal_set,
        "mondrian_set": mondrian_set,
        "tmax": tmax,
        "domain_label": domain_label,
        "domain_code": domain_code,
        "in_train": in_train,
        "in_train_match_type": in_train_match_type,
        "in_quarantined_scaffold": in_quarantined,
        "seen_train_scaffold": seen_scaffold,
        "descriptors": {c: float(df_desc.iloc[0][c]) for c in desc_cols},
        "shap_df": shap_df,
        "shap_base": shap_base,
        "shap_additivity_err": shap_additivity_err,
    }


def hill_block_pct(conc_uM: np.ndarray | float, ic50_uM: float, hill_slope: float = 1.0):
    """Static Hill concentration-response inhibition percentage (0-100%)."""
    conc = np.asarray(conc_uM, dtype=float)
    ratio = np.maximum(ic50_uM, 1e-12) / np.maximum(conc, 1e-12)
    return 100.0 / (1.0 + np.power(ratio, hill_slope))


def compute_stage_b_ivive(
    ic50_herg_uM: float,
    ic50_cav12_uM: float,
    ic50_nav15_late_uM: float,
    cmax_free_uM: float,
    hill_slope: float = 1.0,
) -> dict[str, Any]:
    """Compute Stage B FDA CiPA Redfern margin, MICE inward offset & Hill curves."""
    ic50_h = max(float(ic50_herg_uM), 1e-6)
    ic50_c = max(float(ic50_cav12_uM), 1e-6)
    ic50_n = max(float(ic50_nav15_late_uM), 1e-6)
    cmax = max(float(cmax_free_uM), 1e-6)
    h = max(float(hill_slope), 0.1)

    redfern_margin = ic50_h / cmax
    min_inward_ic50 = min(ic50_c, ic50_n)
    dominant_inward = "Cav1.2 (L-type Ca2+)" if ic50_c <= ic50_n else "Nav1.5-late (Late Na+)"
    mice_offset_log10 = math.log10(ic50_h / min_inward_ic50)

    blk_herg_1x = float(hill_block_pct(cmax, ic50_h, h))
    blk_cav12_1x = float(hill_block_pct(cmax, ic50_c, h))
    blk_navL_1x = float(hill_block_pct(cmax, ic50_n, h))

    blk_herg_3x = float(hill_block_pct(3.0 * cmax, ic50_h, h))
    blk_cav12_3x = float(hill_block_pct(3.0 * cmax, ic50_c, h))
    blk_navL_3x = float(hill_block_pct(3.0 * cmax, ic50_n, h))

    # Strictly non-clinical preclinical profile descriptors (aligned to NB03 illustrative rule)
    if redfern_margin < 30.0 and mice_offset_log10 < -0.25:
        profile_label = "Unopposed hERG Profile (Margin < 30x & MICE < -0.25)"
        profile_code = "unopposed"
    elif redfern_margin < 30.0:
        profile_label = "Inward-Compensated Profile (Margin < 30x, MICE >= -0.25)"
        profile_code = "compensated"
    else:
        profile_label = "Wide Exposure Margin Profile (Redfern >= 30x)"
        profile_code = "wide_margin"

    # Concentration grid relative to Cmax,free (0.03x to 100x)
    mult_grid = np.logspace(-1.5, 2.0, 200)
    conc_grid = mult_grid * cmax
    curves_df = pd.DataFrame({
        "cmax_multiple": mult_grid,
        "conc_uM": conc_grid,
        "hERG_IKr_pct": hill_block_pct(conc_grid, ic50_h, h),
        "Cav12_ICaL_pct": hill_block_pct(conc_grid, ic50_c, h),
        "Nav15_INaL_pct": hill_block_pct(conc_grid, ic50_n, h),
    })

    return {
        "redfern_margin": redfern_margin,
        "mice_offset_log10": mice_offset_log10,
        "dominant_inward_channel": dominant_inward,
        "blk_herg_1x_pct": blk_herg_1x,
        "blk_cav12_1x_pct": blk_cav12_1x,
        "blk_navL_1x_pct": blk_navL_1x,
        "blk_herg_3x_pct": blk_herg_3x,
        "blk_cav12_3x_pct": blk_cav12_3x,
        "blk_navL_3x_pct": blk_navL_3x,
        "profile_label": profile_label,
        "profile_code": profile_code,
        "hill_slope": h,
        "curves_df": curves_df,
    }


def enrich_cipa_panel(df_cipa: pd.DataFrame) -> pd.DataFrame:
    """Compute Redfern margin & MICE offset across the 12-drug FDA CiPA reference table."""
    rows = []
    for _, r in df_cipa.iterrows():
        iv = compute_stage_b_ivive(
            r["ic50_herg_uM"],
            r["ic50_cav12_uM"],
            r["ic50_nav15_late_uM"],
            r["cmax_free_uM"],
            hill_slope=1.0,
        )
        rows.append({
            **r.to_dict(),
            "redfern_margin": round(iv["redfern_margin"], 2),
            "mice_offset_log10": round(iv["mice_offset_log10"], 2),
            "blk_herg_1x_pct": round(iv["blk_herg_1x_pct"], 1),
            "blk_cav12_1x_pct": round(iv["blk_cav12_1x_pct"], 1),
            "blk_navL_1x_pct": round(iv["blk_navL_1x_pct"], 1),
            "stage_b_profile": iv["profile_label"],
        })
    return pd.DataFrame(rows)


def score_batch_dataframe(
    df_in: pd.DataFrame,
    bundle: dict[str, Any],
    conf_level: str = "90",
) -> pd.DataFrame:
    """Score a batch CSV of SMILES (+ optional Stage B columns) using frozen v1.0.0 weights."""
    col_map = {c.lower().strip(): c for c in df_in.columns}
    if "smiles" not in col_map:
        raise ValueError("Input CSV must contain a 'smiles' column.")
    smi_col = col_map["smiles"]
    name_col = col_map.get("drug", col_map.get("compound_id", col_map.get("name")))

    has_stage_b = all(
        k in col_map for k in ["ic50_herg_um", "ic50_cav12_um", "ic50_nav15_late_um", "cmax_free_um"]
    )

    records = []
    for idx, row in df_in.iterrows():
        comp_name = str(row[name_col]) if name_col else f"Compound_{idx + 1}"
        res = predict_single_compound(str(row[smi_col]), bundle, conf_level=conf_level, explainer=None)
        if not res["valid"]:
            records.append({
                "compound": comp_name,
                "input_smiles": str(row[smi_col]),
                "valid": False,
                "error": res["error"],
            })
            continue

        rec = {
            "compound": comp_name,
            "valid": True,
            "canonical_smiles": res["canonical_smiles"],
            "inchikey": res["inchikey"],
            "p_blocker_v1_0_0": round(res["p_blocker"], 4),
            "point_call_050": res["point_call"],
            f"marginal_{conf_level}_set": res["marginal_set"],
            f"mondrian_{conf_level}_set": res["mondrian_set"],
            "tmax_to_train": round(res["tmax"], 4),
            "domain_tier": res["domain_label"],
            "in_train_overlap": res["in_train"],
            "quarantined_chemotype": res["in_quarantined_scaffold"],
            "mol_logp": round(res["descriptors"]["mol_logp"], 2),
            "tpsa": round(res["descriptors"]["tpsa"], 1),
            "est_charge_ph74": res["descriptors"]["est_charge_ph74"],
            "has_pains_alert": bool(res["descriptors"]["has_pains_alert"]),
        }

        if has_stage_b:
            try:
                h_v = float(row[col_map["ic50_herg_um"]])
                c_v = float(row[col_map["ic50_cav12_um"]])
                n_v = float(row[col_map["ic50_nav15_late_um"]])
                cm_v = float(row[col_map["cmax_free_um"]])
                if all(np.isfinite([h_v, c_v, n_v, cm_v])) and min(h_v, c_v, n_v, cm_v) > 0:
                    iv = compute_stage_b_ivive(h_v, c_v, n_v, cm_v)
                    rec["redfern_margin"] = round(iv["redfern_margin"], 2)
                    rec["mice_offset_log10"] = round(iv["mice_offset_log10"], 2)
                    rec["stage_b_profile"] = iv["profile_label"]
            except Exception:
                pass

        records.append(rec)

    out_df = pd.DataFrame(records)
    out_df["governance_notice"] = COMPACT_DISCLAIMER
    return out_df
