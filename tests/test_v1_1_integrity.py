"""Automated verification suite for herg-uncertainty-ivive v1.1 (frozen v1.0.0 bundle)."""

from pathlib import Path
import pandas as pd
import pytest

from src.inference import (
    COMPACT_DISCLAIMER,
    build_shap_explainer,
    compute_stage_b_ivive,
    load_inference_bundle,
    predict_single_compound,
    render_mol_svg,
    score_batch_dataframe,
)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE_PATH = ROOT / "app_artifacts" / "v1_0_0_inference_bundle.joblib"
CIPA_PATH = ROOT / "app_artifacts" / "cipa_12_reference_panel.csv"


@pytest.fixture(scope="module")
def resources():
    b = load_inference_bundle(BUNDLE_PATH)
    e = build_shap_explainer(b)
    return b, e


def test_frozen_quantiles_match_v1_0_0(resources):
    bundle, _ = resources
    q90 = bundle["conformal_quantiles"]["90"]
    assert abs(q90["marginal_q"] - 0.6469) < 2e-4
    assert abs(q90["mondrian_q_y0"] - 0.9536) < 2e-4
    assert abs(q90["mondrian_q_y1"] - 0.4237) < 2e-4
    assert bundle["n_train"] == 424
    assert bundle["n_cal_val"] == 91
    assert "SPENT" in bundle["test_vault_status"]


def test_verapamil_stage_a_shap_and_svg(resources):
    bundle, explainer = resources
    df_cipa = pd.read_csv(CIPA_PATH)
    ver = df_cipa[df_cipa["drug"] == "Verapamil"].iloc[0]

    res = predict_single_compound(ver["smiles"], bundle, conf_level="90", explainer=explainer)
    assert res["valid"] is True
    assert abs(res["p_blocker"] - 0.9737) < 1e-3
    assert res["mondrian_set"] == "Blocker {1}"
    assert res["in_train"] is True
    assert res["shap_additivity_err"] < 1e-12

    svg = render_mol_svg(res["canonical_smiles"])
    assert "<svg" in svg and "</svg>" in svg


def test_stage_b_cipa_rescue_and_flagging():
    df_cipa = pd.read_csv(CIPA_PATH).set_index("drug")

    # Verapamil & Ranolazine rescued by inward channel counterbalance
    for safe_drug in ["Verapamil", "Ranolazine"]:
        r = df_cipa.loc[safe_drug]
        iv = compute_stage_b_ivive(r["ic50_herg_uM"], r["ic50_cav12_uM"], r["ic50_nav15_late_uM"], r["cmax_free_uM"])
        assert iv["redfern_margin"] < 30.0
        assert iv["profile_code"] == "compensated"

    # Dofetilide & d,l-Sotalol flagged as unopposed hERG profiles
    for high_drug in ["Dofetilide", "d,l-Sotalol"]:
        r = df_cipa.loc[high_drug]
        iv = compute_stage_b_ivive(r["ic50_herg_uM"], r["ic50_cav12_uM"], r["ic50_nav15_late_uM"], r["cmax_free_uM"])
        assert iv["profile_code"] == "unopposed"


def test_invalid_smiles_handled_gracefully(resources):
    bundle, _ = resources
    res = predict_single_compound("NOT_A_VALID_SMILES_123", bundle)
    assert res["valid"] is False


def test_batch_scoring_and_disclaimer_enforcement(resources):
    bundle, _ = resources
    df_cipa = pd.read_csv(CIPA_PATH)
    scored = score_batch_dataframe(df_cipa, bundle, conf_level="90")
    assert len(scored) == 12
    assert scored["valid"].all()
    assert int(scored["in_train_overlap"].sum()) == 10  # Exact NB03 Cell 5 parity
    assert (scored["governance_notice"] == COMPACT_DISCLAIMER).all()
    assert "Not a medical device (not SaMD)" in COMPACT_DISCLAIMER
