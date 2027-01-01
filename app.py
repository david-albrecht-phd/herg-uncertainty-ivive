"""
herg-uncertainty-ivive (v1.1) — Unified Single-Screen Preclinical Kv11.1 (hERG)
Conformal Screening & FDA CiPA Multi-Channel IVIVE Explorer.

License : Apache-2.0 ("AS IS" — Non-Clinical Research Prototype Only; Not SaMD)
"""

from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.inference import (
    COMPACT_DISCLAIMER,
    build_shap_explainer,
    compute_stage_b_ivive,
    enrich_cipa_panel,
    load_inference_bundle,
    predict_single_compound,
    render_mol_svg,
    score_batch_dataframe,
)

# --------------------------------------------------------------------------------------
# Page Configuration & Minimal Styling
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="herg-uncertainty-ivive v1.1 | Kv11.1 Conformal & CiPA IVIVE Explorer",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 4.0rem; padding-bottom: 2rem; }
      [data-testid="stMetricValue"] {
          font-size: 1.45rem !important;
          line-height: 1.25 !important;
          white-space: normal !important;
          overflow: visible !important;
          text-overflow: clip !important;
      }
      [data-testid="stMetricLabel"] p,
      [data-testid="stMetricDelta"] div {
          white-space: normal !important;
          overflow: visible !important;
          text-overflow: clip !important;
      }
      .disclaimer-bar {
          background-color: #FFF8E6;
          border-left: 4px solid #D97706;
          padding: 0.65rem 0.95rem;
          border-radius: 6px;
          font-size: 0.84rem;
          color: #451A03;
          margin-bottom: 0.9rem;
      }
      .badge-pill {
          display: inline-block;
          padding: 0.18rem 0.58rem;
          border-radius: 999px;
          font-size: 0.78rem;
          font-weight: 600;
          margin-right: 0.4rem;
          margin-bottom: 0.3rem;
      }
      .badge-blue { background: #E6F0FA; color: #0F4C81; }
      .badge-amber { background: #FEF3C7; color: #92400E; }
      .badge-red { background: #FEE2E2; color: #991B1B; }
      .badge-green { background: #DCFCE7; color: #166534; }
    </style>
    """,
    unsafe_allow_html=True,
)

APP_ROOT = Path(__file__).resolve().parent
BUNDLE_PATH = APP_ROOT / "app_artifacts" / "v1_0_0_inference_bundle.joblib"
CIPA_PATH = (
    APP_ROOT / "app_artifacts" / "cipa_12_reference_panel.csv"
    if (APP_ROOT / "app_artifacts" / "cipa_12_reference_panel.csv").exists()
    else APP_ROOT / "results" / "tables" / "cipa_12_reference_panel.csv"
)


@st.cache_resource(show_spinner="Loading frozen v1.0.0 Champion & TreeSHAP engine...")
def get_frozen_resources():
    bundle = load_inference_bundle(BUNDLE_PATH)
    explainer = build_shap_explainer(bundle)
    return bundle, explainer


@st.cache_data(show_spinner=False)
def get_cipa_reference() -> pd.DataFrame:
    df_raw = pd.read_csv(CIPA_PATH)
    return enrich_cipa_panel(df_raw)


def svg_to_html(svg_text: str) -> str:
    b64 = base64.b64encode(svg_text.encode("utf-8")).decode("utf-8")
    return (
        f'<div style="text-align:center; background:#FFFFFF; border:1px solid #E2E8F0; '
        f'border-radius:8px; padding:6px;">'
        f'<img src="data:image/svg+xml;base64,{b64}" style="max-width:100%; height:auto;"/></div>'
    )


def make_shap_chart(shap_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    sub = shap_df.head(top_n).iloc[::-1]
    colors = ["#C0392B" if v > 0 else "#1F6F8B" for v in sub["shap_value"]]
    fig = go.Figure(
        go.Bar(
            x=sub["shap_value"],
            y=sub["label"],
            orientation="h",
            marker_color=colors,
            customdata=np.stack([sub["feature"], sub["value"]], axis=-1),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Descriptor: %{customdata[0]} = %{customdata[1]:.2f}<br>"
                "SHAP impact on P(Blocker): %{x:+.4f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#475569")
    fig.update_layout(
        title=dict(text="Top-10 Kv11.1 Biophysical Drivers (Exact TreeSHAP)", font=dict(size=14)),
        xaxis_title="SHAP Impact on P(Blocker)  [Red: +Blocker | Blue: -Safe]",
        yaxis_title="",
        height=330,
        margin=dict(l=10, r=15, t=38, b=38),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig

def make_hill_chart(ivive: dict, cmax_free_uM: float, comp_name: str) -> go.Figure:
    cdf = ivive["curves_df"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=cdf["cmax_multiple"],
            y=cdf["hERG_IKr_pct"],
            name="hERG (IKr — Outward)",
            line=dict(color="#C0392B", width=3),
            hovertemplate="Exposure: %{x:.2f}x Cmax,free<br>hERG Block: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cdf["cmax_multiple"],
            y=cdf["Cav12_ICaL_pct"],
            name="Cav1.2 (ICaL — Inward)",
            line=dict(color="#1F6F8B", width=2.4, dash="dash"),
            hovertemplate="Exposure: %{x:.2f}x Cmax,free<br>Cav1.2 Block: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=cdf["cmax_multiple"],
            y=cdf["Nav15_INaL_pct"],
            name="Nav1.5-late (INaL — Inward)",
            line=dict(color="#2E8B57", width=2.4, dash="dot"),
            hovertemplate="Exposure: %{x:.2f}x Cmax,free<br>Nav1.5-late Block: %{y:.1f}%<extra></extra>",
        )
    )

    # Vertical reference lines without inline annotations (avoids Plotly log-axis placement bug)
    fig.add_vline(x=1.0, line_width=1.5, line_dash="solid", line_color="#334155")
    fig.add_vline(x=3.0, line_width=1.2, line_dash="dot", line_color="#64748B")

    # Explicit log10-positioned annotations anchored cleanly above the top gridline
    fig.add_annotation(
        x=float(np.log10(1.0)),
        y=1.03,
        yref="paper",
        text=f"1x Cmax,free ({cmax_free_uM:.3g} uM)",
        showarrow=False,
        xanchor="right",
        xshift=-4,
        font=dict(size=11, color="#1E293B"),
    )
    fig.add_annotation(
        x=float(np.log10(3.0)),
        y=1.03,
        yref="paper",
        text="3x Margin",
        showarrow=False,
        xanchor="left",
        xshift=4,
        font=dict(size=11, color="#475569"),
    )

    fig.update_xaxes(
        type="log",
        range=[-1.5, 2.0],
        tickvals=[0.05, 0.1, 0.3, 1, 3, 10, 30, 100],
        ticktext=["0.05x", "0.1x", "0.3x", "1x", "3x", "10x", "30x", "100x"],
        title="Free Exposure Multiple (Conc / Cmax,free)",
    )
    fig.update_yaxes(range=[-2, 104], title="Predicted Channel Inhibition (%)")
    fig.update_layout(
        title=dict(
            text=f"3-Channel Hill Curves — {comp_name} (h = {ivive['hill_slope']:.2f})",
            font=dict(size=14),
            y=0.97,
        ),
        height=450,
        margin=dict(l=55, r=20, t=65, b=115),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.27,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


def make_cipa_quadrant_chart(df_cipa: pd.DataFrame, ivive: dict, comp_name: str) -> go.Figure:
    fig = go.Figure()

    # Shaded illustrative unopposed zone (Redfern < 30x AND MICE < -0.25)
    fig.add_shape(
        type="rect",
        x0=0.06, x1=30.0, y0=-4.5, y1=-0.25,
        fillcolor="rgba(220, 38, 38, 0.08)",
        line=dict(width=0),
        layer="below",
    )
    fig.add_vline(x=30.0, line_dash="dash", line_color="#64748B", line_width=1.2)
    fig.add_hline(y=-0.25, line_dash="dash", line_color="#64748B", line_width=1.2)

    # Custom non-overlapping label positions for the 12 CiPA reference drugs
    label_positions = {
        "Quinidine": "top center",
        "Dofetilide": "bottom center",
        "Cisapride": "bottom center",
        "d,l-Sotalol": "bottom center",
        "Bepridil": "middle left",
        "Ondansetron": "top center",
        "Terfenadine": "bottom right",
        "Chlorpromazine": "middle right",
        "Ranolazine": "middle left",
        "Verapamil": "top center",
        "Mexiletine": "top center",
        "Diltiazem": "top center",
    }

    palette = {"High": "#C0392B", "Intermediate": "#D97706", "Low": "#16A34A"}
    for tier in ["High", "Intermediate", "Low"]:
        sub = df_cipa[df_cipa["tdp_risk"] == tier]
        positions = [label_positions.get(d, "top center") for d in sub["drug"]]
        fig.add_trace(
            go.Scatter(
                x=sub["redfern_margin"],
                y=sub["mice_offset_log10"],
                mode="markers+text",
                text=sub["drug"],
                textposition=positions,
                textfont=dict(size=10, color="#334155"),
                cliponaxis=False,
                name=f"CiPA {tier} TdP",
                marker=dict(size=10, color=palette[tier], opacity=0.85, line=dict(width=1, color="#FFFFFF")),
                hovertemplate=(
                    "<b>%{text}</b> (CiPA " + tier + ")<br>"
                    "Redfern Margin: %{x:.2f}x<br>"
                    "MICE Offset: %{y:+.2f} log10<extra></extra>"
                ),
            )
        )

    # Active compound star marker
    x_star = min(max(ivive["redfern_margin"], 0.07), 1200.0)
    y_star = min(max(ivive["mice_offset_log10"], -4.3), 2.8)
    fig.add_trace(
        go.Scatter(
            x=[x_star],
            y=[y_star],
            mode="markers",
            name=f"Active: {comp_name}",
            marker=dict(
                symbol="star",
                size=17,
                color="#0F4C81",
                line=dict(width=1.5, color="#FFFFFF"),
            ),
            hovertemplate=(
                f"<b>{comp_name} (Active)</b><br>"
                f"Redfern Margin: {ivive['redfern_margin']:.2f}x<br>"
                f"MICE Offset: {ivive['mice_offset_log10']:+.2f} log10<extra></extra>"
            ),
        )
    )

    fig.update_xaxes(
        type="log",
        range=[-1.2, 3.2],
        tickvals=[0.1, 1, 10, 30, 100, 1000],
        ticktext=["0.1x", "1x", "10x", "30x", "100x", "1000x"],
        title="Redfern Safety Margin (IC50_hERG / Cmax,free)",
    )
    fig.update_yaxes(
        range=[-4.5, 3.0],
        title="MICE Offset [log10(hERG / Inward)]",
    )
    fig.update_layout(
        title=dict(text="Illustrative 12-Drug FDA CiPA Quadrant Map", font=dict(size=14), y=0.97),
        height=450,
        margin=dict(l=55, r=20, t=65, b=115),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.27,
            xanchor="center",
            x=0.5,
            font=dict(size=11),
        ),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
    )
    return fig


# --------------------------------------------------------------------------------------
# Load Frozen Resources & Render Top Persistent Non-SaMD Banner
# --------------------------------------------------------------------------------------
bundle, shap_explainer = get_frozen_resources()
df_cipa = get_cipa_reference()

st.markdown(f'<div class="disclaimer-bar">{COMPACT_DISCLAIMER}</div>', unsafe_allow_html=True)

head_l, head_r = st.columns([3.3, 1.2])
with head_l:
    st.title("herg-uncertainty-ivive `v1.1`")
    st.caption(
        "Unified Preclinical Kv11.1 (hERG) Conformal Triage (Frozen v1.0.0) & "
        "Illustrative FDA CiPA Multi-Channel IVIVE Explorer"
    )
with head_r:
    st.markdown(
        """
        <div style="text-align:right; padding-top:0.6rem;">
          <a href="https://doi.org/10.5281/zenodo.25810561" target="_blank">
            <img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25810561.svg" alt="DOI"/>
          </a>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --------------------------------------------------------------------------------------
# Sidebar — Single Unified Input Panel (No Tab-Hopping Required)
# --------------------------------------------------------------------------------------
with st.sidebar:
    st.header("Compound & IVIVE Controls")

    preset_options = ["Custom Compound (Enter SMILES)"] + [
        f"{r['drug']} ({r['tdp_risk']} TdP)" for _, r in df_cipa.iterrows()
    ]
    selected_preset = st.selectbox(
        "Quick Reference Preset",
        options=preset_options,
        index=9,  # Defaults to Verapamil (Low TdP) — immediately showcases Stage A vs Stage B rescue
        help="Select a published FDA CiPA reference drug (auto-loads SMILES + patch-clamp parameters) or enter a custom SMILES.",
    )

    is_custom = selected_preset == "Custom Compound (Enter SMILES)"
    if is_custom:
        default_name = "Custom_Candidate"
        default_smiles = "COc1ccc(CCN(C)CCCC(C#N)(c2ccc(OC)c(OC)c2)C(C)C)cc1OC"
        default_herg, default_cav, default_nav, default_cmax = 1.0, 10.0, 20.0, 0.05
        preset_note = None
    else:
        preset_drug = selected_preset.split(" (")[0]
        prow = df_cipa[df_cipa["drug"] == preset_drug].iloc[0]
        default_name = str(prow["drug"])
        default_smiles = str(prow["smiles"])
        default_herg = float(prow["ic50_herg_uM"])
        default_cav = float(prow["ic50_cav12_uM"])
        default_nav = float(prow["ic50_nav15_late_uM"])
        default_cmax = float(prow["cmax_free_uM"])
        preset_note = str(prow.get("mechanism_note", ""))

    comp_name = st.text_input("Compound Label", value=default_name)
    smiles_input = st.text_area("SMILES String (Stage A Input)", value=default_smiles, height=82)

    conf_level = st.radio(
        "Conformal Coverage Target",
        options=["80", "90", "95"],
        index=1,
        horizontal=True,
        help="Frozen cal_val (n=91) quantiles. 90% is the pre-registered v1.0.0 primary level.",
    )

    st.divider()
    enable_stage_b = st.toggle(
        "Include Experimental Patch-Clamp & Exposure (Stage B IVIVE)",
        value=True,
        help="Stage A (2D ML) and Stage B (experimental patch-clamp IVIVE) are decoupled. Toggle ON to compute Redfern margin, MICE offset, and Hill curves on the same screen.",
    )

    if enable_stage_b:
        st.caption("Experimental 37 deg C Patch-Clamp IC50s (uM)")
        ic50_herg = st.number_input("hERG (Kv11.1) IC50 (uM)", min_value=0.0001, value=default_herg, format="%.4f")
        ic50_cav12 = st.number_input("Cav1.2 (ICaL) IC50 (uM)", min_value=0.0001, value=default_cav, format="%.4f")
        ic50_navL = st.number_input("Nav1.5-late (INaL) IC50 (uM)", min_value=0.0001, value=default_nav, format="%.4f")

        exp_mode = st.radio("Exposure Input Mode", ["Direct Cmax,free", "Total Cmax x fu"], horizontal=True)
        if exp_mode == "Direct Cmax,free":
            cmax_free = st.number_input("Unbound Cmax,free (uM)", min_value=0.0001, value=default_cmax, format="%.4f")
        else:
            c1, c2 = st.columns(2)
            cmax_tot = c1.number_input("Total Cmax (uM)", min_value=0.0001, value=round(default_cmax / 0.1, 4), format="%.4f")
            fu_val = c2.number_input("Unbound fu (0-1)", min_value=0.001, max_value=1.0, value=0.10, format="%.3f")
            cmax_free = max(cmax_tot * fu_val, 1e-6)
            st.caption(f"Computed Cmax,free = **{cmax_free:.4f} uM**")

        hill_slope = st.slider("Hill Slope (h)", min_value=0.5, max_value=2.0, value=1.0, step=0.1)

    st.divider()
    st.caption(
        f"**Frozen Model:** `{bundle['champion_key']}` (`v1.0.0`) | "
        f"Train `n={bundle['n_train']}`, Cal `n={bundle['n_cal_val']}` | "
        f"Test vault (`n=92`) permanently spent."
    )
    st.caption(COMPACT_DISCLAIMER)

# --------------------------------------------------------------------------------------
# Main Tabs: Unified Single-Compound Workspace + Lightweight Batch CSV Tab
# --------------------------------------------------------------------------------------
tab_single, tab_batch = st.tabs(["Single-Compound Workspace (Stage A + Stage B)", "Batch CSV Screening"])

with tab_single:
    res = predict_single_compound(smiles_input, bundle, conf_level=conf_level, explainer=shap_explainer)

    if not res["valid"]:
        st.error(f"Could not parse SMILES: `{res['error']}`. Please enter a valid chemical structure.")
    else:
        ivive = (
            compute_stage_b_ivive(ic50_herg, ic50_cav12, ic50_navL, cmax_free, hill_slope)
            if enable_stage_b else None
        )

# 1. Executive KPI Strip (Single Row, Clean Bordered Cards)
        kpi_cols = st.columns([1.0, 0.9, 1.35, 1.0, 1.0] if enable_stage_b else [1.0, 1.0, 1.4])
        with kpi_cols[0].container(border=True):
            st.metric(
                "P(hERG Blocker)",
                f"{res['p_blocker']:.3f}",
                delta="Blocker (>=0.50)" if res["p_blocker"] >= 0.50 else "Non-Blocker (<0.50)",
                delta_color="off",
            )
        with kpi_cols[1].container(border=True):
            st.metric("Domain (Tmax)", f"{res['tmax']:.3f}", delta=res["domain_code"].upper(), delta_color="off")
        with kpi_cols[2].container(border=True):
            st.metric(
                f"Mondrian {conf_level}% Set",
                res["mondrian_set"],
                delta=f"Marg: {res['marginal_set']}",
                delta_color="off",
            )

        if enable_stage_b and ivive is not None:
            with kpi_cols[3].container(border=True):
                st.metric(
                    "Redfern Margin",
                    f"{ivive['redfern_margin']:.2f}x",
                    delta=">= 30x Wide" if ivive["redfern_margin"] >= 30.0 else "< 30x Narrow",
                    delta_color="normal" if ivive["redfern_margin"] >= 30.0 else "inverse",
                )
            with kpi_cols[4].container(border=True):
                st.metric(
                    "MICE Offset",
                    f"{ivive['mice_offset_log10']:+.2f}",
                    delta="Inward Offset" if ivive["mice_offset_log10"] >= -0.25 else "Unopposed IKr",
                    delta_color="normal" if ivive["mice_offset_log10"] >= -0.25 else "inverse",
                )

        # 2. Contextual Provenance & Applicability Domain Badges
        badges = []
        if res["domain_code"] == "ood":
            badges.append('<span class="badge-pill badge-red">OOD WARNING (Tmax &lt; 0.30): Uninformative point probability — experimental assay required</span>')
        elif res["domain_code"] == "moderate":
            badges.append('<span class="badge-pill badge-blue">Moderate Domain (0.30 &le; Tmax &lt; 0.70)</span>')
        else:
            badges.append('<span class="badge-pill badge-green">Near Domain (Tmax &ge; 0.70)</span>')

        if res["in_train"]:
            badges.append('<span class="badge-pill badge-amber">IN_TRAIN OVERLAP (Present in v1.0.0 training set — illustrative only)</span>')
        if res["in_quarantined_scaffold"]:
            badges.append('<span class="badge-pill badge-red">OUTSIDE_CAL_DOMAIN (Quarantined c1ccccc1 / Acyclic chemotype)</span>')
        if res["descriptors"]["num_chiral_centers"] > 0:
            badges.append(f'<span class="badge-pill badge-amber">2D-Achiral Limit: {int(res["descriptors"]["num_chiral_centers"])} chiral center(s) — blind to R/S enantiomer cliffs</span>')
        if res["descriptors"]["has_pains_alert"] > 0:
            badges.append('<span class="badge-pill badge-red">PAINS Substructure Alert</span>')
        st.markdown("".join(badges), unsafe_allow_html=True)

        if preset_note:
            st.info(f"**CiPA Reference Note ({comp_name}):** {preset_note}")

        # 3. Stage A Section — Structure, Conformal Summary & Live TreeSHAP
        st.subheader("Stage A — Structure-Based Kv11.1 Screening & Epistemic Uncertainty")
        col_mol, col_shap = st.columns([1.15, 1.85], gap="medium")

        with col_mol:
            svg_code = render_mol_svg(res["canonical_smiles"])
            if svg_code:
                st.markdown(svg_to_html(svg_code), unsafe_allow_html=True)

            d = res["descriptors"]
            meta_df = pd.DataFrame([
           {"Property": "InChIKey", "Value": res["inchikey"]},
           {"Property": "2D Scaffold", "Value": res["murcko_scaffold_2d"]},
           {"Property": "LogP / TPSA / MR", "Value": f"{d['mol_logp']:.2f} / {d['tpsa']:.1f} / {d['mol_mr']:.1f}"},
           {"Property": "pH 7.4 Charge / Arom.", "Value": f"{d['est_charge_ph74']:+.0f} / {int(d['num_aromatic_rings'])}"},
           {"Property": "Salt Stripped", "Value": "Yes" if res["had_salt_stripped"] else "No"},
            ])
            st.dataframe(
                meta_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Property": st.column_config.TextColumn("Property", width="small"),
                    "Value": st.column_config.TextColumn("Value", width="large"),
                },
            )

        with col_shap:
            st.plotly_chart(make_shap_chart(res["shap_df"], top_n=10), use_container_width=True)
            with st.expander("Conformal Quantiles & Safety-Pharmacology Caveat (Reviewer 2 Audited)", expanded=False):
                q = bundle["conformal_quantiles"][conf_level]
                st.markdown(
                    "\n".join([
                        f"- **Frozen `cal_val` Quantiles ({conf_level}% target, `n=91`):** "
                        f"Marginal `min_p = {q['marginal_min_p']:.4f}` (`q = {q['marginal_q']:.4f}`) | "
                        f"Mondrian `Y=0 min_p = {q['mondrian_min_p_y0']:.4f}`, `Y=1 min_p = {q['mondrian_min_p_y1']:.4f}`.",
                        f"- **Safety-Pharmacology Paradox:** At `90%`, symmetric Mondrian protects safe drugs (`96.4%` Y=0 coverage) "
                        f"at `63.0%` abstention, but raises `min_p(Y=1)` to `0.5763`—so ultra-polar/non-canonical blockers with `p < 0.50` "
                        f"can receive confident `Non-Blocker {{0}}` calls. Always inspect `LogP`/`TPSA` and `Tmax`.",
                        f"- **TreeSHAP Exact Additivity Check:** `|base ({res['shap_base']:.4f}) + sum(SHAP) - P(Blocker)| = {res['shap_additivity_err']:.2e}`.",
                    ])
                )

        # 4. Stage B Section — Seamlessly Rendered on the Same Screen When Toggle is ON
        if enable_stage_b and ivive is not None:
            st.divider()
            st.subheader("Stage B — Illustrative FDA CiPA Multi-Channel IVIVE Bridge")

            if ivive["profile_code"] == "unopposed":
                st.warning(f"**Stage B Mechanistic Profile:** {ivive['profile_label']}")
            else:
                st.success(f"**Stage B Mechanistic Profile:** {ivive['profile_label']}")

            b1, b2 = st.columns(2, gap="medium")
            with b1:
                st.plotly_chart(make_hill_chart(ivive, cmax_free, comp_name), use_container_width=True)
            with b2:
                st.plotly_chart(make_cipa_quadrant_chart(df_cipa, ivive, comp_name), use_container_width=True)

            blk_tbl = pd.DataFrame([
                {
                    "Exposure": f"1x Cmax,free ({cmax_free:.4g} uM)",
                    "hERG / IKr Block (%)": round(ivive["blk_herg_1x_pct"], 1),
                    "Cav1.2 / ICaL Block (%)": round(ivive["blk_cav12_1x_pct"], 1),
                    "Nav1.5-late / INaL Block (%)": round(ivive["blk_navL_1x_pct"], 1),
                    "Dominant Inward Channel": ivive["dominant_inward_channel"],
                },
                {
                    "Exposure": f"3x Cmax,free ({3.0 * cmax_free:.4g} uM)",
                    "hERG / IKr Block (%)": round(ivive["blk_herg_3x_pct"], 1),
                    "Cav1.2 / ICaL Block (%)": round(ivive["blk_cav12_3x_pct"], 1),
                    "Nav1.5-late / INaL Block (%)": round(ivive["blk_navL_3x_pct"], 1),
                    "Dominant Inward Channel": ivive["dominant_inward_channel"],
                },
            ])
            st.dataframe(blk_tbl, hide_index=True, use_container_width=True)
            st.caption(
                "Illustrative CiPA rule (Redfern < 30x AND MICE < -0.25) reflects the 12-drug CiPA reference panel "
                "(10/12 IN_TRAIN; exact Clopper-Pearson 95% CIs: Sens 63.1%-100%, Spec 39.8%-100%; static Hill simplification). "
                "Decoupled from Stage A ML."
            )

        # 5. One-Click Unified CSV Export (With Embedded Non-SaMD Governance Notice)
        export_row = {
            "compound": comp_name,
            "canonical_smiles": res["canonical_smiles"],
            "inchikey": res["inchikey"],
            "model_version": bundle["version"],
            "p_blocker_v1_0_0": round(res["p_blocker"], 4),
            "point_call_050": res["point_call"],
            f"marginal_{conf_level}_set": res["marginal_set"],
            f"mondrian_{conf_level}_set": res["mondrian_set"],
            "tmax_to_train": round(res["tmax"], 4),
            "domain_tier": res["domain_label"],
            "in_train_overlap": res["in_train"],
            "quarantined_chemotype": res["in_quarantined_scaffold"],
            "stage_b_enabled": enable_stage_b,
            "redfern_margin": round(ivive["redfern_margin"], 2) if ivive else None,
            "mice_offset_log10": round(ivive["mice_offset_log10"], 2) if ivive else None,
            "stage_b_profile": ivive["profile_label"] if ivive else None,
            "governance_notice": COMPACT_DISCLAIMER,
        }
        csv_bytes = pd.DataFrame([export_row]).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Unified Preclinical Triage Report (CSV)",
            data=csv_bytes,
            file_name=f"herg_v1_1_triage_{comp_name.replace(' ', '_')}.csv",
            mime="text/csv",
        )

with tab_batch:
    st.subheader("Batch CSV Screening (Frozen `v1.0.0` Weights — Prospective-Ready)")
    st.caption(
        "Upload a CSV containing a `smiles` column (optional: `drug` or `compound_id`, plus optional Stage B columns "
        "`ic50_herg_uM`, `ic50_cav12_uM`, `ic50_nav15_late_uM`, `cmax_free_uM`). Ideal for evaluating external temporal cohorts without modifying `v1.0.0` weights."
    )

    col_up, col_demo = st.columns([2.2, 1.0])
    uploaded = col_up.file_uploader("Upload CSV File", type=["csv"])
    load_cipa_batch = col_demo.button("Load 12-Drug FDA CiPA Panel (Demo)", use_container_width=True)

    batch_df_in = None
    if uploaded is not None:
        batch_df_in = pd.read_csv(uploaded)
    elif load_cipa_batch:
        batch_df_in = pd.read_csv(CIPA_PATH)

    if batch_df_in is not None:
        if len(batch_df_in) > 250:
            st.warning(f"Showing first 250 of {len(batch_df_in)} rows to stay responsive on community cloud.")
            batch_df_in = batch_df_in.head(250)
        try:
            with st.spinner(f"Scoring {len(batch_df_in)} compounds with frozen v1.0.0 model..."):
                scored = score_batch_dataframe(batch_df_in, bundle, conf_level=conf_level)

            valid_sub = scored[scored["valid"] == True]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Valid Compounds", f"{len(valid_sub)} / {len(scored)}")
            m2.metric("Out-of-Domain (Tmax < 0.30)", int((valid_sub["tmax_to_train"] < 0.30).sum()))
            m3.metric("IN_TRAIN Overlaps", int(valid_sub["in_train_overlap"].sum()))
            m4.metric(f"Mondrian {conf_level}% Abstain", int((valid_sub[f"mondrian_{conf_level}_set"] == "ABSTAIN {0,1}").sum()))

            st.dataframe(scored.drop(columns=["governance_notice"], errors="ignore"), use_container_width=True)
            st.download_button(
                label="Download Batch Results (CSV with Non-SaMD Notice)",
                data=scored.to_csv(index=False).encode("utf-8"),
                file_name=f"herg_v1_1_batch_results_{conf_level}pct.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Batch scoring failed: {exc}")
