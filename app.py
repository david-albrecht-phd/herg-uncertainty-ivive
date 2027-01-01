Produce a rigorous, technical landscape review to prepare a Neuroscience/Pharmacology PhD (extending a zero-leakage, conformal-prediction cardiac IVIVE ML engine) for Wave 2: human drug transporters governing regulatory Drug-Drug Interactions (DDIs) and cholestatic Drug-Induced Liver Injury (DILI) — specifically BSEP (ABCB11) alongside ICH M12 hepatic/efflux transporters (OATP1B1/SLCO1B1, OATP1B3/SLCO1B3, P-gp/ABCB1, and BCRP/ABCG2).

Structure the report into seven concrete sections with exact citations (first author, year, journal, DOI/PMID where available). Flag explicitly whenever a metric, split method, or dataset size is missing or ambiguous in the original paper rather than estimating.

1. Structural Biology, Transport Physics & Pharmacophores
- Membrane topology, transport mechanisms, and binding-cavity physics of BSEP (ABCB11), OATP1B1/1B3, P-gp (ABCB1), and BCRP (ABCG2).
- Contrast their physicochemical/pharmacophore drivers against Kv11.1 (hERG) pore block (e.g., molecular weight, anionic vs. cationic/amphiphilic charge at pH 7.4, TPSA, H-bond donor/acceptor counts, phospholipid affinity, lipophilicity).
- Key experimental assay modalities (inside-out membrane vesicles, sandwich-cultured human hepatocytes [SCHH], Caco-2/MDCK-MDR1 monolayers, transfected HEK293 cells) and systematic assay-shift biases (probe substrate dependence, pre-incubation effects, solubility limits, lab-to-lab IC50 variance) that corrupt pooled public ML datasets.

2. Regulatory & Translational Framework (ICH M12 & FDA DILI Guidance)
- Detail the ICH M12 Drug Interaction Studies guideline (adopted May 2024; 2025–2026 FDA/EMA implementation) static and dynamic IVIVE cutoff equations for oral and parenteral P-gp/BCRP, hepatic OATP1B1/1B3 (Cmax,inlet,u / IC50,u ≥ 0.1 and R-values), and gut lumen exposure ([Dose / 250 mL] / IC50,u ≥ 10).
- Explain why single-assay BSEP IC50 cutoffs generate high false-positive rates in pharma screening, how compensatory efflux (MRP2/3/4) and hepatic exposure (I_inlet,u, Cmax,u, daily dose) modulate cholestatic DILI risk, and how Adverse Outcome Pathways (AOPs) separate transporter-mediated cholestatic DILI from reactive-metabolite, mitochondrial, or immune-mediated idiosyncratic DILI (iDILI).

3. Clinical Translational Reality: 2020–2026 FDA Approvals, Rescues & Clinical Trial Failures
- Provide a structured table of specific, documented small-molecule case studies (prioritizing 2020–2026 plus classic anchor drugs) split into four explicit categories:
  (a) Clinical DILI Failures, CRLs, Holds, or Boxed Warnings: e.g., tolebrutinib (2025 CRL), fasiglifam/TAK-875, bosentan, troglitazone, TAK-994, lotiglipron, danuglipron, TNG348, zelnecirnon — explicitly tagging which ones are BSEP/transporter-driven vs. non-BSEP covalent/immune iDILI.
  (b) In Vitro False Positives Rescued by Exposure/IVIVE: Approved safe drugs that trip in vitro BSEP or single-head DILI flags yet remain clinically safe at therapeutic unbound exposures.
  (c) False Negatives / Species-Difference Misses: Cases where rodent/dog/NHP tox or parent-drug in vitro assays missed human DILI or DDI (e.g., human-specific bile acid pools, active acyl-glucuronide/sulfate metabolites inhibiting BSEP, OATP-driven hepatic accumulation).
  (d) Recent FDA-Approved NMEs (2022–2026) with Published Clinical Pharmacology DDI / Liver Reviews: Concrete examples of drugs that cleanly passed vs. showed clinical transporter DDIs (AUC ratio ≥ 1.25) in FDA NDA reviews.

4. State-of-the-Art ML Benchmarks & Models (2020–2026)
- Produce a comparative audit table of top published ML/DL models for BSEP inhibition, cholestatic/clinical DILI, and OATP1B1/1B3, P-gp, BCRP inhibition (covering TDC benchmarks, ADMET-AI/Chemprop, ADMETlab 3.0, ISTransbase models, DILI Predictor / MechTox / StackDILI, FDA precisionFDA 2025 Hepatotoxicity App-a-thon insights, and 2024–2026 graph/tree models).
- Report exact dataset & size, label cutoff, architecture & features, splitting method (random vs. Bemis-Murcko scaffold vs. temporal), metrics (ROC-AUC, PR-AUC, MCC, sensitivity/specificity, calibration/Brier), strengths, and documented weaknesses/audit flaws (leakage, severe class imbalance, single-head false-positive over-calling, missing applicability domain).

5. Public Data Repositories & Prospective Validation Architecture
- Audit all major open Tier 1 repositories (ChEMBL, PubChem BioAssay, TDC, ISTransbase, FDA DILIrank 2.0, DILIst, Lombardo Human PK [fu,p], FDA Drugs@FDA / Clinical Pharmacology reviews, and ChEMBL Drug Warnings): report compound counts, binary vs. continuous pIC50 / censored ">" qualifiers, licensing, overlap hazards, and annotation conflicts.
- Propose a strict zero-leakage split (train / cal / internal sealed test by scaffold + year + assay) isolated from a dual-tier prospective clinical cohort (2022–2026 FDA NDA Clinical Pharm DDI outcomes + mechanism-tagged post-2022 DILI approvals/holds).

6. Mechanistic PK/PD, Exposure & Multi-Head Feature Engineering
- Best practices for engineering leak-free transporter descriptors alongside structure-computable exposure proxies (fu,p, daily dose, hepatic portal inlet Cmax,inlet,u, reactive-metabolite alerts, mitochondrial/logP-dose "Rule of Two" boundaries).
- Evaluate multi-head consensus architectures (combining BSEP + OATP1B1/1B3 + MRP + reactive-metabolite/DILI heads) to solve single-head false-positive inflation while preserving exact SHAP interpretability — and highlight how the P-gp/BCRP efflux models here cleanly feed downstream CNS Kp,uu,brain prediction.

7. Uncertainty Quantification, Asymmetric Conformal Prediction & Context of Use
- Best practices for continuous CQR/CV+ intervals on transporter pIC50 and asymmetric Mondrian conformal prediction (alpha_toxic < alpha_safe) under severe minority-class imbalance in BSEP/DILI.
- How to combine Tmax applicability-domain gating with Monte Carlo uncertainty propagation through ICH M12 R-value and hepatic BSEP margin equations into an auditable regulatory CONTEXT_OF_USE.md.
