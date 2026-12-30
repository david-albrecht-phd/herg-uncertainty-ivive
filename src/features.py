"""
Reusable SMILES standardization, chirality-aware Morgan fingerprints, and
Kv11.1 (hERG) mechanistic pharmacophore / ADME / PAINS descriptors.

Project : herg-uncertainty-ivive (v1.0)
License : Apache-2.0
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, GraphDescriptors, QED, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.info")

# Reusable RDKit singletons
_LFC = rdMolStandardize.LargestFragmentChooser(preferOrganic=True)
_UNCHARGER = rdMolStandardize.Uncharger()

# Pre-compiled SMARTS for Kv11.1 pharmacophore ionization & functional groups
_SMARTS_BASIC_ALIPHATIC_N = Chem.MolFromSmarts(
    "[NX3;H2,H1,H0;!$(NC=O);!$(NC=S);!$(NS=O);!$(N[a]);!$(N=*);!$(N#*);!$([N+]);!$(N-[O,N,F,Cl,Br,I])]"
)
_SMARTS_AMIDINE_GUANIDINE = Chem.MolFromSmarts("[NX3;H2,H1,H0][CX3](=[NX2;H1,H0])")
_SMARTS_QUATERNARY_N = Chem.MolFromSmarts("[NX4+;!$([N+]-[O-])]")
_SMARTS_ACIDIC = [
    Chem.MolFromSmarts("[CX3](=O)[OX2H1]"),          # Carboxylic acid
    Chem.MolFromSmarts("[SX4,SX3](=O)[OX2H1]"),     # Sulfonic / sulfinic acid
    Chem.MolFromSmarts("[PX4](=O)[OX2H1]"),         # Phosphonic / phosphoric acid
    Chem.MolFromSmarts("[c,C]1[nH]nnn1"),           # Tetrazole bioisostere
]

# Pre-compiled RDKit PAINS filter catalog
_PAINS_PARAMS = FilterCatalog.FilterCatalogParams()
_PAINS_PARAMS.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
_PAINS_CATALOG = FilterCatalog.FilterCatalog(_PAINS_PARAMS)

DESCRIPTOR_COLUMNS = [
    # Kv11.1 cavity pharmacophore (Tyr652 / Phe656)
    "mol_logp",
    "mol_wt",
    "tpsa",
    "num_aromatic_rings",
    "num_aromatic_carbocycles",
    "num_aromatic_heterocycles",
    "num_basic_nitrogens",
    "num_quaternary_n",
    "num_acidic_groups",
    "est_charge_ph74",
    "has_basic_arom_motif",
    "basic_to_arom_max_bonds",
    # Myocardial partitioning / ADME / lysosomotropism proxies
    "cad_lysosomotropic_flag",
    "high_logp_basic_flag",
    "mol_mr",
    "fraction_csp3",
    "num_hbd",
    "num_hba",
    "num_rotatable_bonds",
    "num_heavy_atoms",
    "num_rings",
    "num_halogen_atoms",
    "qed",
    "bertz_ct",
    # Chirality & assay hygiene
    "num_chiral_centers",
    "has_pains_alert",
]


def standardize_smiles(raw_smiles: str) -> dict:
    """Validate, strip salts/counterions, uncharge, canonicalize, and compute scaffold + InChIKey."""
    out = {
        "valid_mol": False,
        "has_salt_or_mixture": False,
        "is_organic": False,
        "canonical_smiles": None,
        "flat_smiles": None,
        "murcko_scaffold_2d": None,
        "inchikey": None,
        "error": None,
    }
    if pd.isna(raw_smiles) or not str(raw_smiles).strip():
        out["error"] = "empty_or_null"
        return out

    smi = str(raw_smiles).strip()
    out["has_salt_or_mixture"] = "." in smi
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out["error"] = "rdkit_parse_failed"
            return out
        mol = rdMolStandardize.Cleanup(mol)
        mol = _LFC.choose(mol)
        mol = _UNCHARGER.uncharge(mol)
        Chem.SanitizeMol(mol)

        out["valid_mol"] = True
        out["is_organic"] = any(a.GetAtomicNum() == 6 for a in mol.GetAtoms())
        out["canonical_smiles"] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        out["flat_smiles"] = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)

        flat_mol = Chem.MolFromSmiles(out["flat_smiles"])
        scaff = MurckoScaffold.MurckoScaffoldSmiles(mol=flat_mol, includeChirality=False)
        out["murcko_scaffold_2d"] = scaff if scaff else "ACYCLIC_NO_RING"
        out["inchikey"] = Chem.MolToInchiKey(mol)
        return out
    except Exception as exc:
        out["error"] = f"exception: {exc}"
        return out


def compute_morgan_fingerprints(
    smiles_list: list[str] | pd.Series,
    radius: int = 2,
    fp_size: int = 2048,
    include_chirality: bool = True,
) -> np.ndarray:
    """Compute chirality-aware Morgan fingerprints (ECFP4-style) as a float32 numpy array."""
    gen = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius,
        fpSize=fp_size,
        includeChirality=include_chirality,
    )
    fps = np.zeros((len(smiles_list), fp_size), dtype=np.float32)
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {idx}: {smi}")
        fps[idx] = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
    return fps


def _compute_single_mol_descriptors(mol: Chem.Mol) -> dict[str, float]:
    """Compute 26 row-independent Kv11.1 pharmacophore, ADME, chirality, and PAINS features."""
    mol_logp = float(Descriptors.MolLogP(mol))
    mol_wt = float(Descriptors.MolWt(mol))
    tpsa = float(Descriptors.TPSA(mol))
    mol_mr = float(Descriptors.MolMR(mol))

    num_arom_rings = int(rdMolDescriptors.CalcNumAromaticRings(mol))
    num_arom_carbo = int(rdMolDescriptors.CalcNumAromaticCarbocycles(mol))
    num_arom_hetero = int(rdMolDescriptors.CalcNumAromaticHeterocycles(mol))

    # Basic & permanent cationic nitrogens (deduplicated by atom index)
    basic_n_atoms = {m[0] for m in mol.GetSubstructMatches(_SMARTS_BASIC_ALIPHATIC_N)}
    for m in mol.GetSubstructMatches(_SMARTS_AMIDINE_GUANIDINE):
        basic_n_atoms.add(m[2])  # imino N of amidine/guanidine
    quat_n_atoms = {m[0] for m in mol.GetSubstructMatches(_SMARTS_QUATERNARY_N)}
    cationic_atoms = basic_n_atoms | quat_n_atoms

    # Acidic groups (deprotonated at physiological pH 7.4)
    acidic_count = sum(len(mol.GetSubstructMatches(pat)) for pat in _SMARTS_ACIDIC)
    num_basic_n = len(basic_n_atoms)
    num_quat_n = len(quat_n_atoms)
    est_charge_ph74 = float(num_basic_n + num_quat_n - acidic_count)

    # Pharmacophore spacing: topological bond distance between cationic N and aromatic atoms
    arom_atoms = [a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic()]
    has_basic_arom_motif = 0.0
    basic_to_arom_max_bonds = 0.0
    if cationic_atoms and arom_atoms:
        dist_mat = Chem.GetDistanceMatrix(mol)
        min_dists = []
        max_dists = []
        for n_idx in cationic_atoms:
            dists = [dist_mat[n_idx, a_idx] for a_idx in arom_atoms if np.isfinite(dist_mat[n_idx, a_idx])]
            if dists:
                min_dists.append(min(dists))
                max_dists.append(max(dists))
        if min_dists:
            # Classic hERG 3-point pharmacophore: basic N within 2-10 bonds of aromatic center
            if any(2.0 <= d <= 10.0 for d in min_dists):
                has_basic_arom_motif = 1.0
            basic_to_arom_max_bonds = float(max(max_dists))

    has_cationic = (num_basic_n + num_quat_n) >= 1
    cad_flag = 1.0 if (mol_logp > 1.0 and has_cationic) else 0.0
    high_logp_basic_flag = 1.0 if (mol_logp > 3.6 and has_cationic) else 0.0

    num_halogens = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in {9, 17, 35, 53})
    num_chiral = len(Chem.FindMolChiralCenters(mol, includeUnassigned=True))
    has_pains = 1.0 if _PAINS_CATALOG.HasMatch(mol) else 0.0

    return {
        "mol_logp": mol_logp,
        "mol_wt": mol_wt,
        "tpsa": tpsa,
        "num_aromatic_rings": float(num_arom_rings),
        "num_aromatic_carbocycles": float(num_arom_carbo),
        "num_aromatic_heterocycles": float(num_arom_hetero),
        "num_basic_nitrogens": float(num_basic_n),
        "num_quaternary_n": float(num_quat_n),
        "num_acidic_groups": float(acidic_count),
        "est_charge_ph74": est_charge_ph74,
        "has_basic_arom_motif": has_basic_arom_motif,
        "basic_to_arom_max_bonds": basic_to_arom_max_bonds,
        "cad_lysosomotropic_flag": cad_flag,
        "high_logp_basic_flag": high_logp_basic_flag,
        "mol_mr": mol_mr,
        "fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "num_hbd": float(rdMolDescriptors.CalcNumHBD(mol)),
        "num_hba": float(rdMolDescriptors.CalcNumHBA(mol)),
        "num_rotatable_bonds": float(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "num_heavy_atoms": float(mol.GetNumHeavyAtoms()),
        "num_rings": float(rdMolDescriptors.CalcNumRings(mol)),
        "num_halogen_atoms": float(num_halogens),
        "qed": float(QED.qed(mol)),
        "bertz_ct": float(GraphDescriptors.BertzCT(mol)),
        "num_chiral_centers": float(num_chiral),
        "has_pains_alert": has_pains,
    }


def compute_kv11_descriptors(smiles_list: list[str] | pd.Series) -> pd.DataFrame:
    """Compute the 26-feature Kv11.1 pharmacophore/ADME/PAINS DataFrame (row-independent)."""
    rows = []
    for idx, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"Invalid SMILES at index {idx}: {smi}")
        rows.append(_compute_single_mol_descriptors(mol))
    df_desc = pd.DataFrame(rows, columns=DESCRIPTOR_COLUMNS)
    return df_desc


def build_feature_sets(smiles_list: list[str] | pd.Series) -> dict:
    """Build all three feature sets (Morgan FP, Kv11.1 Descriptors, Combined) cleanly."""
    X_fp = compute_morgan_fingerprints(smiles_list, radius=2, fp_size=2048, include_chirality=True)
    df_desc = compute_kv11_descriptors(smiles_list)
    X_desc = df_desc.to_numpy(dtype=np.float32)
    X_comb = np.hstack([X_fp, X_desc]).astype(np.float32)
    fp_names = [f"morgan_bit_{i:04d}" for i in range(X_fp.shape[1])]
    return {
        "X_fp": X_fp,
        "df_desc": df_desc,
        "X_desc": X_desc,
        "X_comb": X_comb,
        "fp_names": fp_names,
        "desc_names": list(df_desc.columns),
        "comb_names": fp_names + list(df_desc.columns),
    }
