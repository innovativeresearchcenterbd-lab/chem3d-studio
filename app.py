import streamlit as st
import pandas as pd
import numpy as np
import io
import os
import re
import glob
import base64
import time
import zipfile
import urllib3
import requests
from urllib.parse import quote, unquote
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, Lipinski, rdMolTransforms
import py3Dmol
import streamlit.components.v1 as components

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# ================= PAGE CONFIGURATION =================
st.set_page_config(
    page_title="IRC Chem3D Studio | Molecular Modeling & Ligand Extraction",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= LOGO LOADER =================
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def get_logo_html(width_px=210):
    logo_candidates = ["irc_logo.png", "irc_logo.jpg", "irc_logo.jpeg", "logo.png", "logo.jpg"]
    found_path = None
    for base in (_THIS_DIR, os.getcwd()):
        for cand in logo_candidates:
            path = os.path.join(base, cand)
            if os.path.isfile(path):
                found_path = path
                break
        if found_path:
            break

    if found_path:
        ext_type = found_path.split(".")[-1].lower()
        mime = "jpeg" if ext_type in ("jpg", "jpeg") else ext_type
        with open(found_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        return f'<img src="data:image/{mime};base64,{b64}" style="width:{width_px}px; height:auto; object-fit:contain;" alt="IRC Logo"/>'

    scale = max(0.6, min(1.6, width_px / 210.0))
    svg_px = int(56 * scale)
    return (
        '<div style="display:flex; align-items:center; gap:12px;">'
        f'<svg width="{svg_px}" height="{svg_px}" viewBox="0 0 120 120" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="60" cy="60" r="54" fill="#FFFFFF" stroke="#0B5394" stroke-width="6"/>'
        '<circle cx="42" cy="46" r="11" fill="none" stroke="#1565C0" stroke-width="6"/>'
        '<line x1="42" y1="57" x2="36" y2="76" stroke="#1565C0" stroke-width="7" stroke-linecap="round"/>'
        '<text x="53" y="75" font-family="Inter, Arial, sans-serif" font-weight="900" font-size="34" fill="#54B435">RC</text>'
        '</svg>'
        '<div style="line-height:1.2;">'
        f'<div style="font-size:{0.95 * scale:.2f}rem; font-weight:800; letter-spacing:0.01em; color:#0F172A;">INNOVATIVE</div>'
        f'<div style="font-size:{0.72 * scale:.2f}rem; font-weight:700; letter-spacing:0.08em; color:#0B5394;">RESEARCH CENTER</div>'
        '</div></div>'
    )


# ================= HIGH-CONTRAST ENTERPRISE LIGHT CSS =================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --irc-navy: #0B5394;
    --irc-blue: #1565C0;
    --irc-green: #15803D;
    --irc-ink: #0F172A;
    --irc-muted: #475569;
    --irc-line: #D8DFE8;
    --irc-surface: #FFFFFF;
    --irc-canvas: #F3F6FA;
}

html, body, .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
/* never touch the Material icon font (otherwise icon names show up as text) */
[data-testid="stIconMaterial"], .material-symbols-rounded, [class*="material-symbols"] {
    font-family: 'Material Symbols Rounded' !important;
}

/* Force the light, high-contrast palette even if the viewer's Streamlit theme is dark */
.stApp, body {
    background-color: var(--irc-canvas) !important;
    color: var(--irc-ink) !important;
}
.stApp p, .stApp li, .stApp label, .stApp span, .stApp div,
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {
    color: var(--irc-ink);
}
[data-testid="stMarkdownContainer"] p { color: var(--irc-ink); }

header[data-testid="stHeader"] { background: transparent; height: 0px; }
.stDeployButton, #MainMenu, footer { display: none !important; }

.block-container {
    padding-top: 1.2rem !important;
    padding-bottom: 2.5rem !important;
    max-width: 1440px;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background-color: var(--irc-surface) !important;
    border-right: 1px solid var(--irc-line) !important;
}
section[data-testid="stSidebar"] * { color: var(--irc-ink) !important; }
section[data-testid="stSidebar"] h4 {
    font-size: 0.82rem !important;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--irc-muted) !important;
    font-weight: 700 !important;
    margin-bottom: 0.4rem;
}
section[data-testid="stSidebar"] hr { margin: 0.9rem 0; border-color: var(--irc-line); }

/* ---------- Hero header ---------- */
.hero-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #F7FAFF 100%);
    border: 1px solid var(--irc-line);
    border-top: 4px solid var(--irc-navy);
    border-radius: 16px;
    padding: 1.4rem 1.9rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 6px 22px rgba(15, 23, 42, 0.06);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1.2rem;
}
.hero-left { flex: 1 1 520px; min-width: 300px; }
.hero-left h1 {
    margin: 0;
    font-size: 1.72rem;
    line-height: 1.2;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: var(--irc-ink) !important;
}
.hero-left h1 span { color: var(--irc-navy) !important; }
.hero-left p {
    margin: 6px 0 0 0;
    color: var(--irc-muted) !important;
    font-size: 0.92rem;
    font-weight: 500;
    max-width: 68ch;
}
.hero-pills { display: flex; gap: 8px; margin-top: 12px; flex-wrap: wrap; }
.pill-blue, .pill-green {
    padding: 4px 11px;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.01em;
    white-space: nowrap;
}
.pill-blue { background: #EFF6FF; color: var(--irc-navy) !important; border: 1px solid #BFDBFE; }
.pill-green { background: #F0FDF4; color: var(--irc-green) !important; border: 1px solid #BBF7D0; }
.hero-logo { flex: 0 0 auto; display: flex; align-items: center; }

/* ---------- Tabs (works on current and legacy Streamlit DOM) ---------- */
.stTabs [role="tablist"] {
    background-color: var(--irc-surface) !important;
    padding: 7px;
    border-radius: 14px;
    border: 1px solid var(--irc-line);
    gap: 6px;
    margin-bottom: 1.1rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    overflow-x: auto;
}
.stTabs [data-testid="stTab"],
.stTabs [data-baseweb="tab"] {
    height: 42px;
    display: flex;
    align-items: center;
    padding: 0 15px !important;
    border-radius: 9px;
    background-color: #F1F5F9 !important;
    border: 1px solid #E2E8F0;
    opacity: 1 !important;
    transition: background-color .15s ease, border-color .15s ease;
}
.stTabs [data-testid="stTab"] p,
.stTabs [data-baseweb="tab"] p,
.stTabs [data-testid="stTab"] [data-testid="stMarkdownContainer"] p {
    color: #1E293B !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    opacity: 1 !important;
    margin: 0 !important;
    white-space: nowrap;
}
.stTabs [data-testid="stTab"]:hover,
.stTabs [data-baseweb="tab"]:hover {
    background-color: #E2EDF9 !important;
    border-color: #BFDBFE;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, var(--irc-navy) 0%, var(--irc-blue) 100%) !important;
    border-color: var(--irc-navy) !important;
    box-shadow: 0 3px 10px rgba(11, 83, 148, 0.25);
}
.stTabs [aria-selected="true"] p,
.stTabs [aria-selected="true"] [data-testid="stMarkdownContainer"] p { color: #FFFFFF !important; }
.stTabs .react-aria-SelectionIndicator,
.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"] { display: none !important; }
.stTabs [data-testid="stTabPanel"] { padding-top: 0.2rem; }

/* ---------- Cards ---------- */
.section-card {
    background: var(--irc-surface);
    border: 1px solid var(--irc-line);
    border-left: 4px solid var(--irc-navy);
    border-radius: 12px;
    padding: 1.1rem 1.4rem;
    margin-bottom: 1.1rem;
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
}
.card-header {
    font-size: 1.02rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: var(--irc-ink) !important;
    margin-bottom: 0.3rem;
}
.card-desc {
    font-size: 0.88rem;
    color: var(--irc-muted) !important;
    line-height: 1.55;
}
.card-desc b, .card-desc strong { color: var(--irc-ink) !important; }

.sidebar-spec {
    background: #F8FAFC;
    border: 1px solid var(--irc-line);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 0.8rem;
    color: #1E293B !important;
    line-height: 1.6;
}

/* ---------- Form controls ---------- */
.stRadio label, .stRadio div[role="radiogroup"] label,
.stCheckbox label, [data-testid="stWidgetLabel"] p {
    color: var(--irc-ink) !important;
    font-weight: 600 !important;
}
[data-testid="stWidgetLabel"] p { font-size: 0.86rem !important; }

textarea, input[type="text"], input[type="number"] {
    font-family: 'JetBrains Mono', ui-monospace, monospace !important;
    font-size: 0.85rem !important;
    background-color: var(--irc-surface) !important;
    color: var(--irc-ink) !important;
    border-radius: 8px !important;
}
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div {
    border: 1px solid #94A3B8 !important;
    border-radius: 8px !important;
    background-color: var(--irc-surface) !important;
}
[data-baseweb="select"] * { color: var(--irc-ink) !important; }

[data-testid="stFileUploader"] section {
    background-color: #F8FAFC !important;
    border: 1.5px dashed #94A3B8 !important;
    border-radius: 10px !important;
}
[data-testid="stFileUploader"] section * { color: var(--irc-ink) !important; }
[data-testid="stFileUploader"] button {
    background-color: var(--irc-surface) !important;
    color: var(--irc-navy) !important;
    border: 1px solid var(--irc-navy) !important;
    font-weight: 600 !important;
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 9px;
    font-weight: 600;
    font-size: 0.88rem;
    padding: 0.55rem 1.2rem;
    border: 1px solid #CBD5E1;
    background: var(--irc-surface);
    color: var(--irc-ink) !important;
    transition: all .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    border-color: var(--irc-navy);
    color: var(--irc-navy) !important;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--irc-navy) 0%, #1976D2 100%);
    border: none;
    color: #FFFFFF !important;
    padding: 0.62rem 1.5rem;
    box-shadow: 0 4px 12px rgba(11, 83, 148, 0.22);
}
.stButton > button[kind="primary"] *, .stFormSubmitButton > button[kind="primary"] * { color: #FFFFFF !important; }
.stButton > button[kind="primary"]:hover { filter: brightness(1.07); color: #FFFFFF !important; }

/* ---------- Metrics, tables, expanders, alerts ---------- */
div[data-testid="stMetric"], div[data-testid="metric-container"] {
    background-color: var(--irc-surface);
    border: 1px solid var(--irc-line);
    border-left: 4px solid var(--irc-navy);
    padding: 12px 16px;
    border-radius: 10px;
}
div[data-testid="stMetric"] label, div[data-testid="metric-container"] label {
    color: var(--irc-muted) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
}
div[data-testid="stMetricValue"] { color: var(--irc-ink) !important; font-weight: 700 !important; }

[data-testid="stDataFrame"], [data-testid="stTable"] {
    border: 1px solid var(--irc-line);
    border-radius: 10px;
    overflow: hidden;
}
[data-testid="stExpander"] details {
    background: var(--irc-surface);
    border: 1px solid var(--irc-line) !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary p { font-weight: 600 !important; color: var(--irc-ink) !important; }

[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stAlert"] p { color: #0F172A !important; }

.stProgress > div > div > div > div { background: linear-gradient(90deg, var(--irc-navy), var(--irc-blue)); }

hr { border-color: var(--irc-line); }

.irc-footer {
    margin-top: 2.5rem;
    padding: 1.05rem;
    background: var(--irc-surface);
    border: 1px solid var(--irc-line);
    border-radius: 12px;
    text-align: center;
    color: var(--irc-muted) !important;
    font-size: 0.82rem;
}
.irc-footer strong { color: var(--irc-ink) !important; }

@media (max-width: 900px) {
    .hero-card { padding: 1.1rem 1.2rem; }
    .hero-left h1 { font-size: 1.4rem; }
    .hero-logo { display: none; }
}
</style>
""", unsafe_allow_html=True)

# ================= HELPER FUNCTIONS =================
def parse_bulk_text_input(raw_text, default_prefix="MOL"):
    records = []
    lines = [line.strip() for line in raw_text.strip().splitlines() if line.strip()]
    for idx, line in enumerate(lines, start=1):
        if "," in line:
            parts = [p.strip() for p in line.split(",", 1)]
            records.append({"ID": parts[0] or f"{default_prefix}_{idx:04d}", "Input": parts[1]})
        elif "\t" in line:
            parts = [p.strip() for p in line.split("\t", 1)]
            records.append({"ID": parts[0] or f"{default_prefix}_{idx:04d}", "Input": parts[1]})
        elif " " in line and len(line.split()) == 2:
            parts = line.split()
            records.append({"ID": parts[1], "Input": parts[0]})
        else:
            records.append({"ID": f"{default_prefix}_{idx:04d}", "Input": line})
    return pd.DataFrame(records)

def render_3d_viewer(sdf_data, style="Stick & Sphere"):
    view = py3Dmol.view(width=680, height=400)
    view.addModel(sdf_data, "sdf")
    if style == "Stick & Sphere":
        view.setStyle({"stick": {"radius": 0.15}, "sphere": {"scale": 0.25}})
    elif style == "Stick Only":
        view.setStyle({"stick": {"radius": 0.18}})
    else:
        view.setStyle({"sphere": {"scale": 0.75}})
    view.setBackgroundColor("#FFFFFF")
    view.zoomTo()
    components.html(view._make_html(), height=410, width=690)

def create_styled_excel(df, sheet_name="Phytochemicals"):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name)
        ws = writer.sheets[sheet_name]
        from openpyxl.styles import Font, PatternFill, Alignment
        header_fill = PatternFill(start_color="0B5394", end_color="0B5394", fill_type="solid")
        header_font = Font(color="FFFFFF", bold=True)
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")
        for col in ws.columns:
            max_len = max(len(str(cell.value or "")) for cell in col) + 4
            ws.column_dimensions[col[0].column_letter].width = min(max_len, 45)
    return output.getvalue()

# ================= MODULE 1 ENGINE: SMILES-TO-3D CONFORMER GENERATOR =================
def validate_geometry_and_stereo(mol_2d, mol_3d, conf_id):
    Chem.AssignStereochemistryFrom3D(mol_3d, confId=conf_id)
    chiral_2d = Chem.FindMolChiralCenters(mol_2d, includeUnassigned=True)
    chiral_3d = Chem.FindMolChiralCenters(mol_3d, includeUnassigned=True)
    stereo_preserved = (chiral_2d == chiral_3d)

    conf = mol_3d.GetConformer(conf_id)
    bad_bonds = 0
    for bond in mol_3d.GetBonds():
        dist = rdMolTransforms.GetBondLength(conf, bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        if dist < 0.7 or dist > 2.5:
            bad_bonds += 1

    is_valid = stereo_preserved and (bad_bonds == 0)
    msgs = []
    if not stereo_preserved:
        msgs.append(f"Chirality altered: 2D{chiral_2d} vs 3D{chiral_3d}")
    if bad_bonds > 0:
        msgs.append(f"{bad_bonds} abnormal bond length(s)")
    if is_valid:
        msgs.append("Verified (Stereo & Geometry OK)")
    return is_valid, "; ".join(msgs), len(chiral_2d)

def generate_3d_conformer(mol_id, smiles, num_confs=10, max_iters=500):
    res = {
        "ID": mol_id, "SMILES": smiles, "Status": "Failed",
        "Force_Field": "N/A", "Min_Energy_kcal_mol": None,
        "Chiral_Centers": 0, "Validation": "N/A", "Error_Reason": "", "SDF_Block": None
    }
    try:
        if not isinstance(smiles, str) or not smiles.strip():
            res["Error_Reason"] = "Empty or invalid SMILES string"
            return res

        mol_2d = Chem.MolFromSmiles(smiles.strip())
        if mol_2d is None:
            res["Error_Reason"] = "Invalid SMILES syntax or valence error"
            return res

        mol_3d = Chem.AddHs(mol_2d)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.useSmallRingTorsions = True
        params.useMacrocycleTorsions = True
        params.enforceChirality = True

        conf_ids = AllChem.EmbedMultipleConfs(mol_3d, numConfs=num_confs, params=params)
        if len(conf_ids) == 0:
            params.useRandomCoords = True
            conf_ids = AllChem.EmbedMultipleConfs(mol_3d, numConfs=num_confs, params=params)
            if len(conf_ids) == 0:
                res["Error_Reason"] = "ETKDGv3 3D coordinate embedding failed"
                return res

        energies = []
        ff_used = "MMFF94s"
        if AllChem.MMFFHasAllMoleculeParams(mol_3d):
            props = AllChem.MMFFGetMoleculeProperties(mol_3d, mmffVariant="MMFF94s")
            for cid in conf_ids:
                ff = AllChem.MMFFGetMoleculeForceField(mol_3d, props, confId=cid)
                if ff:
                    ff.Minimize(maxIts=max_iters)
                    energies.append((cid, ff.CalcEnergy()))

        if not energies:
            ff_used = "UFF (Fallback)"
            for cid in conf_ids:
                ff = AllChem.UFFGetMoleculeForceField(mol_3d, confId=cid)
                if ff:
                    ff.Minimize(maxIts=max_iters)
                    energies.append((cid, ff.CalcEnergy()))

        if not energies:
            res["Error_Reason"] = "Force-field minimization failed (MMFF94s & UFF)"
            return res

        energies.sort(key=lambda x: x[1])
        best_cid, min_energy = energies[0]
        is_valid, val_msg, chiral_count = validate_geometry_and_stereo(mol_2d, mol_3d, best_cid)

        mol_3d.SetProp("_Name", str(mol_id))
        mol_3d.SetProp("Organization", "Innovative Research Center (IRC)")
        mol_3d.SetProp("SMILES", smiles)
        mol_3d.SetProp("ForceField", ff_used)
        mol_3d.SetProp("Min_Energy_kcal_mol", f"{min_energy:.4f}")

        stream = io.StringIO()
        writer = Chem.SDWriter(stream)
        writer.write(mol_3d, confId=best_cid)
        writer.close()

        res["Status"] = "Success" if is_valid else "Warning"
        res["Force_Field"] = ff_used
        res["Min_Energy_kcal_mol"] = round(min_energy, 4)
        res["Chiral_Centers"] = chiral_count
        res["Validation"] = val_msg
        res["SDF_Block"] = stream.getvalue()
        if not is_valid:
            res["Error_Reason"] = val_msg
        return res
    except Exception as e:
        res["Error_Reason"] = f"Exception: {str(e)}"
        return res

# ================= MODULE 2 ENGINE: PUBCHEM 3D SDF RETRIEVER =================
def fetch_pubchem_3d(record_id, query_val, query_type="Auto"):
    res = {
        "Record_ID": record_id,
        "Query": str(query_val).strip(),
        "CID": "N/A",
        "Compound_Name": "N/A",
        "Retrieval_Status": "Failed",
        "Error_Details": "",
        "SDF_Block": None
    }
    q = str(query_val).strip()
    if not q:
        res["Error_Details"] = "Empty query input"
        return res

    base_url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
    headers = {"User-Agent": "IRC-Cheminformatics-Platform/2.0"}

    try:
        is_cid = (query_type == "PubChem CID") or (query_type == "Auto" and q.isdigit())
        if is_cid:
            cid = q
        else:
            cid_resp = requests.post(
                f"{base_url}/compound/smiles/cids/JSON",
                data={"smiles": q},
                headers=headers,
                timeout=15
            )
            if cid_resp.status_code != 200:
                res["Error_Details"] = "Compound not found in PubChem"
                return res
            cids = cid_resp.json().get("IdentifierList", {}).get("CID", [])
            if not cids or cids[0] == 0:
                res["Error_Details"] = "No valid PubChem CID matched for this SMILES"
                return res
            cid = str(cids[0])

        res["CID"] = cid

        prop_resp = requests.get(
            f"{base_url}/compound/cid/{cid}/property/Title,MolecularFormula/JSON",
            headers=headers,
            timeout=15
        )
        if prop_resp.status_code == 200:
            props = prop_resp.json().get("PropertyTable", {}).get("Properties", [{}])[0]
            res["Compound_Name"] = props.get("Title", f"CID_{cid}")

        sdf_resp = requests.get(
            f"{base_url}/compound/cid/{cid}/SDF?record_type=3d",
            headers=headers,
            timeout=20
        )
        if sdf_resp.status_code == 200 and ("V2000" in sdf_resp.text or "V3000" in sdf_resp.text):
            res["Retrieval_Status"] = "3D SDF Retrieved"
            res["SDF_Block"] = sdf_resp.text
        else:
            res["Retrieval_Status"] = "3D Unavailable"
            res["Error_Details"] = f"No pre-computed 3D conformer on PubChem for CID {cid} (2D fallback disabled)"
        return res

    except Exception as e:
        res["Error_Details"] = f"API Error: {str(e)}"
        return res

# ================= MODULE 3 ENGINE: LIPINSKI RULE OF FIVE CHECKER =================
def analyze_lipinski(mol_id, smiles):
    res = {
        "ID": mol_id, "SMILES": smiles, "Status": "Invalid SMILES",
        "Molecular_Weight": None, "LogP": None, "HBD": None, "HBA": None,
        "Violations_Count": None, "Lipinski_Result": "Error",
        "Violated_Criteria": "Invalid SMILES input"
    }
    try:
        if not isinstance(smiles, str) or not smiles.strip():
            return res
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return res

        mw = round(Descriptors.MolWt(mol), 2)
        logp = round(Descriptors.MolLogP(mol), 2)
        hbd = Lipinski.NumHDonors(mol)
        hba = Lipinski.NumHAcceptors(mol)

        violations = []
        if mw > 500:
            violations.append(f"MW > 500 ({mw})")
        if logp > 5:
            violations.append(f"LogP > 5 ({logp})")
        if hbd > 5:
            violations.append(f"HBD > 5 ({hbd})")
        if hba > 10:
            violations.append(f"HBA > 10 ({hba})")

        v_count = len(violations)
        passed = (v_count <= 1)

        res["Status"] = "Valid"
        res["Molecular_Weight"] = mw
        res["LogP"] = logp
        res["HBD"] = hbd
        res["HBA"] = hba
        res["Violations_Count"] = v_count
        res["Lipinski_Result"] = "PASS" if passed else "FAIL"
        res["Violated_Criteria"] = "None (All 4 criteria met)" if v_count == 0 else "; ".join(violations)
        return res
    except Exception as e:
        res["Violated_Criteria"] = f"Calculation error: {str(e)}"
        return res

# ================= MODULE 4 ENGINE: IMPPAT PLANT PHYTOCHEMICAL EXTRACTOR =================
# The plant's compound list (plant, plant part, IMPPAT ID, name, reference) always comes from
# IMPPAT, so every row really belongs to the plant. IMPPAT often refuses scripts (HTTP 403)
# while it still works in a normal browser, so the main route is: save the plant page in the
# browser and upload it. CID, SMILES and SDF then come from IMPPAT when it answers, otherwise
# from PubChem by the compound's name.
import json
import threading

IMPPAT_BASE = "https://cb.imsc.res.in/imppat"
PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound"
PUBCHEM_HEADERS = {"User-Agent": "IRC-Chem3D-Studio/3.1"}
IMPHY_RE = re.compile(r"^IMP[A-Z0-9_]*\d{3,}$", re.I)  # IMPHY002338 (and any newer IMPPAT id style)
PLANT_EXCEL_COLUMNS = ["Plant name", "Plant part", "IMPPAT ID", "Phytochemical name", "CID", "SMILES", "Reference"]

COMMON_PLANT_NAMES = {
    "ashwagandha": "Withania somnifera",
    "tulsi": "Ocimum tenuiflorum",
    "holy basil": "Ocimum tenuiflorum",
    "neem": "Azadirachta indica",
    "turmeric": "Curcuma longa",
    "aloe vera": "Aloe vera",
    "alloe vera": "Aloe vera",
    "aloevera": "Aloe vera",
    "ginger": "Zingiber officinale",
    "garlic": "Allium sativum",
}


class ImppatBlocked(Exception):
    """IMPPAT refused the request (HTTP 403/429): it is blocking scripted access."""


# IMPPAT is called the way the sdf-download (CADD Helper) tool calls it: plain requests,
# ONE AT A TIME. Parallel requests make IMPPAT answer 403/429, and the old code then gave up
# on IMPPAT for the whole run after a single refusal. Now: one shared session (keeps
# IMPPAT's cookies), a short gap between calls, and retries with a pause before giving up.
_imppat_session = requests.Session()
_imppat_lock = threading.Lock()
_imppat_last = [0.0]
IMPPAT_GAP_SEC = 0.5
IMPPAT_RETRY_WAITS = (3, 8, 15)  # seconds to wait after a 403/429 before trying again


def _imppat_request(url, timeout):
    wait = IMPPAT_GAP_SEC - (time.time() - _imppat_last[0])
    if wait > 0:
        time.sleep(wait)
    try:
        return _imppat_session.get(url, timeout=timeout)
    except requests.exceptions.SSLError:
        # IMPPAT's certificate chain is sometimes rejected by Python: retry without the check
        return _imppat_session.get(url, timeout=timeout, verify=False)
    finally:
        _imppat_last[0] = time.time()


def imppat_get(url, timeout=30):
    """Sequential GET to IMPPAT with retries. Raises ImppatBlocked only when IMPPAT still
    refuses (HTTP 403/429) after all retries."""
    with _imppat_lock:
        for attempt in range(len(IMPPAT_RETRY_WAITS) + 1):
            try:
                r = _imppat_request(url, timeout)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                if attempt == len(IMPPAT_RETRY_WAITS):
                    raise
                time.sleep(IMPPAT_RETRY_WAITS[attempt])
                continue
            if r.status_code in (403, 429, 502, 503, 504):
                if attempt == len(IMPPAT_RETRY_WAITS):
                    if r.status_code in (403, 429):
                        raise ImppatBlocked(f"HTTP {r.status_code}")
                    return r
                time.sleep(IMPPAT_RETRY_WAITS[attempt])
                continue
            return r


_pubchem_lock = threading.Lock()
_pubchem_last = [0.0]


def pubchem_get(url, timeout=20, **kwargs):
    """PubChem allows at most 5 requests per second: space requests 0.25 s apart."""
    with _pubchem_lock:
        wait = 0.25 - (time.time() - _pubchem_last[0])
        if wait > 0:
            time.sleep(wait)
        _pubchem_last[0] = time.time()
    method = requests.post if "data" in kwargs else requests.get
    return method(url, headers=PUBCHEM_HEADERS, timeout=timeout, **kwargs)


def normalize_plant_name(raw_name):
    """'withania  SOMNIFERA' -> 'Withania somnifera' (IMPPAT URLs are case-sensitive)."""
    s = re.sub(r"\s+", " ", str(raw_name).strip())
    if s.lower() in COMMON_PLANT_NAMES:
        return COMMON_PLANT_NAMES[s.lower()]
    parts = s.split(" ")
    return " ".join([parts[0].capitalize()] + [p.lower() for p in parts[1:]])


def plant_url_and_label(raw_input):
    s = str(raw_input).strip()
    if s.startswith("http://") or s.startswith("https://"):
        return s, unquote(s.rstrip("/").split("/")[-1])
    name = normalize_plant_name(s)
    return f"{IMPPAT_BASE}/phytochemical/{quote(name)}", name


def parse_imppat_plant_table(html_text):
    """Reads IMPPAT's plant table. Columns there are: plant | plant part | IMPPAT ID |
    phytochemical name | references. Like sdf-download, it reads the table with class
    'phytochem table' when the page has it; the IMPHY id cell is used as the anchor, so the
    parser does not depend on header wording."""
    soup = BeautifulSoup(html_text, "html.parser")
    table = soup.find("table", class_="phytochem table") or soup.find("table", class_="phytochem")
    scope = table if table is not None else soup
    rows = []
    for tr in scope.find_all("tr"):
        tds = tr.find_all("td")
        cells = [td.get_text(" ", strip=True) for td in tds]
        id_idx = next((i for i, c in enumerate(cells) if IMPHY_RE.match(c)), None)
        if id_idx is None:
            continue
        rows.append({
            "Plant name": cells[id_idx - 2] if id_idx >= 2 else "",
            "Plant part": cells[id_idx - 1] if id_idx >= 1 else "",
            "IMPPAT ID": cells[id_idx],
            "Phytochemical name": cells[id_idx + 1] if id_idx + 1 < len(cells) else "",
            "Reference": ", ".join(
                td.get_text(", ", strip=True) for td in tds[id_idx + 2:] if td.get_text(strip=True)
            ),
        })
    return rows


def _paste_header_map(cells):
    """Column positions from a header row such as 'Indian medicinal plant | Plant part |
    IMPPAT Phytochemical identifier | Phytochemical name | References' (the bookmark adds
    'SMILES | InChIKey | PubChem CID' when it read the compound pages)."""
    m = {}
    for i, c in enumerate(cells):
        c = c.lower()
        if "smiles" in c:
            m.setdefault("smiles", i)
        elif "inchikey" in c:
            m.setdefault("inchikey", i)
        elif "cid" in c or "pubchem" in c:
            m.setdefault("cid", i)
        elif "part" in c:
            m.setdefault("part", i)
        elif "identifier" in c or re.search(r"\bid\b", c):
            m.setdefault("id", i)
        elif "ref" in c:
            m.setdefault("ref", i)
        elif "plant" in c:
            m.setdefault("plant", i)
        elif "name" in c or "phytochemical" in c:
            m.setdefault("name", i)
    return m if "id" in m else None


def _new_imppat_row(plant, part, imphy, name, ref, smiles="", inchikey="", cid="", sdf=None):
    """One plant-table row. The pre_* values are what the user's browser read from IMPPAT."""
    cid = re.sub(r"\D", "", str(cid or ""))
    return {
        "Plant name": plant or "", "Plant part": part or "", "IMPPAT ID": str(imphy).upper(),
        "Phytochemical name": name or "", "Reference": ref or "",
        "pre_SMILES": (smiles or "").strip(), "pre_InChIKey": (inchikey or "").strip().upper(),
        "pre_CID": cid, "pre_SDF": sdf,
    }


def parse_imppat_pasted_text(text, default_plant=""):
    """Reads the IMPPAT plant table after the user copied it from the browser
    (the 'IMPPAT' bookmark, or Ctrl+A, Ctrl+C on the plant page) and pasted it.
    Browsers copy a table as one line per row with TAB between cells. When the paste has a
    header row (the bookmark adds one as '#COLUMNS ...'), columns are matched by name;
    otherwise the IMPPAT ID cell is the anchor: plant | part | ID | name | references."""
    rows, hmap = [], None
    for line in str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not line.strip():
            continue
        is_cols = line.startswith("#COLUMNS")
        if is_cols:
            line = line[len("#COLUMNS"):].lstrip("\t ")
        if "\t" in line:
            cells = [c.strip() for c in line.split("\t")]
        else:
            cells = [c.strip() for c in re.split(r"\s*\|\s*|\s{2,}", line.strip())]
        id_idx = next((i for i, c in enumerate(cells) if IMPHY_RE.match(c)), None)
        if id_idx is None:
            hm = _paste_header_map(cells) if (is_cols or "\t" in line) else None
            if hm:
                hmap = hm
            elif rows and re.search(r"(ISBN|PMID|DOI|doi\.org)", line, re.I):
                # a reference cell that wrapped onto its own line belongs to the row above
                rows[-1]["Reference"] = ", ".join(x for x in (rows[-1]["Reference"], line.strip()) if x)
            continue
        get = lambda k: cells[hmap[k]] if (hmap and k in hmap and hmap[k] < len(cells)) else None
        extra = {}
        if hmap and hmap["id"] == id_idx:
            plant, part, name = get("plant"), get("part"), get("name")
            ref = get("ref") if "ref" in hmap else ", ".join(c for c in cells[id_idx + 2:] if c)
            extra = {"smiles": get("smiles") or "", "inchikey": get("inchikey") or "", "cid": get("cid") or ""}
        else:
            plant = cells[id_idx - 2] if id_idx >= 2 else ""
            part = cells[id_idx - 1] if id_idx >= 1 else ""
            name = cells[id_idx + 1] if id_idx + 1 < len(cells) else ""
            ref = ", ".join(c for c in cells[id_idx + 2:] if c)
        rows.append(_new_imppat_row((plant or "") or default_plant, part, cells[id_idx], name, ref, **extra))
    return rows


def parse_imppat_bookmark_file(raw_bytes):
    """Reads the imppat_<plant>.json file that the IMPPAT bookmark saves. Returns (rows, note)."""
    data = json.loads(raw_bytes.decode("utf-8-sig", errors="ignore"))
    if not isinstance(data, dict) or not str(data.get("format", "")).startswith("irc-imppat"):
        raise ValueError("This is not a file from the IMPPAT bookmark (imppat_<plant>.json).")
    comps = data.get("compounds") or {}
    rows = []
    for r in data.get("rows") or []:
        imphy = str(r.get("imppat_id", "")).upper()
        if not IMPHY_RE.match(imphy):
            continue
        c = comps.get(imphy) or {}
        rows.append(_new_imppat_row(
            r.get("plant") or data.get("plant", ""), r.get("part", ""), imphy, r.get("name", ""),
            r.get("reference", ""), c.get("smiles") or r.get("smiles", ""),
            c.get("inchikey") or r.get("inchikey", ""), c.get("cid") or r.get("cid", ""), c.get("sdf")))
    note = (f"{data.get('compounds_read', 0)} of {data.get('compounds_total', 0)} compound pages read in your browser"
            + (f" ({data['stopped']})" if data.get("stopped") else ""))
    return rows, note


# Bookmarklet: run on an IMPPAT plant page in the user's own browser. It finds the
# phytochemical table (it skips other tables such as clinical trials) and reads every row
# (also beyond the 100-row 'Show entries' limit). If the user agrees, it then opens each
# compound's IMPPAT page one at a time (0.7 s apart; it stops when IMPPAT refuses) and reads
# SMILES, InChIKey, PubChem CID and, optionally, IMPPAT's 3D SDF, and saves all of it in one
# file (imppat_<plant>.json) for the app. It talks only to IMPPAT, from the user's own browser.
# Readable source: chem3d-studio/tools/imppat_copy_bookmarklet.js
IMPPAT_COPY_BOOKMARKLET = "javascript:" + "(async()=>{if(window.__ircImppatRunning)return void alert(\"The IMPPAT bookmark is already running on this page.\");const e=window.jQuery,t=e=>(e&&(e.innerText||e.textContent)||\"\").replace(/\\s+/g,\" \").trim(),n=document.createElement(\"div\"),a=e=>{if(null==e)return\"\";if(\"object\"==typeof e)try{e=e.display||e.name||Object.values(e).join(\" \")}catch(t){e=\"\"}return n.innerHTML=String(e).replace(/<br\\s*\\/?>/gi,\", \"),(n.textContent||\"\").replace(/\\s+/g,\" \").trim()},o=/^IMP[A-Z0-9_]*\\d{3,}$/i;let i=null,r=[],s=null;if(document.querySelectorAll(\"table\").forEach((n,l)=>{let c=null,p=[];if((t=>{try{return!!(e&&e.fn&&e.fn.dataTable&&e.fn.dataTable.isDataTable(t))}catch(e){return!1}})(n))try{const o=e(n).DataTable();p=o.columns().header().toArray().map(t);const i=p.length||o.columns().count(),r=o.settings()[0];r&&r.oFeatures&&r.oFeatures.bServerSide&&(s=o),c=o.rows().indexes().toArray().map(e=>{const t=[];for(let n=0;n<i;n++){let i=\"\";try{i=o.cell(e,n).render(\"display\")}catch(t){try{i=o.cell(e,n).data()}catch(e){}}t.push(a(i))}return t})}catch(e){c=null}if(c||(c=[...n.querySelectorAll(\"tr\")].map(e=>[...e.querySelectorAll(\"td\")].map(t))),c=c.filter(e=>e.length>1),p.length||(p=[...n.querySelectorAll(\"thead th\")].map(t)),!c.length)return;const d=c.filter(e=>e.some(e=>o.test(e))).length,m=(p.join(\" \")+\" \"+(n.id||\"\")+\" \"+(n.className||\"\")).toLowerCase(),u=10*d+(/phyto|chemical|compound/.test(m)?50:0)+(/part/.test(m)?20:0)-(/trial|clinical|nct/.test(m)?1e3:0),h=p.filter(Boolean).slice(0,5).join(\" | \")||n.id||\"table \"+(l+1);r.push(h+\" (\"+c.length+\" rows, \"+d+\" with IMPPAT ID)\"),(!i||u>i.score)&&(i={score:u,rows:c,head:p,ids:d,label:h})}),!i||i.score<=0)return void alert(\"No phytochemical table found on this page.\\nTables seen:\\n\"+(r.join(\"\\n\")||\"none\")+\"\\nWait until the page has fully loaded and try again.\");const l={};i.head.forEach((e,t)=>{e=e.toLowerCase(),/part/.test(e)?null==l.part&&(l.part=t):/identifier|\\bid\\b/.test(e)?null==l.id&&(l.id=t):/ref/.test(e)?null==l.ref&&(l.ref=t):/plant/.test(e)?null==l.plant&&(l.plant=t):/name|phytochemical/.test(e)&&null==l.name&&(l.name=t)});const c=decodeURIComponent(location.pathname.replace(/\\/+$/,\"\").split(\"/\").pop()||\"\").replace(/[_+]/g,\" \"),p=[];i.rows.forEach(e=>{const t=e.findIndex(e=>o.test(e));if(t<0)return;const n=l.id===t,a=(t,a)=>n&&null!=l[t]&&l[t]<e.length?e[l[t]]:a;p.push({plant:a(\"plant\",t>=2?e[t-2]:\"\")||c,part:a(\"part\",t>=1?e[t-1]:\"\"),imppat_id:e[t].toUpperCase(),name:a(\"name\",e[t+1]||\"\"),reference:a(\"ref\",e.slice(t+2).filter(Boolean).join(\", \"))})});const d=[...new Set(p.map(e=>e.imppat_id))],m=p[0]&&p[0].plant||c||\"plant\",u=Math.round(1.3*d.length);if(!confirm(\"Found \"+p.length+\" rows (\"+d.length+\" compounds) in the table: \"+i.label+(s?\"\\nNote: this page loads its table from the server in pages, so only loaded rows were found.\":\"\")+\"\\n\\nOK = also read SMILES, InChIKey and PubChem CID from each compound page (one page at a time, about \"+Math.max(1,Math.round(u/60))+\" min). Most accurate.\\nCancel = copy only the table (fast).\")){const e=[\"#COLUMNS\\tPlant\\tPlant part\\tIMPPAT ID\\tPhytochemical name\\tReferences\\tSMILES\\tInChIKey\\tPubChem CID\"].concat(p.map(e=>[e.plant,e.part,e.imppat_id,e.name,e.reference,e.smiles||\"\",e.inchikey||\"\",e.cid||\"\"].map(e=>String(e).replace(/[\\t\\r\\n]+/g,\" \")).join(\"\\t\"))).join(\"\\n\");return void(navigator.clipboard?navigator.clipboard.writeText(e):Promise.reject()).then(()=>alert(\"Copied \"+p.length+\" rows. Paste them into IRC Chem3D Studio (tab 4).\"),()=>prompt(\"Copy this text (Ctrl+C) and paste it into IRC Chem3D Studio:\",e))}const h=confirm(\"Also save IMPPAT's own 3D structure (SDF) for each compound?\\nOK = yes (takes about twice as long). Cancel = no, the app gets 3D files from PubChem.\");window.__ircImppatRunning=!0;let f=!1;const g=document.createElement(\"div\");g.style.cssText=\"position:fixed;top:12px;right:12px;z-index:2147483647;background:#0b5394;color:#fff;font:14px/1.4 sans-serif;padding:12px 14px;border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,.3);max-width:340px\";const b=document.createElement(\"div\");b.style.whiteSpace=\"pre-line\";const y=document.createElement(\"button\");y.textContent=\"Stop and save what I have\",y.style.cssText=\"margin-top:8px;padding:4px 8px;cursor:pointer\",y.onclick=()=>{f=!0,y.disabled=!0,y.textContent=\"Stopping...\"},g.append(b,y),document.body.appendChild(g);const w=e=>{b.textContent=e},C=e=>new Promise(t=>setTimeout(t,e)),I=window.__ircImppatGap||700;let S=0;const x=location.origin+(location.pathname.match(/^.*?\\/imppat\\//)||[\"/imppat/\"])[0];async function P(e){for(let t=0;t<2;t++){const n=I-(Date.now()-S);let a;n>0&&await C(n);try{a=await fetch(e,{credentials:\"same-origin\"})}catch(e){a=null}if(S=Date.now(),a&&a.ok)return{ok:!0,text:await a.text()};if(a&&404===a.status)return{ok:!1,status:404};if(0!==t)return{ok:!1,status:a?a.status:0,refused:!a||[403,429,503].includes(a.status)};w(\"IMPPAT is busy (\"+(a?\"HTTP \"+a.status:\"no answer\")+\"). Waiting 15 s, then one more try...\"),await C(15e3)}}const T=/^(SMILES|DeepSMILES|InChI|InChIKey|IMPPAT Phytochemical identifier|Phytochemical name|Synonymous chemical names|External chemical identifiers|Chemical structure download|Molecular formula)\\s*:?$/i;function k(e){const t=(new DOMParser).parseFromString(e,\"text/html\"),n=t.createTreeWalker(t.body||t.documentElement,NodeFilter.SHOW_TEXT),a=[];let o;for(;o=n.nextNode();){const e=o.parentNode&&o.parentNode.nodeName;if(\"SCRIPT\"===e||\"STYLE\"===e)continue;const t=o.nodeValue.replace(/\\s+/g,\" \").trim();t&&a.push(t)}const i=e=>{const t=new RegExp(\"^\"+e+\"\\\\s*(?::\\\\s*(.*))?$\",\"i\");for(let e=0;e<a.length;e++){const n=a[e].match(t);if(!n)continue;if(n[1])return n[1].trim();a[e+1]&&\":\"===a[e+1].charAt(0)&&(a[e+1]=a[e+1].slice(1).trim());let o=\"\";for(let t=e+1;t<a.length&&!T.test(a[t])&&!/^[A-Za-z ]+:$/.test(a[t]);t++)o+=a[t];return o.trim()}return\"\"};let r=i(\"SMILES\").split(\" \")[0],s=(i(\"InChIKey\").match(/[A-Z]{14}-[A-Z]{10}-[A-Z]/)||[\"\"])[0];const l=a.join(\"\\n\");s||(s=(l.match(/\\b[A-Z]{14}-[A-Z]{10}-[A-Z]\\b/)||[\"\"])[0]);let c=(l.match(/\\bCID\\s*:\\s*(\\d+)/)||[\"\",\"\"])[1];if(!c){const e=[...t.querySelectorAll('a[href*=\"pubchem\"]')].map(e=>(e.getAttribute(\"href\")||\"\").match(/compound\\/(\\d+)/)).find(Boolean);e&&(c=e[1])}let p=\"\";const d=[...t.querySelectorAll(\"a[href]\")].map(e=>e.getAttribute(\"href\")).find(e=>/3D/i.test(e)&&/\\.sdf(\\?|$)/i.test(e));return d&&(p=new URL(d,location.href).href),{smiles:r,inchikey:s,cid:c,sdfLink:p}}const A={};let D=0,_=null;for(const e of d){if(f)break;w(\"Reading compound pages: \"+D+\" / \"+d.length+\"\\n\"+e);const t=await P(x+\"phytochemical-detailedpage/\"+e);if(!t.ok){if(t.refused){_=e;break}A[e]={status:\"page HTTP \"+t.status},D++;continue}const n=k(t.text);if(A[e]={smiles:n.smiles,inchikey:n.inchikey,cid:n.cid,status:\"ok\"},h&&!f){const t=await P(n.sdfLink||x+\"images/3D/SDF/\"+e+\"_3D.sdf\");if(t.ok&&/M {2}END/.test(t.text))A[e].sdf=t.text;else if(t.refused){_=e,D++;break}}D++}g.remove(),window.__ircImppatRunning=!1,p.forEach(e=>Object.assign(e,A[e.imppat_id]?{smiles:A[e.imppat_id].smiles||\"\",inchikey:A[e.imppat_id].inchikey||\"\",cid:A[e.imppat_id].cid||\"\"}:{}));const M={format:\"irc-imppat-v3\",created:(new Date).toISOString(),source_url:location.href,plant:m,table:i.label,rows:p,compounds:A,compounds_total:d.length,compounds_read:Object.keys(A).length,stopped:f?\"user\":_?\"IMPPAT refused at \"+_:\"\",sdf_requested:h},E=new Blob([JSON.stringify(M)],{type:\"application/json\"}),j=document.createElement(\"a\");j.href=URL.createObjectURL(E),j.download=\"imppat_\"+m.replace(/[^A-Za-z0-9]+/g,\"_\")+\".json\",document.body.appendChild(j),j.click(),setTimeout(()=>{URL.revokeObjectURL(j.href),j.remove()},4e3),alert(\"Saved \"+j.download+\" in your Downloads folder.\\n\"+p.length+\" rows, \"+Object.keys(A).length+\" of \"+d.length+\" compound pages read\"+(h?\", \"+Object.values(A).filter(e=>e.sdf).length+\" IMPPAT 3D SDF files\":\"\")+\".\"+(_?\"\\nIMPPAT stopped answering at \"+_+\". The app fills the missing ones from PubChem by name and marks them CHECK. For best results, wait a few minutes and run the bookmark again.\":\"\")+(f?\"\\nYou stopped it early. The app fills the missing ones from PubChem by name and marks them CHECK.\":\"\")+\"\\n\\nUpload this file in IRC Chem3D Studio, tab 4.\")})();"


# ---------- IMPPAT compound lookups ----------
def _page_tokens(soup):
    for s in soup(["script", "style"]):
        s.decompose()
    return [t for t in (re.sub(r"\s+", " ", x).strip() for x in soup.find_all(string=True)) if t]


def _token_value(tokens, label):
    """Value after a 'Label:' on an IMPPAT page, inline ('SMILES: CCO') or in the next pieces."""
    pat = re.compile(rf"^{label}\s*(?::\s*(.*))?$", re.I)
    stop = re.compile(r"^[A-Za-z ]+:$")
    for i, t in enumerate(tokens):
        m = pat.match(t)
        if not m:
            continue
        if m.group(1):
            return m.group(1).strip()
        out = ""
        for nxt in tokens[i + 1:]:
            if stop.match(nxt) or re.match(r"^(SMILES|DeepSMILES|InChI|InChIKey)\s*:?$", nxt, re.I):
                break
            out += nxt.lstrip(":").strip()
        return out.strip()
    return ""


def parse_imppat_detail_page(html_text):
    """(CID, SMILES, InChIKey) from an IMPPAT compound page."""
    soup = BeautifulSoup(html_text, "html.parser")
    links = [a.get("href", "") for a in soup.find_all("a", href=True)]
    tokens = _page_tokens(soup)
    smiles = _token_value(tokens, "SMILES").split(" ")[0]
    m_key = re.search(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", _token_value(tokens, "InChIKey")) or \
        re.search(r"\b[A-Z]{14}-[A-Z]{10}-[A-Z]\b", "\n".join(tokens))
    m_cid = re.search(r"\bCID\s*:\s*(\d+)", "\n".join(tokens))
    cid = m_cid.group(1) if m_cid else ""
    if not cid:
        for h in links:
            m = re.search(r"pubchem\.ncbi\.nlm\.nih\.gov/compound/(\d+)", h)
            if m:
                cid = m.group(1)
                break
    return cid, smiles, (m_key.group(0) if m_key else "")


def imppat_compound_details(imphy_id):
    """CID, SMILES and InChIKey from the compound's IMPPAT detail page. Raises ImppatBlocked."""
    r = imppat_get(f"{IMPPAT_BASE}/phytochemical-detailedpage/{imphy_id}")
    if r.status_code != 200:
        return "", "", ""
    return parse_imppat_detail_page(r.text)


def imppat_sdf(imphy_id, allow_2d):
    """IMPPAT 3D SDF, then optional 2D SDF. Raises ImppatBlocked."""
    urls = [(f"{IMPPAT_BASE}/images/3D/SDF/{imphy_id}_3D.sdf", "3D (IMPPAT)")]
    if allow_2d:
        urls.append((f"{IMPPAT_BASE}/images/2D/SDF/{imphy_id}.sdf", "2D (IMPPAT)"))
    for url, kind in urls:
        r = imppat_get(url, timeout=20)
        if r.status_code == 200 and "M  END" in r.text:
            return r.text, kind
    return None, ""


# ---------- PubChem lookups ----------
def pubchem_by_name(name):
    """(CID, SMILES) of the best PubChem match for a compound name."""
    try:
        r = pubchem_get(f"{PUBCHEM_BASE}/name/{quote(name, safe='')}/property/Title,SMILES/JSON")
        if r.status_code == 200:
            p = r.json().get("PropertyTable", {}).get("Properties", [{}])[0]
            smi = p.get("SMILES") or p.get("IsomericSMILES") or p.get("CanonicalSMILES") or ""
            return str(p.get("CID", "")), smi
    except Exception:
        pass
    return "", ""


def pubchem_cid_from_smiles(smiles):
    try:
        r = pubchem_get(f"{PUBCHEM_BASE}/smiles/cids/JSON", data={"smiles": smiles})
        if r.status_code == 200:
            cids = r.json().get("IdentifierList", {}).get("CID", [])
            if cids and cids[0] != 0:
                return str(cids[0])
    except Exception:
        pass
    return ""


def pubchem_smiles_from_cid(cid):
    return pubchem_props_from_cid(cid)[0]


def pubchem_props_from_cid(cid):
    """(SMILES, InChIKey) of a PubChem CID; ('', '') when unknown."""
    try:
        r = pubchem_get(f"{PUBCHEM_BASE}/cid/{cid}/property/SMILES,InChIKey/JSON")
        if r.status_code == 200:
            p = r.json().get("PropertyTable", {}).get("Properties", [{}])[0]
            return (p.get("SMILES") or p.get("IsomericSMILES") or ""), p.get("InChIKey", "")
    except Exception:
        pass
    return "", ""


def pubchem_cids_by_inchikey(key):
    """PubChem CIDs with exactly this InChIKey: a list ([] = none), or None if PubChem did not answer."""
    try:
        r = pubchem_get(f"{PUBCHEM_BASE}/inchikey/{key}/cids/JSON")
        if r.status_code == 200:
            return [str(c) for c in r.json().get("IdentifierList", {}).get("CID", []) if c]
        if r.status_code == 404:
            return []
    except Exception:
        pass
    return None


def pubchem_sdf(cid, allow_2d):
    kinds = [("3d", "3D (PubChem)")] + ([("2d", "2D (PubChem)")] if allow_2d else [])
    for rec, label in kinds:
        try:
            r = pubchem_get(f"{PUBCHEM_BASE}/cid/{cid}/SDF?record_type={rec}")
            if r.status_code == 200 and "M  END" in r.text:
                return r.text, label
        except Exception:
            pass
    return None, ""


# ---------- Accuracy checks ----------
def inchikey_of_smiles(smiles):
    """InChIKey computed by RDKit, or '' when RDKit cannot read the SMILES."""
    try:
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        return Chem.MolToInchiKey(mol) if mol is not None else ""
    except Exception:
        return ""


def check_sdf_block(block, ref_key):
    """Problems with an SDF compared with the compound's InChIKey ([] = fine)."""
    try:
        mol = Chem.MolFromMolBlock(block, removeHs=False)
    except Exception:
        mol = None
    if mol is None:
        return ["SDF cannot be read by RDKit"]
    problems = []
    conf = mol.GetConformer() if mol.GetNumConformers() else None
    is_3d = conf is not None and any(abs(conf.GetAtomPosition(i).z) > 1e-4 for i in range(mol.GetNumAtoms()))
    if not is_3d:
        problems.append("SDF is flat (2D)")
    else:
        Chem.AssignStereochemistryFrom3D(mol)
    if ref_key:
        try:
            k = Chem.MolToInchiKey(Chem.RemoveHs(mol))
        except Exception:
            k = ""
        if k and k[:14] != ref_key[:14]:
            problems.append("SDF is a different structure than the SMILES")
        elif k and k != ref_key:
            problems.append("SDF stereo differs from the SMILES")
    return problems


def verify_structure(info, use_pubchem, notes, flags):
    """Cross-checks SMILES, InChIKey and CID of one compound and fixes what can be fixed safely.
    notes: what was confirmed or corrected; flags: what a person should check."""
    smi_key = inchikey_of_smiles(info["SMILES"]) if info["SMILES"] else ""
    if info["SMILES"] and not smi_key:
        flags.append("SMILES rejected by RDKit")
    src_key = info.get("InChIKey", "")
    if smi_key and src_key:
        if smi_key == src_key:
            notes.append("SMILES = IMPPAT InChIKey")
        elif smi_key[:14] == src_key[:14]:
            flags.append("stereo in SMILES differs from IMPPAT InChIKey")
        else:
            flags.append("SMILES does not match IMPPAT InChIKey")
    key = smi_key or src_key
    info["InChIKey"] = key
    if not use_pubchem:
        return
    if not key and info["CID"]:
        # only a CID (e.g. found by name): take the structure from PubChem
        smi, k = pubchem_props_from_cid(info["CID"])
        if smi:
            info["SMILES"], info["InChIKey"] = smi, (inchikey_of_smiles(smi) or k)
            notes.append("SMILES from PubChem CID")
        return
    if not key:
        return
    cids = pubchem_cids_by_inchikey(key)
    if cids is None:
        flags.append("PubChem did not answer: CID not checked")
    elif cids:
        if info["CID"] and info["CID"] in cids:
            notes.append("CID confirmed by PubChem (same InChIKey)")
        elif info["CID"]:
            notes.append(f"CID corrected {info['CID']} -> {cids[0]} (PubChem record with the same InChIKey)")
            info["CID"] = cids[0]
        else:
            info["CID"] = cids[0]
            notes.append("CID from PubChem by InChIKey (exact structure)")
    else:
        if info["CID"]:
            _, cid_key = pubchem_props_from_cid(info["CID"])
            if cid_key and cid_key[:14] == key[:14]:
                flags.append(f"CID {info['CID']} has different stereo than the SMILES")
            elif cid_key:
                flags.append(f"CID {info['CID']} is a different structure than the SMILES")
            else:
                flags.append("CID not found on PubChem")
        else:
            notes.append("no PubChem record with this exact structure")


def rdkit_3d_sdf(name, smiles):
    """3D structure made with RDKit (ETKDGv3 + MMFF94s, best of 5 conformers).
    Returns (sdf, problem): problem is '' when the 3D structure is clean."""
    res = generate_3d_conformer(name or "compound", smiles, num_confs=5, max_iters=500)
    if res.get("Status") == "Success":
        return res.get("SDF_Block"), ""
    try:
        mol = Chem.MolFromSmiles(smiles)
        unset = [c for c in Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False) if c[1] == "?"]
    except Exception:
        unset = []
    if unset:
        return res.get("SDF_Block"), f"SMILES leaves {len(unset)} stereocentre(s) open, RDKit 3D picked one form"
    return res.get("SDF_Block"), "RDKit 3D: " + (res.get("Error_Reason") or "check geometry")


# ---------- Per-compound enrichment ----------
def _process_compound(imphy_id, name, opts, state, pre=None):
    """Fills CID, SMILES, InChIKey and SDF for one IMPPAT compound and checks them.
    pre: values the user's browser already read from IMPPAT (bookmark file / paste).
    state['imppat_blocked'] is shared: after the first 403, IMPPAT is not called again."""
    pre = pre or {}
    info = {"CID": pre.get("CID", ""), "SMILES": pre.get("SMILES", ""), "InChIKey": pre.get("InChIKey", ""),
            "SDF_Block": None, "SDF_Type": "", "Source": "", "Check": "", "Notes": ""}
    src, notes, flags = [], [], []
    by_name = False
    if info["CID"] or info["SMILES"]:
        src.append("CID/SMILES: IMPPAT (read in your browser)")

    if opts["details"]:
        if not (info["CID"] or info["SMILES"]) and not state["imppat_blocked"]:
            try:
                info["CID"], info["SMILES"], info["InChIKey"] = imppat_compound_details(imphy_id)
                if info["CID"] or info["SMILES"]:
                    src.append("CID/SMILES: IMPPAT")
            except ImppatBlocked:
                state["imppat_blocked"] = True
            except Exception:
                pass
        if opts["pubchem"] and not info["CID"] and not info["SMILES"] and name:
            info["CID"], info["SMILES"] = pubchem_by_name(name)
            if info["CID"]:
                by_name = True
                src.append("CID/SMILES: PubChem by name")
                flags.append("found on PubChem by NAME only: check it is the right compound")
        if opts.get("verify", True):
            verify_structure(info, opts["pubchem"], notes, flags)
        elif opts["pubchem"] and info["CID"] and not info["SMILES"]:
            info["SMILES"] = pubchem_smiles_from_cid(info["CID"])
        if not info["SMILES"] and not info["CID"]:
            flags.append("no structure found")

    if opts["sdf"]:
        ref_key = info.get("InChIKey", "")
        candidates = []
        if pre.get("SDF"):
            candidates.append(lambda: (pre["SDF"], "3D (IMPPAT)"))
        elif not state["imppat_blocked"]:
            def _from_imppat():
                try:
                    return imppat_sdf(imphy_id, opts["allow_2d"])
                except ImppatBlocked:
                    state["imppat_blocked"] = True
                except Exception:
                    pass
                return None, ""
            candidates.append(_from_imppat)
        if opts["pubchem"] and info["CID"]:
            candidates.append(lambda: pubchem_sdf(info["CID"], opts["allow_2d"]))
        rejected = []
        for get_sdf in candidates:
            block, kind = get_sdf()
            if not block:
                continue
            problems = check_sdf_block(block, ref_key) if opts.get("verify", True) else []
            serious = [p for p in problems if "different structure" in p or "cannot be read" in p]
            if serious:
                rejected.append(f"{kind} SDF rejected ({serious[0]})")
                continue
            info["SDF_Block"], info["SDF_Type"] = block, kind
            flags.extend(p for p in problems if not (p == "SDF is flat (2D)" and kind.startswith("2D")))
            break
        notes.extend(rejected)
        if info["SDF_Block"] is None and opts.get("rdkit3d", True) and info["SMILES"] and ref_key \
                and not any(f.startswith(("SMILES rejected", "SMILES does not match")) for f in flags):
            block, problem = rdkit_3d_sdf(name, info["SMILES"])
            if block:
                info["SDF_Block"], info["SDF_Type"] = block, "3D (RDKit from SMILES)"
                if problem:
                    flags.append(problem)
        if info["SDF_Block"] is None:
            info["SDF_Type"] = "Not available"

    if by_name and any(n.startswith("CID confirmed") for n in notes):
        notes = [n for n in notes if not n.startswith("CID confirmed")]
    info["Source"] = "; ".join(src) if src else ("Not found" if opts["details"] else "")
    info["Notes"] = "; ".join(notes)
    if flags:
        info["Check"] = "CHECK: " + "; ".join(dict.fromkeys(flags))
    elif any(n.startswith("CID corrected") for n in notes):
        info["Check"] = "OK (corrected)"
    elif any(n.startswith(("SMILES = IMPPAT", "CID confirmed", "CID from PubChem by InChIKey")) for n in notes):
        info["Check"] = "OK (verified)"
    elif opts["details"]:
        info["Check"] = "Not verified"
    return imphy_id, info


def enrich_plant_rows(rows, fetch_details=True, use_pubchem=True, fetch_sdf=True, allow_2d=False,
                      workers=4, progress_cb=None, try_imppat=True, verify=True, rdkit3d=True):
    """Looks up each unique IMPPAT ID once and fills CID, SMILES, InChIKey and SDF, then checks them.
    Returns (rows, imppat_was_blocked)."""
    opts = {"details": fetch_details, "pubchem": use_pubchem, "sdf": fetch_sdf, "allow_2d": allow_2d,
            "verify": verify, "rdkit3d": rdkit3d}
    state = {"imppat_blocked": not try_imppat}
    names, pres = {}, {}
    for r in rows:
        names.setdefault(r["IMPPAT ID"], r["Phytochemical name"])
        p = pres.setdefault(r["IMPPAT ID"], {})
        for k in ("SMILES", "InChIKey", "CID", "SDF"):
            if r.get("pre_" + k) and not p.get(k):
                p[k] = r["pre_" + k]
    details = {}
    if names and (fetch_details or fetch_sdf):
        # IMPPAT is called one request at a time (see imppat_get); PubChem fallbacks still overlap
        with ThreadPoolExecutor(max_workers=max(1, min(workers, 2))) as ex:
            futs = [ex.submit(_process_compound, i, n, opts, state, pres.get(i)) for i, n in names.items()]
            for n, f in enumerate(as_completed(futs), start=1):
                k, v = f.result()
                details[k] = v
                if progress_cb:
                    progress_cb(n, len(names))
    out = []
    for r in rows:
        d = details.get(r["IMPPAT ID"], {})
        base = {k: v for k, v in r.items() if not k.startswith("pre_")}
        out.append({
            **base,
            "CID": d.get("CID", r.get("pre_CID", "")),
            "SMILES": d.get("SMILES", r.get("pre_SMILES", "")),
            "InChIKey": d.get("InChIKey", r.get("pre_InChIKey", "")),
            "SDF_Type": d.get("SDF_Type", ""),
            "Source": d.get("Source", ""),
            "Check": d.get("Check", ""),
            "Notes": d.get("Notes", ""),
            "SDF_Block": d.get("SDF_Block"),
        })
    return out, (state["imppat_blocked"] and try_imppat)


IMPPAT_BLOCKED_HELP = (
    "IMPPAT still refused the app (HTTP 403) after several slow retries. Wait a few minutes and try again, "
    "or check that the plant page opens in your browser. IMPPAT can refuse requests from scripts while it still opens in a normal browser. "
    "Switch to 'Copy-paste from IMPPAT': open the plant page in your browser, press Ctrl+A then Ctrl+C, and paste it into the app. "
    "(Or save the page with Ctrl+S as 'Webpage, HTML only' and upload the file.)"
)


def fetch_plant_table_from_imppat(raw_input):
    """Returns (rows, plant_label). Raises ValueError with a clear reason when it fails."""
    url, label = plant_url_and_label(raw_input)
    try:
        r = imppat_get(url)
    except ImppatBlocked:
        raise ValueError(IMPPAT_BLOCKED_HELP + f" Page to open: {url}")
    except Exception as e:
        raise ValueError(f"Could not reach IMPPAT ({e}). Check the internet connection, or use 'Copy-paste from IMPPAT'.")
    if r.status_code != 200:
        raise ValueError(f"IMPPAT answered HTTP {r.status_code} for {url}. Use 'Copy-paste from IMPPAT'.")
    rows = parse_imppat_plant_table(r.text)
    if not rows:
        raise ValueError(f"IMPPAT has no phytochemicals listed for '{label}'. Use the scientific name as IMPPAT spells it (for example 'Withania somnifera').")
    for row in rows:
        if not row["Plant name"]:
            row["Plant name"] = label
    return rows, label


def compound_key(row):
    """One id per compound: IMPPAT ID, else PubChem CID, else SMILES, else name."""
    for k in ("IMPPAT ID", "CID", "SMILES", "Phytochemical name"):
        v = str(row.get(k, "") or "").strip()
        if v and v.lower() != "nan":
            return f"{k}:{v}"
    return ""


def unique_compounds(res_df):
    keys = res_df.apply(compound_key, axis=1)
    return res_df.loc[~keys.duplicated()]


QUALITY_COLUMNS = ["Plant name", "IMPPAT ID", "Phytochemical name", "CID", "InChIKey", "Check", "Notes", "Source", "SDF_Type"]


def build_plant_excel(res_df):
    """Sheet 1 'Phytochemicals': the 7 team columns (rows that need checking are yellow).
    Sheet 2 'Quality check': per compound, InChIKey, what was verified or corrected, and sources."""
    output = io.BytesIO()
    from openpyxl.styles import Font, PatternFill, Alignment
    full = res_df.reindex(columns=list(dict.fromkeys(PLANT_EXCEL_COLUMNS + QUALITY_COLUMNS))).fillna("")
    sheets = {
        "Phytochemicals": full[PLANT_EXCEL_COLUMNS],
        "Quality check": unique_compounds(full)[QUALITY_COLUMNS],
    }
    yellow = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, df in sheets.items():
            df.to_excel(writer, index=False, sheet_name=name)
            ws = writer.sheets[name]
            for cell in ws[1]:
                cell.fill = PatternFill(start_color="0B5394", end_color="0B5394", fill_type="solid")
                cell.font = Font(color="FFFFFF", bold=True)
                cell.alignment = Alignment(horizontal="center")
            checks = (full if name == "Phytochemicals" else unique_compounds(full))["Check"].astype(str).tolist()
            for i, chk in enumerate(checks, start=2):
                if chk.startswith("CHECK"):
                    for cell in ws[i]:
                        cell.fill = yellow
            for col in ws.columns:
                max_len = max(len(str(c.value or "")) for c in col) + 4
                ws.column_dimensions[col[0].column_letter].width = min(max_len, 45)
    return output.getvalue()


# ---------- Name-only route: Wikidata (LOTUS) when IMPPAT blocks the app ----------
# Wikidata holds the LOTUS natural-products dataset: "compound found in taxon" (P703) with
# literature references, plus PubChem CID (P662) and SMILES (P2017 isomeric / P233).
# It is open (CC0) and has a public query service meant for programs.
# It has no plant part and no IMPPAT ID: those exist only in IMPPAT.
WIKIDATA_SPARQL = "https://query.wikidata.org/sparql"
WIKIDATA_HEADERS = {
    "User-Agent": "IRC-Chem3D-Studio/3.2 (plant phytochemical lookup; Python requests)",
    "Accept": "application/sparql-results+json",
}
WIKIDATA_QUERY = """
SELECT ?c ?cLabel (SAMPLE(?cid) AS ?CID) (SAMPLE(?iso) AS ?ISO) (SAMPLE(?can) AS ?CAN)
       (GROUP_CONCAT(DISTINCT STRAFTER(STR(?ref), "/entity/"); separator="|") AS ?REFS) WHERE {
  ?t wdt:P225 "__TAXON__" .
  { ?x wdt:P171* ?t . } UNION { ?t wdt:P1420 ?x . } UNION { ?x wdt:P1420 ?t . }
  ?c p:P703 ?st . ?st ps:P703 ?x .
  OPTIONAL { ?st prov:wasDerivedFrom/pr:P248 ?ref . }
  OPTIONAL { ?c wdt:P662 ?cid . }
  OPTIONAL { ?c wdt:P2017 ?iso . }
  OPTIONAL { ?c wdt:P233 ?can . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
GROUP BY ?c ?cLabel
"""
# ?x covers the species itself, its subspecies/varieties (P171*) and its listed synonyms (P1420).
# Since 2025 Wikidata keeps scholarly articles in a separate query graph, so the article's DOI
# cannot be read in this query; the article ids are resolved with wikidata_reference_labels().


def wikidata_plant_compounds(plant_name):
    """Compounds reported in the plant, from Wikidata/LOTUS. One row per compound."""
    taxon = re.sub(r'["\\]', "", plant_name).strip()
    r = requests.get(
        WIKIDATA_SPARQL,
        params={"query": WIKIDATA_QUERY.replace("__TAXON__", taxon), "format": "json"},
        headers=WIKIDATA_HEADERS,
        timeout=90,
    )
    if r.status_code != 200:
        raise ValueError(f"Wikidata answered HTTP {r.status_code}")
    rows = []
    for b in r.json().get("results", {}).get("bindings", []):
        g = lambda k: b.get(k, {}).get("value", "")
        qid = g("c").rsplit("/", 1)[-1]
        refs = [x for x in g("REFS").split("|") if re.match(r"^Q\d+$", x)]
        rows.append({
            "Plant name": taxon,
            "Plant part": "",
            "IMPPAT ID": "",
            "Phytochemical name": g("cLabel"),
            "CID": g("CID"),
            "SMILES": g("ISO") or g("CAN"),
            "Reference": "",
            "Ref_QIDs": refs,
            "Wikidata ID": qid,
        })
    labels = wikidata_reference_labels({q for r in rows for q in r["Ref_QIDs"]})
    for r in rows:
        r["Reference"] = ", ".join(dict.fromkeys(labels.get(q, f"Wikidata:{q}") for q in r.pop("Ref_QIDs")))
    return rows


def wikidata_reference_labels(qids):
    """Article item ids -> 'DOI:...' (or 'PMID:...'), using the Wikidata API (50 ids per call)."""
    qids = sorted(qids)
    out = {}
    for i in range(0, len(qids), 50):
        batch = qids[i:i + 50]
        try:
            r = requests.get(
                "https://www.wikidata.org/w/api.php",
                params={"action": "wbgetentities", "ids": "|".join(batch), "props": "claims", "format": "json"},
                headers={"User-Agent": WIKIDATA_HEADERS["User-Agent"]},
                timeout=60,
            )
            if r.status_code != 200:
                continue
            for q, ent in r.json().get("entities", {}).items():
                claims = ent.get("claims", {})
                def first(pid):
                    try:
                        return claims[pid][0]["mainsnak"]["datavalue"]["value"]
                    except (KeyError, IndexError, TypeError):
                        return None
                doi, pmid = first("P356"), first("P698")
                if doi:
                    out[q] = f"DOI:{doi}"
                elif pmid:
                    out[q] = f"PMID:{pmid}"
        except Exception:
            continue
    return out


def pubchem_title(cid):
    try:
        r = pubchem_get(f"{PUBCHEM_BASE}/cid/{cid}/property/Title/JSON")
        if r.status_code == 200:
            return r.json().get("PropertyTable", {}).get("Properties", [{}])[0].get("Title", "")
    except Exception:
        pass
    return ""


def _process_wikidata_compound(row, opts):
    info = {"CID": row["CID"], "SMILES": row["SMILES"], "Name": row["Phytochemical name"],
            "InChIKey": "", "SDF_Block": None, "SDF_Type": "", "Check": "", "Notes": ""}
    notes, flags = [], []
    src = ["Wikidata (LOTUS)"]
    if opts["pubchem"]:
        if not info["CID"] and info["SMILES"]:
            info["CID"] = pubchem_cid_from_smiles(info["SMILES"])
            if info["CID"]:
                src.append("CID: PubChem by SMILES")
        if info["CID"] and not info["SMILES"]:
            info["SMILES"] = pubchem_smiles_from_cid(info["CID"])
            if info["SMILES"]:
                src.append("SMILES: PubChem")
        if info["CID"] and (not info["Name"] or re.match(r"^Q\d+$", info["Name"])):
            info["Name"] = pubchem_title(info["CID"]) or info["Name"]
    verify_structure(info, opts["pubchem"], notes, flags)
    if opts["sdf"]:
        if opts["pubchem"] and info["CID"]:
            block, kind = pubchem_sdf(info["CID"], opts["allow_2d"])
            problems = check_sdf_block(block, info["InChIKey"]) if block else []
            if block and not any("different structure" in p or "cannot be read" in p for p in problems):
                info["SDF_Block"], info["SDF_Type"] = block, kind
                flags.extend(p for p in problems if not (p == "SDF is flat (2D)" and kind.startswith("2D")))
            elif block:
                notes.append(f"{kind} SDF rejected ({problems[0]})")
        if info["SDF_Block"] is None and opts.get("rdkit3d", True) and info["SMILES"] and info["InChIKey"] \
                and not any(f.startswith(("SMILES rejected", "SMILES does not match")) for f in flags):
            block, problem = rdkit_3d_sdf(info["Name"], info["SMILES"])
            if block:
                info["SDF_Block"], info["SDF_Type"] = block, "3D (RDKit from SMILES)"
                if problem:
                    flags.append(problem)
        if info["SDF_Block"] is None:
            info["SDF_Type"] = "Not available"
    info["Source"] = "; ".join(src)
    info["Notes"] = "; ".join(notes)
    if flags:
        info["Check"] = "CHECK: " + "; ".join(dict.fromkeys(flags))
    elif any(n.startswith("CID corrected") for n in notes):
        info["Check"] = "OK (corrected)"
    elif any(n.startswith(("CID confirmed", "CID from PubChem by InChIKey")) for n in notes):
        info["Check"] = "OK (verified)"
    else:
        info["Check"] = "Not verified"
    return row["Wikidata ID"], info


def enrich_wikidata_rows(rows, use_pubchem=True, fetch_sdf=True, allow_2d=False, workers=4, progress_cb=None,
                         rdkit3d=True):
    opts = {"pubchem": use_pubchem, "sdf": fetch_sdf, "allow_2d": allow_2d, "rdkit3d": rdkit3d}
    details = {}
    with ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as ex:
        futs = [ex.submit(_process_wikidata_compound, r, opts) for r in rows]
        for n, f in enumerate(as_completed(futs), start=1):
            k, v = f.result()
            details[k] = v
            if progress_cb:
                progress_cb(n, len(rows))
    out = []
    for r in rows:
        d = details[r["Wikidata ID"]]
        out.append({
            "Plant name": r["Plant name"], "Plant part": "", "IMPPAT ID": "",
            "Phytochemical name": d["Name"], "CID": d["CID"], "SMILES": d["SMILES"],
            "Reference": r["Reference"], "InChIKey": d["InChIKey"], "SDF_Type": d["SDF_Type"],
            "Source": d["Source"], "Check": d["Check"], "Notes": d["Notes"], "SDF_Block": d["SDF_Block"],
        })
    # rows without any id are useless for docking: keep them, but list the useful ones first
    out.sort(key=lambda x: (x["CID"] == "", x["Phytochemical name"].lower()))
    return out


def get_plant_compounds_by_name(raw_input, opts, workers, progress_cb, state):
    """Name-only route. Tries IMPPAT once; if IMPPAT blocks the app (or lacks the plant),
    uses Wikidata/LOTUS. Returns (rows, label, source_text)."""
    url, label = plant_url_and_label(raw_input)
    imppat_note = ""
    if not state.get("imppat_blocked"):
        try:
            r = imppat_get(url)
            rows = parse_imppat_plant_table(r.text) if r.status_code == 200 else []
            if rows:
                for row in rows:
                    if not row["Plant name"]:
                        row["Plant name"] = label
                rows, blocked = enrich_plant_rows(rows, opts["details"], opts["pubchem"], opts["sdf"],
                                                  opts["allow_2d"], workers, progress_cb,
                                                  verify=opts.get("verify", True), rdkit3d=opts.get("rdkit3d", True))
                return rows, label, "IMPPAT" + (" (CID/SMILES/SDF from PubChem)" if blocked else "")
            imppat_note = "not listed in IMPPAT"
        except ImppatBlocked:
            state["imppat_blocked"] = True
        except Exception:
            imppat_note = "IMPPAT unreachable"
    if state.get("imppat_blocked"):
        imppat_note = "IMPPAT blocked the app"
    try:
        rows = wikidata_plant_compounds(label)
    except Exception as e:
        raise ValueError(f"{imppat_note}, and Wikidata failed too ({e}). Use 'Copy-paste from IMPPAT'.")
    if not rows:
        raise ValueError(f"No compounds found for '{label}' ({imppat_note}; Wikidata has none under this exact scientific name). Check the spelling, or use 'Copy-paste from IMPPAT'.")
    rows = enrich_wikidata_rows(rows, opts["pubchem"], opts["sdf"], opts["allow_2d"], workers, progress_cb,
                                rdkit3d=opts.get("rdkit3d", True))
    return rows, label, f"Wikidata/LOTUS ({imppat_note}: no plant part or IMPPAT ID)"


# ==============================================================================
# MODULE 5 & 6 ENGINE: SYNTHEMOL-STYLE COMBINATORIAL GENERATION + FILTERING
# Reaction SMARTS adapted from SyntheMol (Swanson et al., Nature Mach. Intell. 2024;
# Mol. Syst. Biol. 2026) - Enamine REAL reaction templates, MIT licensed code.
# ==============================================================================
import json as _json
import math as _math
import random as _random
import itertools as _itertools
from collections import Counter as _Counter

from rdkit import RDLogger as _RDLogger
from rdkit.Chem import Crippen as _Crippen, QED as _QED, DataStructs as _DataStructs
from rdkit.Chem import rdMolDescriptors as _rdMD
from rdkit.Chem import rdFingerprintGenerator as _rdFP

_RDLogger.DisableLog("rdApp.*")

APP_DIR = os.path.dirname(os.path.abspath(__file__))

REAL_REACTION_JSON = '{"reactions":[{"reactants":["[H]C([H])([H])C(OC(=O)[N:1]([*:2])[*:3])(C([H])([H])[H])C([H])([H])[H].[*:4][#7:5]([H])[*:6]","[OH,O-][C:7]([*:8])=[O:9]","[OH,O-][C:10]([*:11])=[O:12]"],"product":"[*:4][#7:5]([*:6])[C:7](=[O:9])[*:8].[*:3][N:1]([*:2])[C:10](=[O:12])[*:11]","reaction_id":275592},{"reactants":["[*:1][#7:2]([H])[*:3]","[OH,O-][C:4]([*:5])=[O:6]"],"product":"[*:5][C:4](=[O:6])[#7:2]([*:1])[*:3]","reaction_id":22},{"reactants":["[*:1][#7:2]([H])[*:3]","[OH,O-][C:4]([*:5])=[O:6]"],"product":"[*:5][C:4](=[O:6])[#7:2]([*:1])[*:3]","reaction_id":11},{"reactants":["[*:1][#7:2]([H])[*:3]","[OH,O-][C:4]([*:5])=[O:6]"],"product":"[*:5][C:4](=[O:6])[#7:2]([*:1])[*:3]","reaction_id":527},{"reactants":["[*:1][#7:2]([H])[*:3]","[OH,O-][C:4]([*:5])=[O:6]"],"product":"[*:5][C:4](=[O:6])[#7:2]([*:1])[*:3]","reaction_id":240690,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:1][#7:2]([H])[*:3]","[*:4][#7:5]([H])[*:6]"],"product":"O=C([#7:2]([*:1])[*:3])[#7:5]([*:4])[*:6]","reaction_id":2430},{"reactants":["[*:1][#7:2]([H])[*:3]","[*:4][#7:5]([H])[*:6]"],"product":"O=C([#7:2]([*:1])[*:3])[#7:5]([*:4])[*:6]","reaction_id":2708},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":2230},{"reactants":["[*:1][#7:2]([H])[*:3]","[*:4][#7:5]([H])[*:6]"],"product":"O=C(C(=O)[#7:2]([*:1])[*:3])[#7:5]([*:4])[*:6]","reaction_id":2718},{"reactants":["[*:1][#7:2]([H])[*:3]","[O:4]=[S:5](=[O:6])([F,Cl,Br,I])[*:7]"],"product":"[O:4]=[S:5](=[O:6])([*:7])[#7:2]([*:1])[*:3]","reaction_id":40},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":27},{"reactants":["[*:4][#7:5]([H])[H:6]","[*:1][#7:2]([H])[*:3]"],"product":"O=C(C(=O)[#7:2]([*:1])[*:3])[#7:5]([*:4])[H:6]","reaction_id":271948,"post":["BOC_CLEAVAGE"]},{"reactants":["[H][O:1][C:2]([*:3])=[O:4]","[F,Cl,Br,I][*:5]"],"product":"[O:4]=[C:2]([*:3])[O:1][*:5]","reaction_id":1458},{"reactants":["[*:1][#7:2]([H])[*:4]","[F,Cl,Br,I][*:3]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":7,"sub_reaction_id":1},{"reactants":["[*:1][S,O:2]([H])","[F,Cl,Br,I][*:3]"],"product":"[*:1][S,O:2]([*:3])","reaction_id":7,"sub_reaction_id":2},{"reactants":["[H]O[C:3]([C:4]([H])([H])[N:5]([H])[C:6]([*:7])=[O:8])=[O:9]","[*:1][C:2]([H])=O"],"product":"[H]/[C:2](=[C:4]1/[N:5]=[C:6]([*:7])[O:8][C:3]1=[O:9])[*:1]","reaction_id":10},{"reactants":["[*:5][#7:6]([H])[*:7]","[H]C([H])([H])C([H])([H])O[C:1]([H])=[C:2]([*:3])[*:4]"],"product":"[*:5][#7:6]([*:7])[C:1]([H])=[C:2]([*:3])[*:4]","reaction_id":17},{"reactants":["[*:1][#7:2]([H])[*:4]","[F,Cl,Br,I][*:3]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":34,"sub_reaction_id":1},{"reactants":["[*:1][S,O:2]([H])","[F,Cl,Br,I][*:3]"],"product":"[*:1][S,O:2]([*:3])","reaction_id":34,"sub_reaction_id":2},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":38},{"reactants":["[H][N:1]([*:2])[C:3](=[S:4])[N:5]([H])[N:6]([H])[H]","[H][C:7]([F,Cl,Br,I])([*:8])[C:9](=O)[*:10]"],"product":"[H][N:1]([*:2])[C:3]1=[N:5][N:6]=[C:9]([*:10])[C:7]([H])([*:8])[S:4]1","reaction_id":41},{"reactants":["[H][N:5]([H])[c:6][c:7][C:8]([#6:9])=O","[H][C:1]([H])([*:2])[C:3](=O)[*:4]"],"product":"[#6:9][c:8]1[c:7][c:6][n:5][c:3]([*:4])[c:1]1[*:2]","reaction_id":42},{"reactants":["[H][N:6]([H])[C:7](=[S:8])[*:9]","[H][C:1]([F,Cl,Br,I])([*:2])[C:3](=O)[*:4]"],"product":"[*:9][c:7]1[n:6][c:3]([*:4])[c:1]([*:2])[s:8]1","reaction_id":43},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":44},{"reactants":["[H][N:1]([H])[N:2]([H])[*:3]","[*:9][C:4]([H])([C:5](=O)[*:6])[C:7](=O)[*:8]"],"product":"[*:9][c:4]1[c:7]([*:8])[n:1][n:2]([*:3])[c:5]1[*:6]","reaction_id":49,"sub_reaction_id":1},{"reactants":["[H][N:1]([H])[N:2]([H])[*:3]","[H][C:4]([*:10])([C:5](=O)[*:6])[C:7]([H])([*:11])[C:8](=O)[*:9]"],"product":"[H][C:7]1([*:11])[C:8]([*:9])=[N:1][N:2]([*:3])[C:5]([H])([*:6])[C:4]1([*:10])[H]","reaction_id":49,"sub_reaction_id":2},{"reactants":["[H][N:1]([H])[N:2]([H])[*:3]"],"product":"[H]Oc1c([H])c([H])c([H])c([H])c1C(=O)c1c([H])[n:1][n:2]([*:3])c1[H]","reaction_id":52},{"reactants":["[H][O:1][c:2][c:3][C:4]([H])=O","[H][C:5]([H])([*:6])[F,Cl,Br,I]"],"product":"[H][C:4]1=[C:5]([*:6])[O:1][c:2][c:3]1","reaction_id":55},{"reactants":["[H][N:3]([*:7])[c:4][c:5][N:6]([H])[H]","[H][C:1](=O)[*:2]"],"product":"[c:4]1[N:3]([*:7])[C:1]([*:2])=[N:6][c:5]1","reaction_id":60},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":61},{"reactants":["[F,Cl,Br,I][*:1]","[F,Cl,Br,I][*:2]"],"product":"[*:1]S[*:2]","reaction_id":62},{"reactants":["[*:1][Cl]","[*:2][Cl]"],"product":"O=S(=O)([*:1])[*:2]","reaction_id":1500,"sub_reaction_id":1},{"reactants":["[*:1][Cl]","[*:2]OS(=O)(=O)[*]"],"product":"O=S(=O)([*:1])[*:2]","reaction_id":1500,"sub_reaction_id":2},{"reactants":["[*:1]OS(=O)(=O)[*]","[*:2][Cl]"],"product":"O=S(=O)([*:1])[*:2]","reaction_id":1500,"sub_reaction_id":3},{"reactants":["[*:1]OS(=O)(=O)[*]","[*:2]OS(=O)(=O)[*]"],"product":"O=S(=O)([*:1])[*:2]","reaction_id":1500,"sub_reaction_id":4},{"reactants":["[*:8][#7:6]([H])[*:7]","[H][N:1]([H])[c:2][c:3][C:4]#[N:5]"],"product":"[H]c1[n:1][c:2][c:3][c:4]([#7:6]([*:8])[*:7])[n:5]1","reaction_id":1982},{"reactants":["[*:1][S]([H])","[*:2][Cl]"],"product":"O=S(=O)([*:1])[*:2]","reaction_id":2714,"sub_reaction_id":1},{"reactants":["[*:1][S]([H])","[*:2]OS(=O)(=O)[*]"],"product":"O=S(=O)([*:1])[*:2]","reaction_id":2714,"sub_reaction_id":2},{"reactants":["[H][O:1]/[N:2]=[C:3](\\\\[*:4])[N:5]([H])[H]","[H]O[C:6](=O)[*:7]"],"product":"[*:4][c:3]1[n:2][o:1][c:6]([*:7])[n:5]1","reaction_id":265764},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":269956,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":269982,"post":["BOC_CLEAVAGE"]},{"reactants":["[H][O:1]/[N:2]=[C:3](\\\\[*:4])[N:5]([H])[H]","[H]O[C:6](=O)[*:7]"],"product":"[*:4][c:3]1[n:2][o:1][c:6]([*:7])[n:5]1","reaction_id":270036,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:1][#7:2]([H])[*:3]","O=C(O[C:4](=[O:5])[*:6])[*]"],"product":"[O:5]=[C:4]([*:6])[#7:2]([*:1])[*:3]","reaction_id":270062,"sub_reaction_id":1},{"reactants":["[*:1][#7:2]([H])[*:3]","[*:6][C:4](=[O:5])[F,Cl,Br,I]"],"product":"[O:5]=[C:4]([*:6])[#7:2]([*:1])[*:3]","reaction_id":270062,"sub_reaction_id":2},{"reactants":["[*:6][#7:1]([H])[*:2]","[H]O[C:3](=[O:4])[*:5]"],"product":"[*:6][#7:1]([*:2])[C:3](=[O:4])[*:5]","reaction_id":270112,"post":["ESTER_HYDROLYSIS_CO2ME","ESTER_HYDROLYSIS_CO2ET"]},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":270122,"post":["ESTER_HYDROLYSIS_CO2ME","ESTER_HYDROLYSIS_CO2ET"]},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":270166,"post":["BOC_CLEAVAGE"]},{"reactants":["[N:1]#[C:2][*:3]","[H]O[C:4](=O)[*:5]"],"product":"[*:3][c:2]1no[c:4]([*:5])[n:1]1","reaction_id":270196},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":270344,"sub_reaction_id":1,"post":["ESTER_HYDROLYSIS_CO2ME","ESTER_HYDROLYSIS_CO2ET"]},{"reactants":["[*:1][S:2]([H])","[F,Cl,Br,I][*:3]"],"product":"[*:1][S:2][*:3]","reaction_id":270344,"sub_reaction_id":2,"post":["ESTER_HYDROLYSIS_CO2ME","ESTER_HYDROLYSIS_CO2ET"]},{"reactants":["[H][O:1]/[N:2]=[C:3](\\\\[*:4])[N:5]([H])[*:6]"],"product":"[*:6][n:5]1[c:3]([*:4])[n:2][o:1]c1=O","reaction_id":270690},{"reactants":["[*:4][#7:5]([H])[*:6]","[O:1]=[C:2]([*:3])O*"],"product":"[*:3][C:2]([#7:5]([*:4])[*:6])=[O:1]","reaction_id":271144,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["[N:1]#[C:2][*:3]","[H]O[C:4](=O)[*:5]"],"product":"[*:3][c:2]1no[c:4]([*:5])[n:1]1","reaction_id":271362,"post":["BOC_CLEAVAGE"]},{"reactants":["OB([*:1])O","[F,Cl,Br,I][*:2]"],"product":"[*:1][*:2]","reaction_id":271570},{"reactants":["[H][N:6]([H])[C:7](=[S:8])[*:9]","[H][C:1]([F,Cl,Br,I])([*:2])[C:3](=O)[*:4]"],"product":"[*:9][c:7]1[n:6][c:3]([*:4])[c:1]([*:2])[s:8]1","reaction_id":272150,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:6][#7:1]([H])[*:2]","[H]O[C:3](=[O:4])[*:5]"],"product":"[*:6][#7:1]([*:2])[C:3](=[O:4])[*:5]","reaction_id":272270,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["[*:6][#7:1]([H])[*:2]","[H]O[C:3](=[O:4])[*:5]"],"product":"[*:6][#7:1]([*:2])[C:3](=[O:4])[*:5]","reaction_id":272430,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":272692,"sub_reaction_id":1,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:1][O:2]([H])","[F,Cl,Br,I][*:3]"],"product":"[*:1][O:2][*:3]","reaction_id":272692,"sub_reaction_id":2,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:1][#7:2]([H])[*:3]","[F,Cl,Br,I][*:4]"],"product":"[*:1][#7:2]([*:3])[*:4]","reaction_id":272710,"sub_reaction_id":1,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["[*:1][O,S:2]([H])","[F,Cl,Br,I][*:3]"],"product":"[*:1][O,S:2][*:3]","reaction_id":272710,"sub_reaction_id":2,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["[*:5][#7:1]([H])[*:2]","[H][#7:3]([*:6])[*:4]"],"product":"[*:5][#7:1]([*:2])C(=O)[#7:3]([*:6])[*:4]","reaction_id":273390,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["[*:6][#7:1]([H])[*:2]","[H][#7:3]([*:4])[*:5]"],"product":"[*:6][N:1](C(=O)[N:3]([*:4])[*:5])[*:2]","reaction_id":273392,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["[*:6][#7:1]([H])[*:2]","[H][#7:3]([*:4])[*:5]"],"product":"[*:6][#7:1](C(=O)[#7:3]([*:4])[*:5])[*:2]","reaction_id":273452,"post":["ESTER_HYDROLYSIS_CO2TBU","CO2F3_REMOVAL"]},{"reactants":["[*:6][#7:1]([H])[*:2]","[H]C([H])(OC(=O)[N:3]([*:4])[*:5])C(F)(F)F"],"product":"[*:6][#7:1](C(=O)[N:3]([*:4])[*:5])[*:2]","reaction_id":273454,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:6][#7:4]([H])[*:5]","[H][#7:1]([*:2])[*:3]"],"product":"[*:6][#7:4](C(=O)[#7:1]([*:2])[*:3])[*:5]","reaction_id":273458,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:6][#7:1]([H])[*:2]","[H][#7:3]([*:4])[*:5]"],"product":"[*:6][#7:1](C(=O)[#7:3]([*:4])[*:5])[*:2]","reaction_id":273464,"post":["BOC_CLEAVAGE"]},{"reactants":["[H][#7:1]([*:2])[*:3]","[*:6][#7:4]([H])[*:5]"],"product":"[*:6][#7:4]([*:5])C(=O)C(=O)[#7:1]([*:2])[*:3]","reaction_id":273494,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["[*:6][#7:4]([H])[*:5]","[H][#7:1]([*:2])[*:3]"],"product":"[*:6][#7:4]([*:5])C(=O)C(=O)[#7:1]([*:2])[*:3]","reaction_id":273496,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:6][#7:1]([H])[*:2]","[H]C([H])(OC(=O)[N:3]([*:4])[*:5])C(F)(F)F"],"product":"[*:6][#7:1](C(=O)[N:3]([*:4])[*:5])[*:2]","reaction_id":273574,"post":["BOC_CLEAVAGE"]},{"reactants":["OB([*:1])O","[F,Cl,Br,I][*:2]"],"product":"[*:1][*:2]","reaction_id":273584,"post":["BOC_CLEAVAGE"]},{"reactants":["[*:6][#7:1]([H])[*:2]","[H]O[C:3](=[O:4])[*:5]"],"product":"[*:6][#7:1]([*:2])[C:3](=[O:4])[*:5]","reaction_id":273652,"post":["ESTER_HYDROLYSIS_CO2TBU"]},{"reactants":["OB([*:1])O","[F,Cl,Br,I][*:2]"],"product":"[*:1][*:2]","reaction_id":273712},{"reactants":["[N-:1]=[N+:2]=[N:3][*:4]","[H][C:5]#[C:6][*:7]"],"product":"[H][c:5]1[c:6]([*:7])[n-0:1][n-0:2][n:3]1[*:4]","reaction_id":273910},{"reactants":["[H]C([H])([H])O/[C:1](=[N:2]/[C;R:3]([*:9])([*:10])[*:11])[C;R:4]([*:12])([*:13])[*:14]","[H][N:5]([H])[N:6]([H])[C:7](=O)[*:8]"],"product":"[*:9][C;R:3]([*:10])([*:11])[n:2]1[c:1]([C;R:4]([*:12])([*:13])[*:14])[n:5][n:6][c:7]1[*:8]","reaction_id":274052},{"reactants":["[H][N:1]([H])[C:2](=[S:3])[*:4]","[H][C:5]([*:6])([F,Cl,Br,I])[C:7](=O)[C:8]#[C:9][Si](C([H])([H])[H])(C([H])([H])[H])C([H])([H])[H]","[N-:10]=[N+:11]=[N:12][*:13]"],"product":"[H][c:9]1[c:8](-[c:7]2[n:1][c:2]([*:4])[s:3][c:5]2[*:6])[n-0:10][n-0:11][n:12]1[*:13]","reaction_id":274972},{"reactants":["[N-:6]=[N+:7]=[N:8][*:9]","[H]O[C:10](=[O:11])[*:12]","[H][C:1]#[C:2][*:3].[H]C([H])([H])C(OC(=O)[N:4]([*:13])[*:5])(C([H])([H])[H])C([H])([H])[H]"],"product":"[*:13][N:4]([*:5])[C:10](=[O:11])[*:12].[H][c:1]1[c:2]([*:3])[n-0:6][n-0:7][n:8]1[*:9]","reaction_id":276010,"sub_reaction_id":1},{"reactants":["[N-:1]=[N+:2]=[N:3][*:4].[H]C([H])([H])C(OC(=O)[N:5]([H])[*:6])(C([H])([H])[H])C([H])([H])[H]","[H]O[C:10](=[O:11])[*:12]","[H][C:7]#[C:8][*:9]"],"product":"[H][N:5]([*:6])[C:10](=[O:11])[*:12].[H][c:7]1[c:8]([*:9])[n-0:1][n-0:2][n:3]1[*:4]","reaction_id":276010,"sub_reaction_id":2},{"reactants":["[H][N:1]([H])[C:2](=S)[N:3]([*:4])[*:5]","[H][N:6]([H])[N:7]([H])[C:8](=O)[*:9]"],"product":"[H][n:1]1[c:8]([*:9])[n:7][n:6][c:2]1[N:3]([*:4])[*:5]","reaction_id":276090},{"reactants":["[H][N:1]([H])[N:2]([H])[C:3](=O)[*:4]","[H][N:5]=[C:6]([*:7])OC([H])([H])[H]"],"product":"[H][n:5]1[c:3]([*:4])[n:2][n:1][c:6]1[*:7]","reaction_id":276670,"sub_reaction_id":1},{"reactants":["[H][N:1]([H])[N:2]([H])[C:3](=O)[*:4]","[H]C([H])([H])C([H])([H])O[C:6](=[N:5][H])[*:7]"],"product":"[H][n:5]1[c:3]([*:4])[n:2][n:1][c:6]1[*:7]","reaction_id":276670,"sub_reaction_id":2},{"reactants":["[*:11][N:2]([H])[c:1][c:3][C:4](=O)[*:5]","[H]O[C:6](=[O:7])[C:8]([*:12])([*:9])[N:10]([H])C(=O)OC(C([H])([H])[H])(C([H])([H])[H])C([H])([H])[H]"],"product":"[c:1]1[N:2]([*:11])[C:6](=[O:7])[C:8]([*:12])([*:9])[N:10]=[C:4]([*:5])[c:3]1","reaction_id":276770},{"reactants":["[H]C([H])([H])O[C:1]1=[N:2][C:3]([H])([H])[O,CH2:4][O,CH2:5][C:6]1([H])[H]","[H][N:7]([H])[N:8]([H])[C:9](=O)[*:10]"],"product":"[H][C:6]1([H])[O,CH2:5][O,CH2:4][C:3]([H])([H])[n:2]2[c:9]([*:10])[n:8][n:7][c:1]21","reaction_id":279370,"post":["BOC_CLEAVAGE"]}],"posts":{"BOC_CLEAVAGE":{"reactants":["[H]C([H])([H])C([O][C](=[O])[*:1])(C([H])([H])[H])C([H])([H])[H]"],"product":"[H][*:1]"},"ESTER_HYDROLYSIS_CO2ME":{"reactants":["[H]C([H])([H])[O:2][C:3]([*:1])=[O:4]"],"product":"[H][O:2][C:3]([*:1])=[O:4]"},"ESTER_HYDROLYSIS_CO2ET":{"reactants":["[H]C([H])([H])C([H])([H])[O:2][C:3]([*:1])=[O:4]"],"product":"[H][O:2][C:3]([*:1])=[O:4]"},"ESTER_HYDROLYSIS_CO2TBU":{"reactants":["[H]C([H])([H])C([O:2][C:3](=[O:4])[*:1])(C([H])([H])[H])C([H])([H])[H]"],"product":"[H][O:2][C:3]([*:1])=[O:4]"},"CO2F3_REMOVAL":{"reactants":["[H]C([H])([O][C](=[O])[*:1])C(F)(F)F"],"product":"[H][*:1]"}}}'

# The 13 Enamine REAL reactions used in the original SyntheMol antibiotics paper
SYN_ORIGINAL_13 = [275592, 22, 11, 527, 2430, 2708, 240690, 2230, 2718, 40, 1458, 271948, 27]

SYN_BB_FILE_CANDIDATES = [
    "building_blocks.csv",
    "synthemol_building_blocks.csv",
    os.path.join("synthemol_data", "building_blocks.csv"),
    os.path.join("data", "building_blocks.csv"),
]

_MORGAN_GEN = _rdFP.GetMorganGenerator(radius=2, fpSize=2048)


def morgan_fp(mol):
    return _MORGAN_GEN.GetFingerprint(mol)


# ---------- Synthetic accessibility (RDKit contrib sascorer) ----------
def _load_sascorer():
    try:
        import sys
        from rdkit.Chem import RDConfig
        sa_path = os.path.join(RDConfig.RDContribDir, "SA_Score")
        if sa_path not in sys.path:
            sys.path.append(sa_path)
        import sascorer
        return sascorer
    except Exception:
        return None


_SASCORER = _load_sascorer()


def sa_score(mol):
    if _SASCORER is None:
        return None
    try:
        return round(float(_SASCORER.calculateScore(mol)), 2)
    except Exception:
        return None


# ---------- Reaction machinery ----------
def _strip_atom_map(smarts):
    return re.sub(r":\d+", "", smarts)


_SYN_MOL_CACHE = {}


def syn_mol_with_hs(smiles):
    """SMILES -> RDKit Mol with explicit Hs (SyntheMol SMARTS need explicit H atoms)."""
    cached = _SYN_MOL_CACHE.get(smiles, 0)
    if cached == 0:
        try:
            mol = Chem.MolFromSmiles(smiles)
            cached = Chem.AddHs(mol) if mol is not None else None
        except Exception:
            cached = None
        _SYN_MOL_CACHE[smiles] = cached
    return cached


class SynReaction:
    """A single combinatorial reaction template (reactant SMARTS -> product SMARTS)."""

    def __init__(self, reactant_smarts, product_smarts, reaction_id,
                 sub_reaction_id=None, post_reactions=()):
        self.reactant_smarts = list(reactant_smarts)
        self.product_smarts = product_smarts
        self.reaction_id = reaction_id
        self.sub_reaction_id = sub_reaction_id
        self.id = str(reaction_id) if sub_reaction_id is None else f"{reaction_id}_{sub_reaction_id}"
        self.post_reactions = tuple(post_reactions)
        self.queries = [Chem.MolFromSmarts(_strip_atom_map(s)) for s in self.reactant_smarts]
        self.reaction_smarts = ".".join(f"({s})" for s in self.reactant_smarts) + f">>({product_smarts})"
        self.reaction = AllChem.ReactionFromSmarts(self.reaction_smarts)
        self._match_cache = {}

    @property
    def num_reactants(self):
        return len(self.reactant_smarts)

    def reactant_matches(self, smiles):
        """Indices of the reactant slots this molecule can fill."""
        hit = self._match_cache.get(smiles)
        if hit is None:
            mol = syn_mol_with_hs(smiles)
            if mol is None:
                hit = []
            else:
                hit = [i for i, q in enumerate(self.queries)
                       if q is not None and mol.HasSubstructMatch(q)]
            self._match_cache[smiles] = hit
        return hit

    def run(self, reactant_smiles):
        mols = [syn_mol_with_hs(s) for s in reactant_smiles]
        if any(m is None for m in mols):
            return []
        try:
            product_sets = self.reaction.RunReactants(mols)
        except Exception:
            return []
        products = []
        for ps in product_sets:
            if len(ps) != 1:
                continue
            try:
                smi = Chem.MolToSmiles(Chem.RemoveHs(ps[0]))
            except Exception:
                continue
            if smi:
                products.append(smi)
        products = list(dict.fromkeys(products))

        # Post-reactions (Boc cleavage, ester hydrolysis, etc.)
        for post in self.post_reactions:
            final = []
            for p in products:
                loops = 0
                while post.reactant_matches(p) and loops < 50:
                    pp = post.run([p])
                    if len(pp) == 1:
                        p = pp[0]
                        loops += 1
                    else:
                        break
                final.append(p)
            products = list(dict.fromkeys(final))
        return products

    def __str__(self):
        return f"REAL reaction {self.id} ({self.num_reactants} reactants)"


def load_syn_reactions(reaction_set="original13"):
    """Builds the reaction objects. reaction_set: 'original13' or 'all'."""
    data = _json.loads(REAL_REACTION_JSON)
    posts = {name: SynReaction(d["reactants"], d["product"], reaction_id=name)
             for name, d in data["posts"].items()}
    reactions = []
    for d in data["reactions"]:
        if reaction_set == "original13" and d["reaction_id"] not in SYN_ORIGINAL_13:
            continue
        try:
            reactions.append(SynReaction(
                d["reactants"], d["product"], d["reaction_id"], d.get("sub_reaction_id"),
                tuple(posts[n] for n in d.get("post", [])),
            ))
        except Exception:
            continue
    return reactions


# ---------- Building blocks ----------
SYN_DEMO_BUILDING_BLOCKS = [
    ("CC(=O)O", "DEMO_001"), ("OC(=O)c1ccccc1", "DEMO_002"), ("OC(=O)c1ccc(O)cc1", "DEMO_003"),
    ("OC(=O)c1ccc(Cl)cc1", "DEMO_004"), ("OC(=O)c1cccnc1", "DEMO_005"), ("OC(=O)C1CCNCC1", "DEMO_006"),
    ("OC(=O)c1ccc(F)cc1", "DEMO_007"), ("OC(=O)c1cc(OC)ccc1OC", "DEMO_008"), ("OC(=O)CCc1ccccc1", "DEMO_009"),
    ("OC(=O)c1ccco1", "DEMO_010"), ("OC(=O)c1ccsc1", "DEMO_011"), ("OC(=O)C1CC1", "DEMO_012"),
    ("Nc1ccccc1", "DEMO_013"), ("Nc1ccc(O)cc1", "DEMO_014"), ("Nc1ccc(Cl)cc1", "DEMO_015"),
    ("Nc1ccncc1", "DEMO_016"), ("NC1CCNCC1", "DEMO_017"), ("NCc1ccccc1", "DEMO_018"),
    ("NCC1CCCO1", "DEMO_019"), ("Nc1nccs1", "DEMO_020"), ("NC1CCOCC1", "DEMO_021"),
    ("CN(C)CCN", "DEMO_022"), ("Nc1ccc(S(N)(=O)=O)cc1", "DEMO_023"), ("NCCc1c[nH]c2ccccc12", "DEMO_024"),
    ("Brc1ccccc1", "DEMO_025"), ("Clc1ccncc1", "DEMO_026"), ("Brc1ccc(F)cc1", "DEMO_027"),
    ("Clc1ccc(C#N)cc1", "DEMO_028"), ("BrCC1CC1", "DEMO_029"), ("Clc1ncccn1", "DEMO_030"),
    ("Oc1ccccc1", "DEMO_031"), ("Sc1ccccc1", "DEMO_032"), ("Nc1ccc2ccccc2c1", "DEMO_033"),
    ("OC(=O)c1ccc(cc1)C(F)(F)F", "DEMO_034"), ("NC1CCCCC1", "DEMO_035"), ("NCCO", "DEMO_036"),
]


def find_syn_bb_file():
    """Looks for a bundled building blocks CSV next to the app."""
    for base in (APP_DIR, os.getcwd()):
        for name in SYN_BB_FILE_CANDIDATES:
            path = os.path.join(base, name)
            if os.path.isfile(path):
                return path
    return None


@st.cache_data(show_spinner=False)
def load_syn_building_blocks(path, sample_size, seed, mtime):
    """Loads a building blocks CSV (columns: smiles + an ID column) and samples it."""
    df = pd.read_csv(path)
    return _prepare_bb_frame(df, sample_size, seed)


def _prepare_bb_frame(df, sample_size, seed, smiles_col=None, id_col=None):
    cols = {c.lower(): c for c in df.columns}
    smiles_col = smiles_col or cols.get("smiles") or df.columns[0]
    id_col = id_col or cols.get("reagent_id") or cols.get("wxid") or cols.get("id")
    out = pd.DataFrame({"smiles": df[smiles_col].astype(str)})
    out["bb_id"] = df[id_col].astype(str) if id_col else [f"BB_{i+1}" for i in range(len(df))]
    out = out[out["smiles"].str.len() > 0].drop_duplicates(subset=["smiles"])
    if sample_size and len(out) > sample_size:
        out = out.sample(n=int(sample_size), random_state=int(seed))
    return out.reset_index(drop=True)


# ---------- Scoring (property-based; no trained bioactivity model required) ----------
def _window_score(value, low, high, slack):
    if low <= value <= high:
        return 1.0
    dist = low - value if value < low else value - high
    return max(0.0, 1.0 - dist / float(slack))


class SynScorer:
    """Scores a molecule in [0, 1]. Replaces SyntheMol's trained Chemprop model
    with RDKit property objectives, which need no training data or GPU."""

    MODES = ["Drug-likeness (QED)", "Multiparameter (QED + SA + MW + LogP + TPSA)",
             "cLogP window", "Similarity to a reference molecule"]

    def __init__(self, mode, ref_smiles=None, logp_range=(1.0, 4.0),
                 mw_range=(200.0, 500.0), tpsa_range=(20.0, 140.0), weights=None):
        self.mode = mode
        self.logp_range = logp_range
        self.mw_range = mw_range
        self.tpsa_range = tpsa_range
        self.weights = weights or {"qed": 1.0, "sa": 1.0, "logp": 1.0, "mw": 1.0, "tpsa": 1.0}
        self.ref_fp = None
        if ref_smiles:
            ref = Chem.MolFromSmiles(ref_smiles)
            if ref is not None:
                self.ref_fp = morgan_fp(ref)
        self.cache = {}

    @staticmethod
    def properties(smiles):
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return {
            "MolWt": round(Descriptors.MolWt(mol), 2),
            "cLogP": round(_Crippen.MolLogP(mol), 2),
            "HBD": Lipinski.NumHDonors(mol),
            "HBA": Lipinski.NumHAcceptors(mol),
            "TPSA": round(_rdMD.CalcTPSA(mol), 2),
            "RotB": _rdMD.CalcNumRotatableBonds(mol),
            "Rings": _rdMD.CalcNumRings(mol),
            "QED": round(_QED.qed(mol), 3),
            "SA_Score": sa_score(mol),
        }

    def score(self, smiles):
        if smiles in self.cache:
            return self.cache[smiles]
        props = self.properties(smiles)
        if props is None:
            value = 0.0
        elif self.mode == "Drug-likeness (QED)":
            value = props["QED"]
        elif self.mode == "cLogP window":
            value = _window_score(props["cLogP"], self.logp_range[0], self.logp_range[1], 3.0)
        elif self.mode == "Similarity to a reference molecule":
            if self.ref_fp is None:
                value = 0.0
            else:
                mol = Chem.MolFromSmiles(smiles)
                value = _DataStructs.TanimotoSimilarity(self.ref_fp, morgan_fp(mol))
        else:
            sa = props["SA_Score"]
            parts = {
                "qed": props["QED"],
                "sa": 1.0 if sa is None else max(0.0, min(1.0, (10.0 - sa) / 7.0)),
                "logp": _window_score(props["cLogP"], self.logp_range[0], self.logp_range[1], 3.0),
                "mw": _window_score(props["MolWt"], self.mw_range[0], self.mw_range[1], 150.0),
                "tpsa": _window_score(props["TPSA"], self.tpsa_range[0], self.tpsa_range[1], 60.0),
            }
            total_weight = sum(self.weights.get(k, 0.0) for k in parts) or 1.0
            value = sum(self.weights.get(k, 0.0) * v for k, v in parts.items()) / total_weight
        value = float(value)
        self.cache[smiles] = value
        return value


# ---------- Monte Carlo tree search over the combinatorial space ----------
class SynNode:
    """One step of molecule construction: the molecule built so far plus
    any building blocks waiting to be reacted."""

    __slots__ = ("scorer", "explore_weight", "molecules", "bb_smiles", "reaction_log",
                 "num_visits", "total_score", "rollout_num", "_score")

    def __init__(self, scorer, explore_weight, molecules=(), bb_smiles=frozenset(),
                 reaction_log=(), rollout_num=0):
        self.scorer = scorer
        self.explore_weight = explore_weight
        self.molecules = tuple(molecules)
        self.bb_smiles = frozenset(bb_smiles)
        self.reaction_log = tuple(reaction_log)
        self.num_visits = 0
        self.total_score = 0.0
        self.rollout_num = rollout_num
        self._score = None

    @property
    def property_score(self):
        if self._score is None:
            self._score = (sum(self.scorer.score(m) for m in self.molecules) / len(self.molecules)
                           if self.molecules else 0.0)
        return self._score

    @property
    def exploit_score(self):
        return 0.0 if self.num_visits == 0 else self.total_score / self.num_visits

    def explore_score(self, total_visits):
        return self.explore_weight * _math.sqrt(1 + total_visits) / (1 + self.num_visits)

    @property
    def num_reactions(self):
        return len(self.reaction_log)

    def __hash__(self):
        return hash(self.molecules)

    def __eq__(self, other):
        return isinstance(other, SynNode) and self.molecules == other.molecules


class SynGenerator:
    """SyntheMol-style generator: MCTS (or random search) over building blocks
    and reaction templates, guided by a property scorer."""

    def __init__(self, reactions, bb_df, scorer, max_reactions=1, explore_weight=10.0,
                 num_expand_nodes=150, bb_diversity=True, seed=0, search_type="mcts"):
        self.reactions = reactions
        self.building_blocks = bb_df["smiles"].tolist()
        self.bb_id_map = dict(zip(bb_df["smiles"], bb_df["bb_id"]))
        self.scorer = scorer
        self.max_reactions = max(1, int(max_reactions))
        self.explore_weight = explore_weight
        self.num_expand_nodes = int(num_expand_nodes)
        self.bb_diversity = bb_diversity
        self.search_type = search_type
        self.rng = _random.Random(seed)
        self.bb_counts = _Counter()
        self.node_map = {}
        self.node_to_children = {}
        self.rollout_num = 0
        self.reactant_to_bbs = {}

    # --- pre-compute which building blocks fit each reactant slot ---
    def precompute_matches(self, progress_cb=None):
        pattern_to_bbs, patterns = {}, []
        for rxn in self.reactions:
            for i, smarts in enumerate(rxn.reactant_smarts):
                if smarts not in pattern_to_bbs:
                    pattern_to_bbs[smarts] = []
                    patterns.append((smarts, rxn.queries[i]))
        total = len(patterns)
        for n, (smarts, query) in enumerate(patterns, start=1):
            if query is not None:
                pattern_to_bbs[smarts] = [bb for bb in self.building_blocks
                                          if (syn_mol_with_hs(bb) is not None
                                              and syn_mol_with_hs(bb).HasSubstructMatch(query))]
            if progress_cb:
                progress_cb(n, total)
        for rxn in self.reactions:
            for i, smarts in enumerate(rxn.reactant_smarts):
                self.reactant_to_bbs[(rxn.id, i)] = pattern_to_bbs[smarts]
        self.usable_reactions = [r for r in self.reactions
                                 if all(len(self.reactant_to_bbs[(r.id, i)]) > 0
                                        for i in range(r.num_reactants))]
        return pattern_to_bbs

    # --- node expansion ---
    def next_building_blocks(self, molecules):
        out = []
        for rxn in self.reactions:
            if len(molecules) >= rxn.num_reactants:
                continue
            all_slots = set(range(rxn.num_reactants))
            matches = [rxn.reactant_matches(m) for m in molecules]
            if any(len(m) == 0 for m in matches):
                continue
            for combo in _itertools.product(*matches):
                combo = set(combo)
                if len(combo) == len(molecules):
                    for slot in sorted(all_slots - combo):
                        out += self.reactant_to_bbs.get((rxn.id, slot), [])
        return list(dict.fromkeys(out))

    def reactions_for_molecules(self, molecules):
        matching = []
        for rxn in self.reactions:
            if len(molecules) != rxn.num_reactants:
                continue
            matches = [rxn.reactant_matches(m) for m in molecules]
            if any(len(m) == 0 for m in matches):
                continue
            for combo in _itertools.product(*matches):
                if len(set(combo)) == rxn.num_reactants:
                    matching.append((rxn, dict(zip(molecules, combo))))
        return matching

    def run_all_reactions(self, node):
        product_nodes, seen = [], set()
        for rxn, mol_to_slot in self.reactions_for_molecules(node.molecules):
            ordered = sorted(node.molecules, key=lambda m: mol_to_slot[m])
            products = [p for p in rxn.run(ordered) if p not in seen]
            seen.update(products)
            log_entry = (rxn.id, tuple(self.bb_id_map.get(m, "-1") for m in ordered))
            for product in products:
                product_nodes.append(SynNode(self.scorer, self.explore_weight, (product,),
                                             node.bb_smiles, node.reaction_log + (log_entry,),
                                             self.rollout_num))
        return product_nodes

    def child_nodes(self, node):
        new_nodes = self.run_all_reactions(node)
        next_bbs = self.building_blocks if not node.molecules else self.next_building_blocks(node.molecules)
        if self.num_expand_nodes and len(next_bbs) > self.num_expand_nodes:
            next_bbs = self.rng.sample(next_bbs, self.num_expand_nodes)
        for bb in next_bbs:
            new_nodes.append(SynNode(self.scorer, self.explore_weight,
                                     node.molecules + (bb,), node.bb_smiles | {bb},
                                     node.reaction_log, self.rollout_num))
        return list(dict.fromkeys(new_nodes))

    def mcts_score(self, node, total_visits):
        score = node.exploit_score + node.property_score * node.explore_score(total_visits)
        if self.bb_diversity and node.molecules:
            max_count = max((self.bb_counts[b] for b in node.bb_smiles), default=0)
            score /= _math.exp(max(0, max_count - 1) / 100.0)
        return score

    def rollout(self, node, depth=0):
        if node.num_reactions >= self.max_reactions or depth > 12:
            return node
        children = self.node_to_children.get(node)
        if children is None:
            children = [self.node_map.get(c, c) for c in self.child_nodes(node)]
            for child in children:
                if len(child.molecules) == 1 and child not in self.node_map:
                    self.node_map[child] = child
                    self.bb_counts.update(child.bb_smiles)
            self.node_to_children[node] = children
        if not children:
            return node
        if self.search_type == "random":
            selected = self.rng.choice(children)
        else:
            total_visits = sum(c.num_visits for c in children)
            selected = max(children, key=lambda c: self.mcts_score(c, total_visits))
        best = self.rollout(selected, depth + 1)
        selected.num_visits += 1
        selected.total_score += best.property_score
        return best if best.property_score >= node.property_score else node

    def generate(self, n_rollout, progress_cb=None, time_limit=None):
        root = SynNode(self.scorer, self.explore_weight)
        start = time.time()
        stopped_early = False
        for i in range(int(n_rollout)):
            self.rollout_num = i + 1
            self.rollout(root)
            if progress_cb and ((i + 1) % 2 == 0 or i + 1 == n_rollout):
                progress_cb(i + 1, int(n_rollout), len(self.node_map))
            if time_limit and time.time() - start > time_limit:
                stopped_early = True
                break
        nodes = [n for n in self.node_map.values()
                 if len(n.molecules) == 1 and n.num_reactions > 0]
        nodes.sort(key=lambda n: n.property_score, reverse=True)
        return nodes, stopped_early


def syn_nodes_to_frame(nodes, scorer):
    """Turns generated nodes into the output table with molecular properties."""
    rows = []
    for idx, node in enumerate(nodes, start=1):
        smiles = node.molecules[0]
        props = scorer.properties(smiles) or {}
        reaction_ids = ", ".join(entry[0] for entry in node.reaction_log)
        bb_ids = ", ".join(dict.fromkeys(bb for entry in node.reaction_log for bb in entry[1]))
        rows.append({
            "ID": f"SYN_{idx:05d}",
            "SMILES": smiles,
            "Score": round(node.property_score, 4),
            "Num_Reactions": node.num_reactions,
            "Reaction_IDs": reaction_ids,
            "Building_Block_IDs": bb_ids,
            "Rollout": node.rollout_num,
            **props,
        })
    return pd.DataFrame(rows)


# ---------- Module 6: novelty / activity / diversity filtering ----------
def smiles_to_fps(smiles_list):
    fps, valid_idx = [], []
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is not None:
            fps.append(morgan_fp(mol))
            valid_idx.append(i)
    return fps, valid_idx


def nearest_neighbor_similarity(query_smiles, reference_smiles, metric="tanimoto",
                                alpha=0.5, beta=0.5, progress_cb=None):
    """Highest similarity of every query molecule to any reference molecule."""
    ref_fps, _ = smiles_to_fps(reference_smiles)
    sims, neighbors = [], []
    total = len(query_smiles)
    for i, smi in enumerate(query_smiles, start=1):
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None or not ref_fps:
            sims.append(None)
            neighbors.append("")
        else:
            fp = morgan_fp(mol)
            if metric == "tversky":
                values = [_DataStructs.TverskySimilarity(fp, r, alpha, beta) for r in ref_fps]
            else:
                values = _DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
            best = int(max(range(len(values)), key=lambda j: values[j]))
            sims.append(round(float(values[best]), 4))
            neighbors.append(str(reference_smiles[best]))
        if progress_cb and (i % 25 == 0 or i == total):
            progress_cb(i, total)
    return sims, neighbors


def cluster_molecules(smiles_list, num_clusters):
    """Clusters molecules on Morgan fingerprints (KMeans, Butina fallback)."""
    fps, valid_idx = smiles_to_fps(smiles_list)
    labels = [None] * len(smiles_list)
    if not fps:
        return labels, "No valid molecules to cluster."
    num_clusters = max(1, min(int(num_clusters), len(fps)))
    try:
        from sklearn.cluster import KMeans
        arrays = []
        for fp in fps:
            arr = np.zeros((2048,), dtype=np.int8)
            _DataStructs.ConvertToNumpyArray(fp, arr)
            arrays.append(arr)
        km = KMeans(n_clusters=num_clusters, random_state=0, n_init=10).fit(np.array(arrays))
        for pos, idx in enumerate(valid_idx):
            labels[idx] = int(km.labels_[pos])
        return labels, f"KMeans clustering into {num_clusters} clusters."
    except Exception:
        from rdkit.ML.Cluster import Butina
        dists = []
        for i in range(1, len(fps)):
            sims = _DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
            dists.extend(1.0 - s for s in sims)
        clusters = Butina.ClusterData(dists, len(fps), 0.4, isDistData=True)
        for cluster_id, cluster in enumerate(clusters):
            for pos in cluster:
                labels[valid_idx[pos]] = int(cluster_id)
        return labels, f"Butina clustering (0.4 cutoff) produced {len(clusters)} clusters."


# ================= SIDEBAR BRANDING & ENGINE CONTROLS =================
with st.sidebar:
    st.markdown(f'<div style="padding: 4px 0 12px 0;">{get_logo_html(width_px=210)}</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("#### ⚙️ Compute Engine Parameters")
    num_confs = st.slider("Conformers / Molecule", 1, 50, 10)
    max_iters = st.number_input("Force-Field Max Iterations", 100, 2000, 500, step=100)
    worker_threads = st.slider("Parallel Worker Threads", 1, 8, 4)

    st.markdown("---")
    st.markdown("#### 📋 Integrated Modules")
    st.markdown("""
<div class="sidebar-spec">
<strong>1. SMILES-to-3D:</strong> RDKit ETKDGv3 + MMFF94s/UFF<br>
<strong>2. PubChem 3D:</strong> Strict 3D SDF via PUG REST API<br>
<strong>3. Lipinski Ro5:</strong> MW, LogP, HBD, HBA + Excel<br>
<strong>4. Plant Ligands:</strong> IMPPAT Plant → Excel (7 cols) & SDF<br>
<strong>5. Generative Design:</strong> SyntheMol MCTS over REAL reactions<br>
<strong>6. Hit Triage:</strong> Novelty → Score → Diversity selection
</div>
    """, unsafe_allow_html=True)

# ================= TOP EXECUTIVE HERO HEADER =================
st.markdown(f"""
<div class="hero-card">
<div class="hero-left">
<h1>IRC <span>Chem3D</span> Studio</h1>
<p>Integrated cheminformatics suite for 3D conformer generation, PubChem retrieval, Lipinski Ro5 screening, plant ligand extraction and SyntheMol-style generative design.</p>
<div class="hero-pills">
<span class="pill-blue">RDKit ETKDGv3 + MMFF94s</span>
<span class="pill-blue">PubChem PUG REST</span>
<span class="pill-green">IMPPAT &rarr; Excel &amp; SDF</span>
<span class="pill-green">Lipinski Ro5</span>
<span class="pill-blue">SyntheMol MCTS</span>
</div>
</div>
<div class="hero-logo">{get_logo_html(width_px=190)}</div>
</div>
""", unsafe_allow_html=True)

# ================= SIX INTEGRATED MODULES =================
mod1, mod2, mod3, mod4, mod5, mod6 = st.tabs([
    "🧬  1. SMILES → 3D",
    "🌐  2. PubChem 3D",
    "💊  3. Lipinski Ro5",
    "🌿  4. Plant Ligands",
    "⚗️  5. Generative Design",
    "🧹  6. Novelty & Diversity"
])

# ==============================================================================
# MODULE 1: SMILES-TO-3D SDF CONVERTER
# ==============================================================================
with mod1:
    st.markdown("""
<div class="section-card">
<div class="card-header">🧬 De Novo 3D Conformer Generation & Force-Field Optimization</div>
<div class="card-desc">Generates 3D molecular structures locally from single or bulk SMILES (text input or CSV upload) using RDKit <b>ETKDGv3</b> and <b>MMFF94s</b>/<b>UFF</b> optimization.</div>
</div>
    """, unsafe_allow_html=True)

    m1_input_type = st.radio("Select Input Source:", ["Paste SMILES (Single or Bulk Lines)", "Upload CSV Dataset (500 – 5,000+ Records)"], horizontal=True, key="rad_m1")
    df_m1_in = None

    if m1_input_type == "Paste SMILES (Single or Bulk Lines)":
        sample_m1 = "Aspirin,CC(=O)OC1=CC=CC=C1C(=O)O\nIbuprofen,CC(C)CC1=CC=C(C=C1)[C@H](C)C(=O)O\nCaffeine,CN1C=NC2=C1C(=O)N(C(=O)N2C)C"
        raw_m1 = st.text_area("SMILES Input Box (Format: 'SMILES' or 'Compound_ID,SMILES' per line):", value=sample_m1, height=140)
        if raw_m1.strip():
            df_m1_in = parse_bulk_text_input(raw_m1, default_prefix="GEN3D")
    else:
        file_m1 = st.file_uploader("Upload CSV File (Must contain a SMILES column)", type=["csv"], key="up_m1")
        if file_m1:
            raw_df1 = pd.read_csv(file_m1)
            st.success(f"Loaded {len(raw_df1):,} rows from CSV.")
            c1, c2 = st.columns(2)
            s_col1 = c1.selectbox("Map SMILES Column:", raw_df1.columns, key="sc1")
            id_col1 = c2.selectbox("Map ID Column:", ["Auto-Generate IDs"] + list(raw_df1.columns), key="ic1")
            df_m1_in = pd.DataFrame({"Input": raw_df1[s_col1]})
            df_m1_in["ID"] = [f"GEN3D_{i+1:05d}" for i in range(len(raw_df1))] if id_col1 == "Auto-Generate IDs" else raw_df1[id_col1].astype(str)

    if df_m1_in is not None and st.button("🚀 Generate 3D SDF Structures", type="primary", key="btn_m1"):
        total = len(df_m1_in)
        progress = st.progress(0)
        status = st.empty()
        results = [None] * total

        with ThreadPoolExecutor(max_workers=worker_threads) as executor:
            futures = {
                executor.submit(generate_3d_conformer, row["ID"], row["Input"], num_confs, max_iters): idx
                for idx, row in df_m1_in.iterrows()
            }
            for i, future in enumerate(as_completed(futures), start=1):
                results[futures[future]] = future.result()
                if i % max(1, total // 40) == 0 or i == total:
                    progress.progress(i / total)
                    status.markdown(f"**Processing Batch:** `{i:,} / {total:,}` compounds completed...")
        status.empty()
        st.session_state["m1_res"] = pd.DataFrame(results)

    if "m1_res" in st.session_state:
        res1 = st.session_state["m1_res"]
        valid1 = res1[res1["SDF_Block"].notnull()]
        failed1 = res1[res1["Status"] != "Success"]

        st.markdown("---")
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Input Records", f"{len(res1):,}")
        k2.metric("Valid 3D SDFs Generated", f"{len(valid1):,}")
        k3.metric("Failed / Warnings", f"{len(failed1):,}")

        sub1, sub2, sub3 = st.tabs(["📊 Optimization Table", "🔬 3D Viewport", "❌ Error Log"])
        with sub1:
            st.dataframe(res1.drop(columns=["SDF_Block"]), use_container_width=True)
        with sub2:
            if len(valid1) > 0:
                v_c1, v_c2 = st.columns([1, 2.2])
                with v_c1:
                    sel1 = st.selectbox("Select Molecule:", valid1["ID"].tolist(), key="sel_v1")
                    row_v1 = valid1[valid1["ID"] == sel1].iloc[0]
                    style1 = st.radio("Render Style:", ["Stick & Sphere", "Stick Only", "Space-Filling (CPK)"], key="st_v1")
                with v_c2:
                    render_3d_viewer(row_v1["SDF_Block"], style1)
            else:
                st.warning("No valid 3D structures available.")
        with sub3:
            if len(failed1) > 0:
                st.dataframe(failed1[["ID", "SMILES", "Status", "Error_Reason"]], use_container_width=True)
            else:
                st.success("Zero errors detected.")

        if len(valid1) > 0:
            st.markdown("#### 💾 Export Generated 3D Structures")
            d1, d2, d3 = st.columns(3)
            d1.download_button("📦 Combined 3D SDF", "".join(valid1["SDF_Block"].tolist()).encode("utf-8"), "IRC_Generated_3D_Combined.sdf", "chemical/x-mdl-sdfile", type="primary", use_container_width=True)
            zip_buf1 = io.BytesIO()
            with zipfile.ZipFile(zip_buf1, "w", zipfile.ZIP_DEFLATED) as zf:
                for _, r in valid1.iterrows():
                    fname = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in str(r["ID"]))
                    zf.writestr(f"{fname}.sdf", r["SDF_Block"])
            d2.download_button("🗂️ Individual SDFs (ZIP)", zip_buf1.getvalue(), "IRC_Generated_3D_Individual.zip", "application/zip", use_container_width=True)
            d3.download_button("📄 Report (CSV)", res1.drop(columns=["SDF_Block"]).to_csv(index=False).encode("utf-8"), "IRC_3D_Generation_Report.csv", "text/csv", use_container_width=True)

# ==============================================================================
# MODULE 2: PUBCHEM COMPOUND & 3D SDF DOWNLOADER
# ==============================================================================
with mod2:
    st.markdown("""
<div class="section-card">
<div class="card-header">🌐 PubChem 3D Conformer Database Retriever</div>
<div class="card-desc">Retrieves pre-computed <b>3D SDF</b> files from PubChem via PUG REST API using CIDs or SMILES. Never falls back to 2D structures when 3D data is unavailable.</div>
</div>
    """, unsafe_allow_html=True)

    m2_input_type = st.radio("Select Query Input:", ["Direct Text Entry (CIDs or SMILES)", "Upload CSV File (CIDs or SMILES)"], horizontal=True, key="rad_m2")
    df_m2_in = None

    if m2_input_type == "Direct Text Entry (CIDs or SMILES)":
        raw_m2 = st.text_area("Enter PubChem CIDs or SMILES (one per line):", value="2244\n3672\n2519\nCC(=O)NC1=CC=C(O)C=C1", height=130)
        if raw_m2.strip():
            df_m2_in = parse_bulk_text_input(raw_m2, default_prefix="PUBCHEM")
    else:
        file_m2 = st.file_uploader("Upload CSV with PubChem CIDs or SMILES", type=["csv"], key="up_m2")
        if file_m2:
            raw_df2 = pd.read_csv(file_m2)
            q_col2 = st.selectbox("Select CID or SMILES Column:", raw_df2.columns, key="qc2")
            df_m2_in = pd.DataFrame({
                "ID": [f"PUB_{i+1:05d}" for i in range(len(raw_df2))],
                "Input": raw_df2[q_col2].astype(str)
            })

    if df_m2_in is not None and st.button("🌐 Retrieve 3D SDFs from PubChem", type="primary", key="btn_m2"):
        total2 = len(df_m2_in)
        prog2 = st.progress(0)
        stat2 = st.empty()
        results2 = []
        for idx, row in df_m2_in.iterrows():
            stat2.markdown(f"**Querying PubChem (`{idx+1}/{total2}`):** `{row['Input']}`...")
            results2.append(fetch_pubchem_3d(row["ID"], row["Input"]))
            prog2.progress((idx + 1) / total2)
            time.sleep(0.22)
        stat2.empty()
        st.session_state["m2_res"] = pd.DataFrame(results2)

    if "m2_res" in st.session_state:
        res2 = st.session_state["m2_res"]
        valid2 = res2[res2["SDF_Block"].notnull()]
        unavail2 = res2[res2["SDF_Block"].isnull()]

        st.markdown("---")
        p1, p2, p3 = st.columns(3)
        p1.metric("Total Queries", f"{len(res2):,}")
        p2.metric("3D SDFs Retrieved", f"{len(valid2):,}")
        p3.metric("3D Unavailable / Errors", f"{len(unavail2):,}")

        st.dataframe(res2.drop(columns=["SDF_Block"]), use_container_width=True)

        if len(valid2) > 0:
            e2_1, e2_2, e2_3 = st.columns(3)
            e2_1.download_button("📦 Combined PubChem 3D SDF", "".join(valid2["SDF_Block"].tolist()).encode("utf-8"), "PubChem_3D_Combined.sdf", "chemical/x-mdl-sdfile", type="primary", use_container_width=True)
            zip_buf2 = io.BytesIO()
            with zipfile.ZipFile(zip_buf2, "w", zipfile.ZIP_DEFLATED) as zf:
                for _, r in valid2.iterrows():
                    zf.writestr(f"CID_{r['CID']}.sdf", r["SDF_Block"])
            e2_2.download_button("🗂️ Individual CID SDFs (ZIP)", zip_buf2.getvalue(), "PubChem_3D_Individual.zip", "application/zip", use_container_width=True)
            e2_3.download_button("📄 Retrieval Log (CSV)", res2.drop(columns=["SDF_Block"]).to_csv(index=False).encode("utf-8"), "PubChem_Retrieval_Report.csv", "text/csv", use_container_width=True)

# ==============================================================================
# MODULE 3: LIPINSKI RULE OF FIVE CHECKER
# ==============================================================================
with mod3:
    st.markdown("""
<div class="section-card">
<div class="card-header">💊 Lipinski Rule of Five Drug-Likeness Analyzer</div>
<div class="card-desc">Calculates <b>Molecular Weight (≤500)</b>, <b>LogP (≤5)</b>, <b>HBD (≤5)</b>, and <b>HBA (≤10)</b>, identifies violations, and exports to <b>CSV</b> or <b>Excel (.xlsx)</b>.</div>
</div>
    """, unsafe_allow_html=True)

    m3_input_type = st.radio("Select Input Source:", ["Paste SMILES (Single or Bulk)", "Upload CSV Dataset"], horizontal=True, key="rad_m3")
    df_m3_in = None

    if m3_input_type == "Paste SMILES (Single or Bulk)":
        raw_m3 = st.text_area("Enter SMILES for Drug-Likeness Screening:", value="Aspirin,CC(=O)OC1=CC=CC=C1C(=O)O\nAtorvastatin,CC(C)C1=C(C(=C(N1CC[C@H](C[C@H](CC(=O)O)O)O)C2=CC=C(F)C=C2)C3=CC=CC=C3)C(=O)NC4=CC=CC=C4", height=130)
        if raw_m3.strip():
            df_m3_in = parse_bulk_text_input(raw_m3, default_prefix="RO5")
    else:
        file_m3 = st.file_uploader("Upload CSV containing SMILES", type=["csv"], key="up_m3")
        if file_m3:
            raw_df3 = pd.read_csv(file_m3)
            c3_1, c3_2 = st.columns(2)
            s_col3 = c3_1.selectbox("Map SMILES Column:", raw_df3.columns, key="sc3")
            id_col3 = c3_2.selectbox("Map ID Column:", ["Auto-Generate IDs"] + list(raw_df3.columns), key="ic3")
            df_m3_in = pd.DataFrame({"Input": raw_df3[s_col3]})
            df_m3_in["ID"] = [f"RO5_{i+1:05d}" for i in range(len(raw_df3))] if id_col3 == "Auto-Generate IDs" else raw_df3[id_col3].astype(str)

    if df_m3_in is not None and st.button("💊 Run Lipinski Rule of Five Analysis", type="primary", key="btn_m3"):
        st.session_state["m3_res"] = pd.DataFrame([analyze_lipinski(r["ID"], r["Input"]) for _, r in df_m3_in.iterrows()])

    if "m3_res" in st.session_state:
        res3 = st.session_state["m3_res"]
        st.markdown("---")
        l1, l2, l3 = st.columns(3)
        l1.metric("Total Analyzed", f"{len(res3):,}")
        l2.metric("Lipinski PASS", f"{len(res3[res3['Lipinski_Result'] == 'PASS']):,}")
        l3.metric("Lipinski FAIL", f"{len(res3[res3['Lipinski_Result'] == 'FAIL']):,}")

        st.dataframe(res3, use_container_width=True)
        dl_c1, dl_c2 = st.columns(2)
        dl_c1.download_button("📄 Download CSV", res3.to_csv(index=False).encode("utf-8"), "IRC_Lipinski_Analysis.csv", "text/csv", type="primary", use_container_width=True)
        dl_c2.download_button("📊 Download Styled Excel (.xlsx)", create_styled_excel(res3, "Lipinski_Analysis"), "IRC_Lipinski_Analysis.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", use_container_width=True)

# ==============================================================================
# MODULE 4: UNIVERSAL PLANT LIGAND EXTRACTION (ANY PLANT NAME -> EXCEL + SDF)
# ==============================================================================
with mod4:
    st.markdown("""
<div class="section-card">
<div class="card-header">🌿 Plant Ligand Extractor (IMPPAT) — Plant → Excel + SDF</div>
<div class="card-desc">The compound list (plant part, IMPPAT ID, name, reference) comes from <b>IMPPAT</b>, read in <b>your own browser</b> with the IMPPAT bookmark. Every structure is then <b>checked</b>: RDKit reads the SMILES and its InChIKey is compared with IMPPAT's InChIKey, the CID is confirmed on <b>PubChem</b> by the exact InChIKey, and every SDF is compared with the SMILES. Rows that need a human look are marked <b>CHECK</b> (yellow in Excel). Excel columns: <code>Plant name</code>, <code>Plant part</code>, <code>IMPPAT ID</code>, <code>Phytochemical name</code>, <code>CID</code>, <code>SMILES</code>, <code>Reference</code>, plus a <i>Quality check</i> sheet.</div>
</div>
    """, unsafe_allow_html=True)

    o1, o2, o3, o4 = st.columns(4)
    opt_details = o1.checkbox("Get CID + SMILES", value=True)
    opt_pubchem = o2.checkbox("PubChem check + fill", value=True, help="Confirms each CID on PubChem by the exact InChIKey of the SMILES, fills missing CIDs the same way, and gets 3D SDF files. Only when a compound has no structure at all is it looked up by name, and then it is marked CHECK.")
    opt_sdf = o3.checkbox("Download SDF files", value=True)
    opt_2d = o4.checkbox("Use 2D SDF if no 3D", value=False, help="2D files are flat and not ready for docking.")
    o5, o6 = st.columns(2)
    opt_verify = o5.checkbox("Verify every structure", value=True, help="Recommended. SMILES vs IMPPAT InChIKey, CID vs PubChem, SDF vs SMILES. Wrong SDF files are not used.")
    opt_rdkit3d = o6.checkbox("RDKit 3D when no 3D file", value=True, help="ETKDGv3 + MMFF94s from the checked SMILES, same engine as tab 1.")

    m4_mode = st.radio(
        "Select Input Mode:",
        ["IMPPAT bookmark file (most accurate)", "Copy-paste from IMPPAT", "Type Plant Name(s)"],
        horizontal=True,
        key="rad_m4"
    )

    def _m4_progress_factory(label):
        bar = st.progress(0)
        txt = st.empty()
        def cb(done, total):
            bar.progress(done / total)
            txt.markdown(f"**{label}:** checking compounds `{done} / {total}`")
        return bar, txt, cb

    def _m4_store(collected, errors_m4, sources_used):
        st.session_state["m4_res"] = pd.DataFrame(collected)
        st.session_state["m4_err"] = pd.DataFrame(errors_m4)
        st.session_state["m4_src"] = sources_used

    def _m4_run_imppat_rows(sources):
        """sources: list of (label, rows, note) taken from IMPPAT. Fills CID/SMILES/SDF, checks, stores."""
        collected, errors_m4, sources_used = [], [], []
        imppat_blocked = False
        for label, rows, note in sources:
            try:
                if not rows:
                    raise ValueError("No IMPPAT compounds (IMPHY IDs) found. Copy the plant page after its table has loaded.")
                bar, txt, cb = _m4_progress_factory(label)
                rows, blocked = enrich_plant_rows(rows, opt_details, opt_pubchem, opt_sdf, opt_2d, worker_threads, cb,
                                                  try_imppat=not imppat_blocked, verify=opt_verify, rdkit3d=opt_rdkit3d)
                imppat_blocked = imppat_blocked or blocked
                bar.empty(); txt.empty()
                collected.extend(rows)
                parts = sorted({r["Plant part"] for r in rows if r["Plant part"]})
                sources_used.append(f"{rows[0]['Plant name']}: {len(rows)} IMPPAT rows ({len({r['IMPPAT ID'] for r in rows})} compounds; parts: {', '.join(parts) or 'not given'})" + (f"; {note}" if note else ""))
            except Exception as e:
                errors_m4.append({"Plant_Input": label, "Error": str(e)})
        if imppat_blocked:
            sources_used.append("IMPPAT refused the app, so missing CID/SMILES/SDF came from PubChem (see the Check column)")
        _m4_store(collected, errors_m4, sources_used)

    def _m4_bookmark_setup():
        st.markdown("**One-time setup of the IMPPAT bookmark (Chrome / Edge):**\n"
                    "1. Copy the line below (copy button on its right).\n"
                    "2. Press **Ctrl + Shift + O** (Bookmark manager), click **⋮ → Add new bookmark**, "
                    "name it *IMPPAT to IRC*, paste the line as the **URL**, and save. "
                    "(If you made the older *Copy IMPPAT table* bookmark, replace its URL with this one.)\n\n"
                    "The bookmark only works on IMPPAT pages you open yourself. It reads IMPPAT one page at a time with a pause, "
                    "stops if IMPPAT says no, and sends nothing anywhere else.")
        st.code(IMPPAT_COPY_BOOKMARKLET, language="javascript")

    if m4_mode.startswith("IMPPAT bookmark"):
        p_help = st.text_input("Plant name (scientific name):", value="Withania somnifera", key="m4_bm_name")
        help_url, help_label = plant_url_and_label(p_help) if p_help.strip() else (f"{IMPPAT_BASE}/", "")
        st.markdown(f"""
**Most accurate route (SMILES, InChIKey, CID and 3D SDF straight from IMPPAT, then checked):**
1. Open the plant's IMPPAT page in Chrome or Edge and wait for the table: [{help_url}]({help_url})
2. Click the **IMPPAT to IRC** bookmark. Press **OK** to read every compound page (about 1 to 3 minutes; a blue box shows progress), and **OK** again if you also want IMPPAT's 3D SDF files.
3. It saves **imppat_&lt;plant&gt;.json** in your Downloads folder. Upload it below and press Extract. You can upload several plants at once.
""")
        with st.expander("Set up the bookmark (once)", expanded=False):
            _m4_bookmark_setup()
        bm_files = st.file_uploader("IMPPAT bookmark file(s) (imppat_<plant>.json)", type=["json"], accept_multiple_files=True, key="up_m4_json")
        if bm_files and st.button("🌿 Extract + verify (Excel + SDF)", type="primary", key="btn_m4_json"):
            srcs = []
            for up in bm_files:
                try:
                    rows, note = parse_imppat_bookmark_file(up.read())
                    srcs.append((up.name, rows, note))
                except Exception as e:
                    srcs.append((up.name, [], f"could not read: {e}"))
            _m4_run_imppat_rows(srcs)
    elif m4_mode.startswith("Copy-paste"):
        p_help = st.text_input("Plant name (scientific name):", value="Withania somnifera", key="m4_link_name")
        help_url, help_label = plant_url_and_label(p_help) if p_help.strip() else (f"{IMPPAT_BASE}/", "")
        st.markdown(f"""
**Quick route (table only; the app then gets each structure from IMPPAT or PubChem and checks it):**
1. Open the plant's IMPPAT page in Chrome or Edge: [{help_url}]({help_url})
2. Click the **IMPPAT to IRC** bookmark and press **Cancel** (copies all rows), or press **Ctrl + A**, then **Ctrl + C** (only the first 100 rows).
3. Paste it in the box below (**Ctrl + V**) and press Extract. Only the table rows are used.
""")
        pasted = st.text_area("Paste the IMPPAT plant page here:", height=180, key="m4_paste",
                              placeholder="Withania somnifera\tleaf\tIMPHY002338\tWithanolide Q\tISBN:9788171360536 ...")
        if pasted.strip():
            preview = parse_imppat_pasted_text(pasted, help_label)
            if preview:
                st.success(f"Found {len(preview)} IMPPAT rows ({len({r['IMPPAT ID'] for r in preview})} compounds) for {preview[0]['Plant name']}.")
            else:
                st.warning("No IMPPAT IDs (IMPHY...) in the pasted text. Copy the plant page after its table has loaded, or use the bookmark.")
        with st.expander("Set up the bookmark (once)", expanded=False):
            _m4_bookmark_setup()
        with st.expander("Or upload saved IMPPAT plant page(s) (.html)"):
            st.markdown("Save the plant page with **Ctrl + S** as **\"Webpage, HTML only\"** and upload it. You can upload several plants at once.")
            html_uploads = st.file_uploader("Saved IMPPAT plant page(s) (.html / .htm)", type=["html", "htm"], accept_multiple_files=True, key="up_m4_html")
        c_go1, c_go2 = st.columns(2)
        if c_go1.button("🌿 Extract from pasted table (Excel + SDF)", type="primary", key="btn_m4_paste", disabled=not pasted.strip()):
            _m4_run_imppat_rows([(help_label or "Pasted table", parse_imppat_pasted_text(pasted, help_label), "")])
        if html_uploads and c_go2.button("🌿 Extract from uploaded page(s)", key="btn_m4_html"):
            srcs = []
            for up in html_uploads:
                rows = [_new_imppat_row(r["Plant name"], r["Plant part"], r["IMPPAT ID"], r["Phytochemical name"], r["Reference"])
                        for r in parse_imppat_plant_table(up.read().decode("utf-8", errors="ignore"))]
                fallback_name = re.sub(r"\s*[-|].*$", "", os.path.splitext(up.name)[0]).strip()
                for row in rows:
                    if not row["Plant name"]:
                        row["Plant name"] = fallback_name
                srcs.append((up.name, rows, ""))
            _m4_run_imppat_rows(srcs)
    else:
        st.caption("Type the plant's scientific name. The app tries IMPPAT first. If IMPPAT refuses the app (it often does), it uses Wikidata (LOTUS natural-products data), which has no plant part or IMPPAT ID. For those two columns, use the IMPPAT bookmark file.")
        raw_p = st.text_area("Plant name(s), one per line (scientific name, e.g. Withania somnifera):", value="Withania somnifera", height=95)
        if st.button("🌿 Extract Plant Ligands (Excel + SDF)", type="primary", key="btn_m4"):
            plant_list = [line.strip() for line in raw_p.strip().splitlines() if line.strip()]
            if not plant_list:
                st.warning("Please enter at least one plant name.")
            else:
                collected, errors_m4, sources_used = [], [], []
                run_state = {"imppat_blocked": False}
                run_opts = {"details": opt_details, "pubchem": opt_pubchem, "sdf": opt_sdf, "allow_2d": opt_2d,
                            "verify": opt_verify, "rdkit3d": opt_rdkit3d}
                for p_idx, p_val in enumerate(plant_list, start=1):
                    stat = st.empty()
                    stat.markdown(f"**Looking up ({p_idx}/{len(plant_list)}):** `{p_val}`...")
                    try:
                        bar, txt, cb = _m4_progress_factory(p_val)
                        rows, label, src_txt = get_plant_compounds_by_name(p_val, run_opts, worker_threads, cb, run_state)
                        bar.empty(); txt.empty()
                        collected.extend(rows)
                        sources_used.append(f"{label}: {len(rows)} rows from {src_txt}")
                    except Exception as e:
                        errors_m4.append({"Plant_Input": p_val, "Error": str(e)})
                    stat.empty()
                _m4_store(collected, errors_m4, sources_used)

    if "m4_res" in st.session_state:
        res4 = st.session_state["m4_res"]
        err4 = st.session_state.get("m4_err", pd.DataFrame())
        src4 = st.session_state.get("m4_src", [])

        if src4:
            st.info(" | ".join(src4))
        if len(err4) > 0:
            st.error("Some plants could not be retrieved:")
            for _, e_row in err4.iterrows():
                st.markdown(f"- **{e_row['Plant_Input']}**: {e_row['Error']}")

        if len(res4) > 0:
            excel_df4 = res4[PLANT_EXCEL_COLUMNS].copy()
            unique4 = unique_compounds(res4)
            valid4 = unique4[unique4["SDF_Block"].notnull()]

            st.markdown("---")
            chk4 = unique4["Check"].astype(str) if "Check" in unique4 else pd.Series([""] * len(unique4))
            x1, x2, x3, x4, x5 = st.columns(5)
            x1.metric("Table Rows", f"{len(res4):,}")
            x2.metric("Unique Compounds", f"{len(unique4):,}")
            x3.metric("Verified", f"{chk4.str.startswith('OK').sum():,}")
            x4.metric("Need checking", f"{chk4.str.startswith('CHECK').sum():,}")
            x5.metric("SDF Files Ready", f"{len(valid4):,}")
            if chk4.str.startswith("CHECK").any():
                st.warning("Rows marked CHECK need a quick look before docking (yellow in Excel). The Check and Notes columns say why. "
                           "'OK (verified)' = SMILES matches IMPPAT's InChIKey and/or the CID is confirmed on PubChem. "
                           "'OK (corrected)' = IMPPAT's CID pointed to another PubChem record; the CID with the same InChIKey is used.")
            only_chk = st.checkbox("Show only rows that need checking", value=False, key="m4_only_chk")
            show4 = res4.drop(columns=["SDF_Block"])
            if only_chk and "Check" in show4:
                show4 = show4[show4["Check"].astype(str).str.startswith("CHECK")]
            st.dataframe(show4, use_container_width=True)

            st.markdown("#### 💾 Download Excel Sheet & SDF Files")
            ex4_1, ex4_2, ex4_3, ex4_4 = st.columns(4)
            ex4_1.download_button(
                "📊 Download Excel (.xlsx)",
                build_plant_excel(res4),
                "IRC_Plant_Phytochemicals.xlsx",
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                type="primary",
                use_container_width=True
            )
            ex4_2.download_button(
                "📄 Download CSV",
                excel_df4.to_csv(index=False).encode("utf-8"),
                "IRC_Plant_Phytochemicals.csv",
                "text/csv",
                use_container_width=True
            )
            if len(valid4) > 0:
                combined_sdf4 = "".join(
                    blk.rstrip() + ("\n" if blk.rstrip().endswith("$$$$") else "\n$$$$") + "\n"
                    for blk in valid4["SDF_Block"].tolist()
                )
                ex4_3.download_button(
                    f"📦 Combined SDF ({len(valid4)} Mols)",
                    combined_sdf4.encode("utf-8"),
                    "IRC_Plant_Ligands_Combined.sdf",
                    "chemical/x-mdl-sdfile",
                    use_container_width=True
                )
                zip_buf4 = io.BytesIO()
                with zipfile.ZipFile(zip_buf4, "w", zipfile.ZIP_DEFLATED) as zf:
                    for _, r in valid4.iterrows():
                        suffix = "_3D" if str(r["SDF_Type"]).startswith("3D") else "_2D"
                        base_id = r["IMPPAT ID"] or (f"CID_{r['CID']}" if r["CID"] else "")
                        nice = re.sub(r"[^A-Za-z0-9_\-]+", "_", f"{base_id}_{r['Phytochemical name']}").strip("_")[:70]
                        zf.writestr(f"{nice or 'compound'}{suffix}.sdf", r["SDF_Block"])
                ex4_4.download_button(
                    "🗂️ Individual SDFs (ZIP)",
                    zip_buf4.getvalue(),
                    "IRC_Plant_Ligands_Individual.zip",
                    "application/zip",
                    use_container_width=True
                )


# ==============================================================================
# MODULE 5: SYNTHEMOL-STYLE COMBINATORIAL MOLECULE GENERATOR
# ==============================================================================
with mod5:
    st.markdown("""
<div class="section-card">
<div class="card-header">⚗️ Generative Design over a Combinatorial Chemical Space (SyntheMol method)</div>
<div class="card-desc">Builds <b>new, easy-to-synthesise</b> molecules by combining molecular building blocks with validated <b>Enamine REAL</b> reaction templates, using a <b>Monte Carlo tree search</b> guided by a molecular objective (QED, cLogP, multiparameter or similarity to a reference ligand). Every output molecule comes with its reaction and building-block IDs, so the synthesis route is known.</div>
</div>
    """, unsafe_allow_html=True)

    st.markdown("##### 1️⃣ Building Blocks (Reagents)")
    bb_file_path = find_syn_bb_file()
    bb_options = ["Built-in demo set (36 reagents, quick test)", "Upload building blocks CSV"]
    if bb_file_path:
        bb_options.insert(0, f"Local file: {os.path.basename(bb_file_path)}")
    bb_source = st.radio("Building block source:", bb_options, key="rad_m5_bb")

    bb_df = None
    c5a, c5b = st.columns(2)
    bb_sample = c5a.number_input("Max building blocks to use (random sample)", 50, 100000, 3000, step=250, key="m5_sample")
    bb_seed = c5b.number_input("Random seed", 0, 99999, 0, step=1, key="m5_seed")

    if bb_source.startswith("Local file"):
        try:
            bb_df = load_syn_building_blocks(bb_file_path, int(bb_sample), int(bb_seed), os.path.getmtime(bb_file_path))
            st.success(f"Loaded {len(bb_df):,} building blocks from `{bb_file_path}`.")
        except Exception as exc:
            st.error(f"Could not read the building blocks file: {exc}")
    elif bb_source == "Upload building blocks CSV":
        up_bb = st.file_uploader("CSV with a SMILES column (e.g. Enamine REAL building_blocks.csv)", type=["csv"], key="up_m5")
        if up_bb:
            raw_bb = pd.read_csv(up_bb)
            cc1, cc2 = st.columns(2)
            s_col5 = cc1.selectbox("SMILES column:", raw_bb.columns, key="m5_scol")
            i_col5 = cc2.selectbox("Reagent ID column:", ["Auto-Generate IDs"] + list(raw_bb.columns), key="m5_icol")
            bb_df = _prepare_bb_frame(raw_bb, int(bb_sample), int(bb_seed), s_col5,
                                      None if i_col5 == "Auto-Generate IDs" else i_col5)
            st.success(f"Using {len(bb_df):,} building blocks from the uploaded file.")
    else:
        demo = pd.DataFrame(SYN_DEMO_BUILDING_BLOCKS, columns=["smiles", "bb_id"])
        bb_df = _prepare_bb_frame(demo.rename(columns={"bb_id": "reagent_id"}), int(bb_sample), int(bb_seed))
        st.info("Using the built-in demo reagent set (amines, carboxylic acids, aryl halides). "
                "For real campaigns, place the Enamine REAL `building_blocks.csv` next to app.py.")

    st.markdown("##### 2️⃣ Reaction Templates & Objective")
    c5c, c5d = st.columns(2)
    rxn_choice = c5c.radio("Reaction set:", ["Original 13 SyntheMol reactions", "All available REAL reactions (70)"], key="m5_rxn")
    objective = c5d.selectbox("Scoring objective (guides the search):", SynScorer.MODES, key="m5_obj")

    ref_smiles_m5 = None
    logp_lo, logp_hi = 1.0, 4.0
    mw_lo, mw_hi = 200.0, 500.0
    tpsa_lo, tpsa_hi = 20.0, 140.0
    score_weights = {"qed": 1.0, "sa": 1.0, "logp": 1.0, "mw": 1.0, "tpsa": 1.0}

    if objective == "Similarity to a reference molecule":
        ref_smiles_m5 = st.text_input("Reference ligand SMILES (search maximises Tanimoto similarity):",
                                      value="CC(=O)OC1=CC=CC=C1C(=O)O", key="m5_ref")
    if objective in ("cLogP window", "Multiparameter (QED + SA + MW + LogP + TPSA)"):
        w1, w2 = st.columns(2)
        logp_lo = w1.number_input("Target cLogP minimum", -5.0, 10.0, 1.0, step=0.5, key="m5_logplo")
        logp_hi = w2.number_input("Target cLogP maximum", -5.0, 10.0, 4.0, step=0.5, key="m5_logphi")
    if objective == "Multiparameter (QED + SA + MW + LogP + TPSA)":
        with st.expander("Multiparameter windows and weights", expanded=False):
            p1, p2, p3, p4 = st.columns(4)
            mw_lo = p1.number_input("MW min", 50.0, 900.0, 200.0, step=25.0, key="m5_mwlo")
            mw_hi = p2.number_input("MW max", 50.0, 900.0, 500.0, step=25.0, key="m5_mwhi")
            tpsa_lo = p3.number_input("TPSA min", 0.0, 250.0, 20.0, step=5.0, key="m5_tplo")
            tpsa_hi = p4.number_input("TPSA max", 0.0, 250.0, 140.0, step=5.0, key="m5_tphi")
            g1, g2, g3, g4, g5 = st.columns(5)
            score_weights = {
                "qed": g1.slider("QED weight", 0.0, 3.0, 1.0, 0.25, key="m5_wqed"),
                "sa": g2.slider("Synthetic accessibility", 0.0, 3.0, 1.0, 0.25, key="m5_wsa"),
                "logp": g3.slider("cLogP", 0.0, 3.0, 1.0, 0.25, key="m5_wlogp"),
                "mw": g4.slider("MW", 0.0, 3.0, 1.0, 0.25, key="m5_wmw"),
                "tpsa": g5.slider("TPSA", 0.0, 3.0, 1.0, 0.25, key="m5_wtpsa"),
            }

    st.markdown("##### 3️⃣ Search Settings")
    s1, s2, s3 = st.columns(3)
    search_type = s1.radio("Search type:", ["Monte Carlo tree search", "Random search"], key="m5_search")
    n_rollout = s2.number_input("Rollouts (search steps)", 10, 5000, 150, step=10, key="m5_roll")
    max_rxn = s3.number_input("Max reactions per molecule", 1, 3, 1, step=1, key="m5_maxrxn")
    s4, s5, s6 = st.columns(3)
    expand_nodes = s4.number_input("Building blocks tried per step", 10, 2000, 150, step=10, key="m5_expand")
    explore_w = s5.number_input("Exploration weight", 0.0, 100.0, 10.0, step=1.0, key="m5_explore")
    time_cap = s6.number_input("Time limit (minutes)", 1, 120, 5, step=1, key="m5_time")
    bb_div = st.checkbox("Encourage building-block diversity (penalise reagents already used a lot)", value=True, key="m5_div")

    if bb_df is not None and st.button("⚗️ Generate New Molecules", type="primary", key="btn_m5"):
        if len(bb_df) < 2:
            st.error("At least 2 building blocks are needed.")
        else:
            reactions_m5 = load_syn_reactions("original13" if rxn_choice.startswith("Original") else "all")
            scorer_m5 = SynScorer(objective, ref_smiles=ref_smiles_m5,
                                  logp_range=(logp_lo, logp_hi), mw_range=(mw_lo, mw_hi),
                                  tpsa_range=(tpsa_lo, tpsa_hi), weights=score_weights)
            generator = SynGenerator(reactions_m5, bb_df, scorer_m5,
                                     max_reactions=int(max_rxn), explore_weight=float(explore_w),
                                     num_expand_nodes=int(expand_nodes), bb_diversity=bb_div,
                                     seed=int(bb_seed),
                                     search_type="mcts" if search_type.startswith("Monte") else "random")
            prog5 = st.progress(0)
            stat5 = st.empty()

            def _match_cb(done, total):
                prog5.progress(min(1.0, done / max(1, total) * 0.35))
                stat5.markdown(f"**Matching building blocks to reaction templates:** `{done}/{total}` patterns")

            t_start5 = time.time()
            generator.precompute_matches(progress_cb=_match_cb)
            usable = getattr(generator, "usable_reactions", reactions_m5)
            if not usable:
                prog5.empty(); stat5.empty()
                st.error("None of the reaction templates can be run with these building blocks. "
                         "Use a larger reagent set (e.g. the Enamine REAL building_blocks.csv) or the demo set.")
            else:
                def _gen_cb(done, total, found):
                    prog5.progress(min(1.0, 0.35 + 0.65 * done / max(1, total)))
                    stat5.markdown(f"**Searching:** rollout `{done}/{total}` · molecules found: `{found:,}` · elapsed {time.time() - t_start5:,.0f}s")

                nodes5, stopped5 = generator.generate(int(n_rollout), progress_cb=_gen_cb,
                                                      time_limit=int(time_cap) * 60)
                prog5.empty(); stat5.empty()
                st.session_state["m5_res"] = syn_nodes_to_frame(nodes5, scorer_m5)
                st.session_state["m5_meta"] = {
                    "reactions_usable": len(usable),
                    "reactions_total": len(reactions_m5),
                    "building_blocks": len(bb_df),
                    "seconds": round(time.time() - t_start5, 1),
                    "stopped_early": stopped5,
                    "objective": objective,
                }

    if "m5_res" in st.session_state:
        res5 = st.session_state["m5_res"]
        meta5 = st.session_state.get("m5_meta", {})
        st.markdown("---")
        if meta5.get("stopped_early"):
            st.warning("The time limit was reached, so the search stopped early. Results below are from the rollouts that finished.")
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Molecules Generated", f"{len(res5):,}")
        g2.metric("Best Score", f"{res5['Score'].max():.3f}" if len(res5) else "-")
        g3.metric("Mean Score", f"{res5['Score'].mean():.3f}" if len(res5) else "-")
        g4.metric("Search Time", f"{meta5.get('seconds', 0):,.0f} s")
        st.caption(f"Objective: {meta5.get('objective', '-')} · reaction templates usable: "
                   f"{meta5.get('reactions_usable', '-')}/{meta5.get('reactions_total', '-')} · "
                   f"building blocks: {meta5.get('building_blocks', '-'):,}")

        if len(res5) > 0:
            top_n5 = st.slider("Show / export top N molecules", 1, min(1000, len(res5)),
                               min(50, len(res5)), key="m5_topn")
            top5 = res5.head(int(top_n5))
            sub5a, sub5b, sub5c = st.tabs(["📊 Generated Molecules", "🖼️ 2D Structures", "🧬 3D Conformers"])
            with sub5a:
                st.dataframe(top5, use_container_width=True)
            with sub5b:
                try:
                    from rdkit.Chem import Draw
                    grid_n = min(12, len(top5))
                    mols5 = [Chem.MolFromSmiles(s) for s in top5["SMILES"].head(grid_n)]
                    legends5 = [f"{r.ID} | score {r.Score}" for r in top5.head(grid_n).itertuples()]
                    img5 = Draw.MolsToGridImage([m for m in mols5 if m is not None], molsPerRow=4,
                                                subImgSize=(260, 200), legends=legends5)
                    st.image(img5)
                except Exception as exc:
                    st.info(f"2D depiction unavailable: {exc}")
            with sub5c:
                n3d = st.number_input("Build 3D SDF for the top N molecules", 1, min(200, len(res5)),
                                      min(10, len(res5)), step=1, key="m5_n3d")
                if st.button("🧬 Generate 3D Structures (RDKit ETKDGv3)", key="btn_m5_3d"):
                    sel5 = res5.head(int(n3d))
                    prog3d = st.progress(0)
                    out3d = [None] * len(sel5)
                    with ThreadPoolExecutor(max_workers=worker_threads) as executor:
                        futures3d = {executor.submit(generate_3d_conformer, row["ID"], row["SMILES"],
                                                     num_confs, max_iters): i
                                     for i, (_, row) in enumerate(sel5.iterrows())}
                        for done3d, fut in enumerate(as_completed(futures3d), start=1):
                            out3d[futures3d[fut]] = fut.result()
                            prog3d.progress(done3d / len(sel5))
                    prog3d.empty()
                    st.session_state["m5_3d"] = pd.DataFrame(out3d)
                if "m5_3d" in st.session_state:
                    df3d = st.session_state["m5_3d"]
                    ok3d = df3d[df3d["SDF_Block"].notnull()]
                    st.success(f"{len(ok3d)} of {len(df3d)} molecules converted to 3D.")
                    st.dataframe(df3d.drop(columns=["SDF_Block"]), use_container_width=True)
                    if len(ok3d) > 0:
                        v5c1, v5c2 = st.columns([1, 2.2])
                        with v5c1:
                            sel_v5 = st.selectbox("Select molecule:", ok3d["ID"].tolist(), key="m5_sel3d")
                            style_v5 = st.radio("Render style:", ["Stick & Sphere", "Stick Only", "Space-Filling (CPK)"], key="m5_style3d")
                        with v5c2:
                            render_3d_viewer(ok3d[ok3d["ID"] == sel_v5].iloc[0]["SDF_Block"], style_v5)
                        st.download_button("📦 Combined 3D SDF (generated molecules)",
                                           "".join(ok3d["SDF_Block"].tolist()).encode("utf-8"),
                                           "IRC_SyntheMol_Generated_3D.sdf", "chemical/x-mdl-sdfile",
                                           type="primary", use_container_width=True)

            st.markdown("#### 💾 Export Generated Library")
            e5a, e5b, e5c = st.columns(3)
            e5a.download_button(f"📄 Top {len(top5)} (CSV)", top5.to_csv(index=False).encode("utf-8"),
                                "IRC_SyntheMol_Top.csv", "text/csv", type="primary", use_container_width=True)
            e5b.download_button(f"📄 All {len(res5):,} molecules (CSV)", res5.to_csv(index=False).encode("utf-8"),
                                "IRC_SyntheMol_All.csv", "text/csv", use_container_width=True)
            e5c.download_button("📊 Excel Report", create_styled_excel(top5, sheet_name="Generated"),
                                "IRC_SyntheMol_Report.xlsx",
                                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                                use_container_width=True)
            st.text_area("Copy into Module 1 or Module 3 (ID,SMILES per line):",
                         value="\n".join(f"{r.ID},{r.SMILES}" for r in top5.itertuples()),
                         height=120, key="m5_copy")

# ==============================================================================
# MODULE 6: NOVELTY, ACTIVITY & DIVERSITY FILTERING
# ==============================================================================
with mod6:
    st.markdown("""
<div class="section-card">
<div class="card-header">🧹 Hit Triage: Novelty → Score → Diversity (SyntheMol filtering workflow)</div>
<div class="card-desc">Narrows a large molecule set down to a short list exactly as in the SyntheMol papers: remove molecules too similar to known actives (<b>novelty</b>), keep the best-scoring fraction (<b>activity</b>), then cluster on Morgan fingerprints and keep the best molecule per cluster (<b>diversity</b>).</div>
</div>
    """, unsafe_allow_html=True)

    src_options = ["Upload CSV", "Paste SMILES"]
    if "m5_res" in st.session_state:
        src_options.insert(0, "Use molecules generated in Module 5")
    m6_source = st.radio("Molecules to filter:", src_options, horizontal=True, key="rad_m6")

    df_m6 = None
    score_col6 = None
    if m6_source == "Use molecules generated in Module 5":
        df_m6 = st.session_state["m5_res"].copy()
        score_col6 = "Score"
        st.success(f"Loaded {len(df_m6):,} generated molecules from Module 5.")
    elif m6_source == "Upload CSV":
        up6 = st.file_uploader("CSV with a SMILES column (and optionally a score column)", type=["csv"], key="up_m6")
        if up6:
            raw6 = pd.read_csv(up6)
            q1, q2 = st.columns(2)
            smi_col6 = q1.selectbox("SMILES column:", raw6.columns, key="m6_scol")
            score_pick = q2.selectbox("Score column (optional):", ["None"] + list(raw6.columns), key="m6_sccol")
            df_m6 = raw6.rename(columns={smi_col6: "SMILES"})
            if "ID" not in df_m6.columns:
                df_m6.insert(0, "ID", [f"MOL_{i+1:05d}" for i in range(len(df_m6))])
            if score_pick != "None":
                df_m6 = df_m6.rename(columns={score_pick: "Score"})
                score_col6 = "Score"
            st.success(f"Loaded {len(df_m6):,} molecules.")
    else:
        raw_text6 = st.text_area("One SMILES per line (or 'ID,SMILES'):", height=120, key="m6_paste")
        if raw_text6.strip():
            parsed6 = parse_bulk_text_input(raw_text6, default_prefix="MOL")
            df_m6 = parsed6.rename(columns={"Input": "SMILES"})

    st.markdown("##### 1️⃣ Novelty filter (vs. known actives / hits)")
    ref_text6 = st.text_area("Known active (hit) SMILES — one per line. Leave empty to skip this step:",
                             height=100, key="m6_ref")
    up_ref6 = st.file_uploader("…or upload a hits CSV", type=["csv"], key="up_m6_ref")
    ref_smiles_list = []
    if ref_text6.strip():
        ref_smiles_list += [l.strip().split(",")[-1] for l in ref_text6.strip().splitlines() if l.strip()]
    if up_ref6:
        raw_ref6 = pd.read_csv(up_ref6)
        ref_col6 = st.selectbox("SMILES column in the hits file:", raw_ref6.columns, key="m6_refcol")
        ref_smiles_list += raw_ref6[ref_col6].astype(str).tolist()
    n1, n2, n3 = st.columns(3)
    sim_metric = n1.radio("Similarity metric:", ["Tanimoto", "Tversky"], key="m6_metric")
    max_sim = n2.slider("Keep molecules with similarity ≤", 0.0, 1.0, 0.5, 0.05, key="m6_maxsim")
    tversky_ab = n3.slider("Tversky α (β = 1 − α)", 0.0, 1.0, 0.5, 0.1, key="m6_tv")

    st.markdown("##### 2️⃣ Score filter &nbsp;&nbsp; 3️⃣ Diversity selection")
    f1, f2, f3 = st.columns(3)
    top_prop = f1.slider("Keep top fraction by score", 0.05, 1.0, 0.2, 0.05, key="m6_topprop")
    do_cluster = f2.checkbox("Cluster and keep best per cluster", value=True, key="m6_doclust")
    n_clusters6 = f3.number_input("Number of clusters", 2, 500, 50, step=1, key="m6_nclust")

    if df_m6 is not None and st.button("🧹 Run Filtering Workflow", type="primary", key="btn_m6"):
        work6 = df_m6.copy()
        work6["SMILES"] = work6["SMILES"].astype(str)
        steps6 = [("Input molecules", len(work6))]
        prog6 = st.progress(0)
        stat6 = st.empty()

        if ref_smiles_list:
            stat6.markdown("**Step 1/3:** computing nearest-neighbour similarity to the known actives…")
            sims6, neigh6 = nearest_neighbor_similarity(
                work6["SMILES"].tolist(), ref_smiles_list,
                metric="tversky" if sim_metric == "Tversky" else "tanimoto",
                alpha=tversky_ab, beta=1.0 - tversky_ab,
                progress_cb=lambda d, t: prog6.progress(min(0.6, 0.6 * d / max(1, t))))
            work6["Hit_Similarity"] = sims6
            work6["Nearest_Hit_SMILES"] = neigh6
            work6 = work6[work6["Hit_Similarity"].notnull() & (work6["Hit_Similarity"] <= max_sim)]
            steps6.append((f"After novelty filter (similarity ≤ {max_sim})", len(work6)))

        if score_col6 and score_col6 in work6.columns and len(work6) > 0:
            keep_n = max(1, int(round(len(work6) * top_prop)))
            work6 = work6.sort_values(score_col6, ascending=False).head(keep_n)
            steps6.append((f"After score filter (top {int(top_prop * 100)}%)", len(work6)))
        elif not score_col6:
            st.info("No score column available, so the score filter was skipped.")

        if do_cluster and len(work6) > 1:
            stat6.markdown("**Step 3/3:** clustering fingerprints…")
            prog6.progress(0.8)
            labels6, cluster_note = cluster_molecules(work6["SMILES"].tolist(), int(n_clusters6))
            work6 = work6.assign(Cluster=labels6)
            if score_col6 and score_col6 in work6.columns:
                work6 = (work6.sort_values(score_col6, ascending=False)
                         .drop_duplicates(subset=["Cluster"]))
            else:
                work6 = work6.drop_duplicates(subset=["Cluster"])
            steps6.append(("After diversity selection (1 per cluster)", len(work6)))
            st.caption(cluster_note)

        prog6.progress(1.0)
        prog6.empty()
        stat6.empty()
        st.session_state["m6_res"] = work6.reset_index(drop=True)
        st.session_state["m6_steps"] = steps6

    if "m6_res" in st.session_state:
        res6 = st.session_state["m6_res"]
        st.markdown("---")
        steps6 = st.session_state.get("m6_steps", [])
        cols6 = st.columns(max(1, len(steps6)))
        for col, (label, count) in zip(cols6, steps6):
            col.metric(label, f"{count:,}")
        st.dataframe(res6, use_container_width=True)
        x1, x2, x3 = st.columns(3)
        x1.download_button("📄 Filtered Molecules (CSV)", res6.to_csv(index=False).encode("utf-8"),
                           "IRC_Filtered_Molecules.csv", "text/csv", type="primary", use_container_width=True)
        if len(res6) > 0:
            x2.download_button("📊 Excel Report", create_styled_excel(res6, sheet_name="Filtered"),
                               "IRC_Filtered_Molecules.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               use_container_width=True)
            x3.download_button("📝 SMILES List (TXT)",
                               "\n".join(res6["SMILES"].astype(str)).encode("utf-8"),
                               "IRC_Filtered_SMILES.txt", "text/plain", use_container_width=True)

# ================= EXECUTIVE FOOTER =================
st.markdown("""
<div class="irc-footer">
    © 2026 <strong>Innovative Research Center (IRC)</strong> — Cheminformatics & Drug Discovery Division &nbsp;|&nbsp; SMILES-to-3D • PubChem 3D • Lipinski Ro5 • Plant Ligands • Generative Design • Hit Triage
</div>
""", unsafe_allow_html=True)
