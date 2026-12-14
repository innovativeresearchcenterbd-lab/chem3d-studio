---
title: IRC Chem3D Studio
emoji: 🧬
colorFrom: blue
colorTo: green
sdk: streamlit
app_file: app.py
pinned: false
license: other
short_description: 2D to 3D molecule conversion, ligand extraction and design
---

# IRC Chem3D Studio

A molecular modelling workbench by the Innovative Research Center (IRC), Bangladesh.

## Modules

1. **SMILES to 3D** — RDKit ETKDGv3 conformer generation with MMFF94s/UFF optimisation, 3D viewer and SDF/PDB download.
2. **PubChem 3D downloader** — fetch experimental/computed 3D SDF files by CID or SMILES.
3. **Lipinski Rule of Five** — drug-likeness screening with a formatted Excel report.
4. **Plant → phytochemicals** — build a ligand library for a medicinal plant from IMPPAT, with structure verification against PubChem and an Excel + SDF bundle.
5. **Generative design (SyntheMol)** — MCTS over Enamine REAL reaction templates with RDKit property scoring.
6. **Novelty & diversity filter** — nearest-neighbour similarity filtering and clustering of generated hits.

## Notes on data sources

- **IMPPAT** data is licensed **CC BY-NC** (non-commercial use only). Please cite IMPPAT 2.0 when you publish results that use it.
- IMPPAT blocks automated requests from cloud servers, so inside this Space use the **bookmark file** or **copy-paste** mode in Module 4 (the data is read in your own browser and then uploaded here).
- PubChem data comes from the NCBI PUG REST API; please keep request volumes modest.
- SyntheMol reaction templates are from swansonk14/SyntheMol (MIT licence, see `synthemol_data/SyntheMol_LICENSE.txt`).

This Space is provided for research and education.
