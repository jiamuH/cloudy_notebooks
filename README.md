# Cloudy Notebooks

A collection of Jupyter notebooks and Python scripts for analyzing AGN (Active Galactic Nuclei) emission line properties using Cloudy photoionization models.

## Overview

This repository contains analysis tools for studying:
- Emission line ratios in AGN BLR (Broad Line Region)
- Metallicity gradients in AGN
- Breathing effect: how BLR radius changes with continuum luminosity
- Line intensity calculations from Cloudy photoionization models

## Key Scripts

### `line_ratio_breathing_effect.py`

Computes and plots line ratios (MgII/CIV, (SiIV+OIV)/CIV) as a function of continuum luminosity, incorporating the breathing effect where the BLR radius scales as r ∝ Q^(1/2).

**Features:**
- Loads Cloudy model data from 3D grid (density, ionizing flux, metallicity)
- Marginalizes over density axis
- Implements Gaussian window function for breathing effect
- Computes line ratios for different metallicity gradient profiles
- Generates publication-quality plots

**Usage:**
```bash
python line_ratio_breathing_effect.py
```

**Output:**
- Plots saved in `line_ratio_plots/` directory
- Summary plot: `line_ratios_summary_rref_log*.png`

**Requirements:**
- Cloudy model data file at: `/Users/jiamuh/c23.01/my_models/loc_metal/strong_LOC_varym_N25_LineList_BLR_Fe2.txt`
- Python packages listed in `requirements.txt`

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd cloudy_notebooks
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Update the model file path in `line_ratio_breathing_effect.py` if needed (line 42).

## Notebooks

The repository contains various Jupyter notebooks for:
- Cloudy LOC (Locally Optimally-emitting Cloud) model analysis
- SDSS quasar spectral analysis
- Line ratio calculations
- Ionization fraction studies
- And more...

## Data Files

Large data files (`.png`, `.pdf`, `.fits`, `.dat`, `.txt`, `.csv`, etc.) are excluded from git via `.gitignore`. The model data files should be placed in the appropriate directory as specified in the scripts.

## Citation

If you use this code in your research, please cite appropriately.

## License

[Add your license here]

## Contact

[Add your contact information here]
