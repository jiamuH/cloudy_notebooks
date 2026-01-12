"""
Script to compute and plot line ratios (MgII/CIV, (SiIV+OIV)/CIV) 
as a function of continuum luminosity with breathing effect.

The breathing effect: r ∝ Q^(1/2), so as Q changes, the BLR radius changes,
and the ionizing flux φ = Q/(4πr²) changes accordingly.

Usage:
    python line_ratio_breathing_effect.py

Output:
    - Plots saved in 'line_ratio_plots' directory
    - Summary plot saved as 'line_ratios_summary_rref_log*.png'
    
The script:
1. Loads Cloudy model data (3D grid: n, phi, Z)
2. Collapses over density axis (marginalizes)
3. Creates 2D interpolation functions for (phi, Z)
4. Implements breathing effect with Gaussian window function
5. Computes line ratios as function of Q for different Z(r) profiles
6. Generates plots showing how ratios change with luminosity
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.interpolate import RectBivariateSpline
from matplotlib.colors import Normalize, LinearSegmentedColormap
import matplotlib.ticker as ticker

# ============================================================================
# Configuration
# ============================================================================

# Grid definitions
Z_grid = np.arange(1, 15.5, 0.5)          # 29 metallicity values
phi_grid = np.arange(17, 21.5, 0.5)       # 9 φ values
n_grid = np.arange(9, 12.5, 0.5)          # 7 n values

# File path
basepath = '/Users/jiamuh/c23.01/my_models/loc_metal'
model_file = os.path.join(basepath, 'strong_LOC_varym_N25_LineList_BLR_Fe2.txt')

# Line names mapping
line_names = {
    'Mg2': 'blnd 2798.00A',
    'C4':  'blnd 1549.00A',
    'Si4': 'BLND 1397.00A',
    'O4':  'blnd 1402.00A',
}

# Breathing effect parameters
Q_ref = 1e56  # Reference ionizing photon rate
logQ_min, logQ_max, nQ = 54, 56, 30  # Q grid for plotting
logQ_plot = np.linspace(logQ_min, logQ_max, nQ)
Q_plot = 10**logQ_plot

# Radius range for integration
log_rin, log_rout = 17.5, 19.5
r = np.logspace(log_rin, log_rout, 200)  # Fine r grid for integration

# Window function parameters
sigma = 1.0  # Gaussian width in log r
gammas = [-1.0, -1.2]  # Power-law indices for flux weighting

# Reference radius grid (for different r_ref values)
r_ref_grid = np.logspace(18, 20, 5)  # cm

# Metallicity gradient profiles
k_values = [0.5, 0, -0.01, -0.1]  # Power-law indices for Z(r)
Z_min, Z_max = min(Z_grid), max(Z_grid)
cm_to_pc = 3.086e18

# Plotting setup
plt.rcParams.update({
    'text.usetex': True,
    'axes.linewidth': 2,
    'font.family': 'serif',
    'font.weight': 'heavy',
    'font.size': 16,
})

colors_gradient = ['#e41a1c', '#e7298a', '#377eb8', '#666666']
labels_gradient = [
    r"$\log Z \propto r^{0.5}$",
    r"$\log Z \propto r^{-0.5}$",
    r"$\log Z \propto r^{-1}$",
    r"$\log Z = \mathrm{const}$"
]

# Custom colormap
colors_cmap = [
    (0.15, 0.08, 0.40),
    (0.294, 0.161, 0.569),
    (0.529, 0.173, 0.635),
    (0.753, 0.212, 0.616),
    (0.918, 0.310, 0.533),
    (0.980, 0.471, 0.463),
    (0.965, 0.663, 0.478),
    (0.929, 0.851, 0.639),
]
cmap = LinearSegmentedColormap.from_list("custom_cmap", colors_cmap, N=256)

# ============================================================================
# Load and process data
# ============================================================================

print("Loading model data...")
df = pd.read_csv(model_file, sep='\t', header=0, comment='#')
assert len(df) == len(Z_grid) * len(phi_grid) * len(n_grid), "Row count mismatch!"

# Initialize 3D arrays: shape = (len(n), len(phi), len(Z))
shape = (len(n_grid), len(phi_grid), len(Z_grid))
intensity_data = {key: np.zeros(shape) for key in line_names}

# Fill 3D arrays
for j_phi, phi_val in enumerate(phi_grid):
    for i_n, n_val in enumerate(n_grid):
        index = j_phi * len(n_grid) + i_n
        start = index * len(Z_grid)
        end = start + len(Z_grid)
        df_slice = df.iloc[start:end]
        for key, colname in line_names.items():
            intensity_data[key][i_n, j_phi, :] = df_slice[colname].values

print("Collapsing over density axis...")
# Collapse over density (marginalize): average along axis=0
collapsed_data = {}
for key in line_names:
    collapsed_data[key] = np.mean(intensity_data[key], axis=0)  # Shape: (len(phi), len(Z))

# Transpose to (len(Z), len(phi)) for interpolation
c4_avgs = collapsed_data['C4'].T
mg2_avgs = collapsed_data['Mg2'].T
si4_avgs = collapsed_data['Si4'].T
o4_avgs = collapsed_data['O4'].T

print("Creating 2D interpolation functions...")
# Create 2D interpolation functions over (phi, Z)
C4_interp_2D = RectBivariateSpline(phi_grid, Z_grid, c4_avgs, kx=2, ky=2)
Mg2_interp_2D = RectBivariateSpline(phi_grid, Z_grid, mg2_avgs, kx=2, ky=2)
Si4_interp_2D = RectBivariateSpline(phi_grid, Z_grid, si4_avgs, kx=2, ky=2)
O4_interp_2D = RectBivariateSpline(phi_grid, Z_grid, o4_avgs, kx=2, ky=2)

# ============================================================================
# Define metallicity profiles Z(r)
# ============================================================================

def create_Z_profile(r, k, Z_min, Z_max):
    """Create metallicity profile Z(r) with power-law index k."""
    if k == 0:
        return np.full_like(r, 4.0)  # Constant Z
    else:
        logZ_unscaled = r**k
        logZ_scaled = (logZ_unscaled - np.min(logZ_unscaled)) / (np.max(logZ_unscaled) - np.min(logZ_unscaled))
        logZ_scaled = logZ_scaled * (np.log10(Z_max) - np.log10(Z_min)) + np.log10(Z_min)
        return 10**logZ_scaled

Z_profiles = []
for k, color, label in zip(k_values, colors_gradient, labels_gradient):
    Z_r = create_Z_profile(r, k, Z_min, Z_max)
    Z_profiles.append((label, color, Z_r))

# ============================================================================
# Window function for breathing effect
# ============================================================================

def gaussian_powerlaw_weight(r, r_center, gamma=-1.0, sigma=1.0):
    """
    Gaussian window function with power-law flux weighting.
    
    W(r; Q) = (1 / (sqrt(2π) σ r² ln 10)) * exp(-(log r - log r_Q)² / (2σ²))
    with additional r^gamma factor for flux weighting.
    """
    log_r = np.log10(r)
    log_r_center = np.log10(r_center)
    weight = np.exp(-0.5 * ((log_r - log_r_center) / sigma)**2) * r**gamma
    # Normalize so integral = 1
    norm = np.trapz(weight, r)
    if norm > 0:
        weight /= norm
    return weight

# ============================================================================
# Compute line ratios as function of Q with breathing effect
# ============================================================================

def compute_line_ratios_vs_Q(r_ref, Z_profile, gamma):
    """
    Compute line ratios as a function of Q for given r_ref, Z(r), and gamma.
    
    Parameters:
    -----------
    r_ref : float
        Reference radius (cm) at Q_ref
    Z_profile : array
        Z(r) profile
    gamma : float
        Power-law index for flux weighting
        
    Returns:
    --------
    results : dict
        Dictionary with logQ, MgII/CIV, (SiIV+OIV)/CIV ratios
    """
    civ_list, mg2_list, si4_list, o4_list = [], [], [], []
    
    for Q in Q_plot:
        # Breathing effect: r_Q ∝ Q^(1/2)
        r_center = r_ref * (Q / Q_ref)**0.5
        
        # Compute phi at each r
        phi_r = np.log10(Q) - 2 * np.log10(r)
        
        # Get window weights
        weights = gaussian_powerlaw_weight(r, r_center, gamma=gamma, sigma=sigma)
        
        # Interpolate line intensities at (phi_r, Z_r)
        # Vectorized evaluation (more efficient)
        CIV = C4_interp_2D(phi_r, Z_profile, grid=False).flatten()
        MgII = Mg2_interp_2D(phi_r, Z_profile, grid=False).flatten()
        SiIV = Si4_interp_2D(phi_r, Z_profile, grid=False).flatten()
        OIV = O4_interp_2D(phi_r, Z_profile, grid=False).flatten()
        
        # Weighted integral over r
        civ_list.append(np.trapz(CIV * weights, r))
        mg2_list.append(np.trapz(MgII * weights, r))
        si4_list.append(np.trapz(SiIV * weights, r))
        o4_list.append(np.trapz(OIV * weights, r))
    
    civ_arr = np.array(civ_list)
    mg2_arr = np.array(mg2_list)
    si4_arr = np.array(si4_list)
    o4_arr = np.array(o4_list)
    
    return {
        'logQ': logQ_plot,
        'CIV': civ_arr,
        'MgII': mg2_arr,
        'SiIV': si4_arr,
        'OIV': o4_arr,
        'MgII/CIV': mg2_arr / civ_arr,
        '(SiIV+OIV)/CIV': (si4_arr + o4_arr) / civ_arr
    }

# ============================================================================
# Compute results for all combinations
# ============================================================================

print("Computing line ratios with breathing effect...")
all_results = {}

for r_ref in r_ref_grid:
    results_gamma = {}
    for gamma in gammas:
        results_profile = {}
        for label, color, Z_r in Z_profiles:
            results = compute_line_ratios_vs_Q(r_ref, Z_r, gamma)
            results['color'] = color
            results_profile[label] = results
        results_gamma[gamma] = results_profile
    all_results[r_ref] = results_gamma

# ============================================================================
# Plotting functions
# ============================================================================

def Q_to_log_rQ(logQ, r_ref):
    """Convert log Q to log r_Q in pc."""
    Q = 10**logQ
    rQ = r_ref * (Q / Q_ref)**0.5
    return np.log10(rQ / cm_to_pc)

def log_rQ_to_logQ(log_r_pc, r_ref):
    """Convert log r_Q in pc to log Q."""
    r_pc = 10**log_r_pc
    r = r_pc * cm_to_pc
    Q = Q_ref * (r / r_ref)**2
    return np.log10(Q)

def plot_line_ratios_vs_Q(r_ref, output_dir="line_ratio_plots"):
    """Plot line ratios vs Q for a given r_ref."""
    os.makedirs(output_dir, exist_ok=True)
    results_gamma = all_results[r_ref]
    gamma1, gamma2 = gammas
    
    # Plot 1: MgII/CIV
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for label in results_gamma[gamma1]:
        color = results_gamma[gamma1][label]['color']
        logQ = results_gamma[gamma1][label]['logQ']
        ratio_1 = results_gamma[gamma1][label]['MgII/CIV']
        ratio_2 = results_gamma[gamma2][label]['MgII/CIV']
        
        ax.fill_between(logQ, np.minimum(ratio_1, ratio_2),
                       np.maximum(ratio_1, ratio_2),
                       color=color, alpha=0.6, label=label)
    
    # Top axis: log10(r_Q / pc)
    secax = ax.secondary_xaxis('top', functions=(
        lambda x: Q_to_log_rQ(x, r_ref),
        lambda x: log_rQ_to_logQ(x, r_ref)
    ))
    secax.set_xlabel(r'$\log\, r_Q\ \mathrm{[pc]}$', labelpad=10)
    
    ax.set_xlabel(r'$\log Q$')
    ax.set_ylabel(r'$\rm MgII / CIV$')
    ax.set_yscale('log')
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.minorticks_on()
    ax.tick_params(top=True, right=True, axis='both', which='major', 
                   length=8, width=1.5, direction='in')
    ax.tick_params(top=True, right=True, axis='both', which='minor', 
                   length=4, width=1, direction='in')
    ax.legend(title=r"$\rm Z\ Profile$", fontsize=11, loc='upper right')
    
    log_rref = np.log10(r_ref)
    fname = f"MgII_CIV_ratio_rref_log{log_rref:.2f}.png"
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, fname), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Plot 2: (SiIV+OIV)/CIV
    fig, ax = plt.subplots(figsize=(8, 6))
    
    for label in results_gamma[gamma1]:
        color = results_gamma[gamma1][label]['color']
        logQ = results_gamma[gamma1][label]['logQ']
        ratio_1 = results_gamma[gamma1][label]['(SiIV+OIV)/CIV']
        ratio_2 = results_gamma[gamma2][label]['(SiIV+OIV)/CIV']
        
        ax.fill_between(logQ, np.minimum(ratio_1, ratio_2),
                       np.maximum(ratio_1, ratio_2),
                       color=color, alpha=0.6, label=label)
    
    # Top axis
    secax = ax.secondary_xaxis('top', functions=(
        lambda x: Q_to_log_rQ(x, r_ref),
        lambda x: log_rQ_to_logQ(x, r_ref)
    ))
    secax.set_xlabel(r'$\log\, r_Q\ \mathrm{[pc]}$', labelpad=10)
    
    ax.set_xlabel(r'$\log Q$')
    ax.set_ylabel(r'$\rm (SiIV + OIV) / CIV$')
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
    ax.minorticks_on()
    ax.tick_params(top=True, right=True, axis='both', which='major', 
                   length=8, width=1.5, direction='in')
    ax.tick_params(top=True, right=True, axis='both', which='minor', 
                   length=4, width=1, direction='in')
    ax.legend(title=r"$\rm Z\ Profile$", fontsize=11, loc='upper right')
    
    fname = f"SiIV_OIV_CIV_ratio_rref_log{log_rref:.2f}.png"
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, fname), dpi=300, bbox_inches='tight')
    plt.close()

# ============================================================================
# Generate all plots
# ============================================================================

print("Generating plots...")
for r_ref in r_ref_grid:
    plot_line_ratios_vs_Q(r_ref)

print("Done! Plots saved in 'line_ratio_plots' directory.")

# ============================================================================
# Optional: Create summary plot for a single r_ref
# ============================================================================

# Create a summary plot for the middle r_ref value
r_ref_summary = r_ref_grid[len(r_ref_grid)//2]
results_gamma = all_results[r_ref_summary]
gamma1, gamma2 = gammas

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Left panel: MgII/CIV
ax = axes[0]
for label in results_gamma[gamma1]:
    color = results_gamma[gamma1][label]['color']
    logQ = results_gamma[gamma1][label]['logQ']
    ratio_1 = results_gamma[gamma1][label]['MgII/CIV']
    ratio_2 = results_gamma[gamma2][label]['MgII/CIV']
    
    ax.fill_between(logQ, np.minimum(ratio_1, ratio_2),
                   np.maximum(ratio_1, ratio_2),
                   color=color, alpha=0.6, label=label)

ax.set_xlabel(r'$\log Q$')
ax.set_ylabel(r'$\rm MgII / CIV$')
ax.set_yscale('log')
ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
ax.minorticks_on()
ax.tick_params(top=True, right=True, axis='both', which='major', 
               length=8, width=1.5, direction='in')
ax.tick_params(top=True, right=True, axis='both', which='minor', 
               length=4, width=1, direction='in')
ax.legend(title=r"$\rm Z\ Profile$", fontsize=10)

# Right panel: (SiIV+OIV)/CIV
ax = axes[1]
for label in results_gamma[gamma1]:
    color = results_gamma[gamma1][label]['color']
    logQ = results_gamma[gamma1][label]['logQ']
    ratio_1 = results_gamma[gamma1][label]['(SiIV+OIV)/CIV']
    ratio_2 = results_gamma[gamma2][label]['(SiIV+OIV)/CIV']
    
    ax.fill_between(logQ, np.minimum(ratio_1, ratio_2),
                   np.maximum(ratio_1, ratio_2),
                   color=color, alpha=0.6, label=label)

ax.set_xlabel(r'$\log Q$')
ax.set_ylabel(r'$\rm (SiIV + OIV) / CIV$')
ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.5)
ax.minorticks_on()
ax.tick_params(top=True, right=True, axis='both', which='major', 
               length=8, width=1.5, direction='in')
ax.tick_params(top=True, right=True, axis='both', which='minor', 
               length=4, width=1, direction='in')
ax.legend(title=r"$\rm Z\ Profile$", fontsize=10)

plt.tight_layout()
log_rref = np.log10(r_ref_summary)
plt.savefig(f'line_ratios_summary_rref_log{log_rref:.2f}.png', 
            dpi=300, bbox_inches='tight')
plt.close()

print(f"Summary plot saved as 'line_ratios_summary_rref_log{log_rref:.2f}.png'")
