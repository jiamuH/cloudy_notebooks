#!/usr/bin/env python3
"""
Fit observed line ratios using pre-computed Cloudy models.

This script:
1. Loads observed line ratios for rm002 (from observed_line_ratio_data/)
2. Loads pre-computed model grid from mcmc_data/
3. Uses NGP (Nearest Grid Point) interpolation for MCMC
4. Fits for k (metallicity gradient) and conversion factor from Q to F1350
5. Fits mg2c4 and (si4+o4)/c4 ratios separately first, then jointly

Requirements:
- emcee: pip install emcee
- corner: pip install corner
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.optimize import minimize
from scipy.interpolate import interp1d, griddata
import emcee
import corner
import os
import re
from astropy.cosmology import FlatLambdaCDM
from astropy import units as u
from astropy import constants as const

# Set up matplotlib
plt.rcParams.update({
    'text.usetex': True,
    'axes.linewidth': 2,
    'font.family': 'serif',
    'font.weight': 'heavy',
    'font.size': 16,
})
plt.rcParams['text.latex.preamble'] = r'\usepackage{bm} \boldmath'

# Configuration
rm_id = "rm002"
model_file_pattern = "mcmc_data/line_ratios_k_grid_gamma{gamma:.1f}_rref19.00.dat"
gamma_values = np.arange(-1.5, 0.1, 0.1)  # -1.5 to 0.0 in steps of 0.1
observed_data_file = f"observed_line_ratio_data/{rm_id}_line_ratios.dat"
output_dir = "fit_results"
plot_dir = "fit_plots"

# Create output directories
os.makedirs(output_dir, exist_ok=True)
os.makedirs(plot_dir, exist_ok=True)

# Model uncertainty (fractional error from grid spacing/interpolation)
MODEL_UNCERTAINTY = 0.1  # 10% uncertainty

# Cosmology (using standard values)
cosmo = FlatLambdaCDM(H0=70, Om0=0.3)

# Wavelength of 1350A in rest frame
LAMBDA_1350 = 1350.0 * u.Angstrom  # Rest frame wavelength


def load_observed_data(filename):
    """
    Load observed line ratio data and extract redshift.
    
    Returns:
    --------
    data : dict
        Dictionary with keys: 'mg2_c4', 'si4_c4', 'c3_c4', 'redshift'
        Each ratio contains: 'f1350', 'ratio', 'ratio_err', 'mjd'
    """
    data = {'mg2_c4': None, 'si4_c4': None, 'c3_c4': None, 'redshift': None}
    redshift = None
    
    with open(filename, 'r') as f:
        for line in f:
            # Extract redshift from header (format: # Line ratios for rm002 (z = 1.755350))
            if line.startswith('#') and ('z =' in line or '(z =' in line):
                match = re.search(r'\(?\s*z\s*=\s*([\d.]+)\)?', line)
                if match:
                    redshift = float(match.group(1))
                    data['redshift'] = redshift
                    continue
            if line.startswith('#') or not line.strip():
                continue
            
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            
            f1350 = float(parts[0])
            ratio = float(parts[1])
            ratio_err = float(parts[2])
            mjd = float(parts[3])
            ratio_type = parts[4]
            
            if ratio_type == 'mg2_c4':
                if data['mg2_c4'] is None:
                    data['mg2_c4'] = {'f1350': [], 'ratio': [], 'ratio_err': [], 'mjd': []}
                data['mg2_c4']['f1350'].append(f1350)
                data['mg2_c4']['ratio'].append(ratio)
                data['mg2_c4']['ratio_err'].append(ratio_err)
                data['mg2_c4']['mjd'].append(mjd)
            
            elif ratio_type == 'si4_c4':
                if data['si4_c4'] is None:
                    data['si4_c4'] = {'f1350': [], 'ratio': [], 'ratio_err': [], 'mjd': []}
                data['si4_c4']['f1350'].append(f1350)
                data['si4_c4']['ratio'].append(ratio)
                data['si4_c4']['ratio_err'].append(ratio_err)
                data['si4_c4']['mjd'].append(mjd)
            
            elif ratio_type == 'c3_c4':
                if data['c3_c4'] is None:
                    data['c3_c4'] = {'f1350': [], 'ratio': [], 'ratio_err': [], 'mjd': []}
                data['c3_c4']['f1350'].append(f1350)
                data['c3_c4']['ratio'].append(ratio)
                data['c3_c4']['ratio_err'].append(ratio_err)
                data['c3_c4']['mjd'].append(mjd)
    
    # Convert to numpy arrays
    for key in data:
        if data[key] is not None and key != 'redshift':
            data[key] = {k: np.array(v) for k, v in data[key].items()}
    
    return data


def compute_photon_flux_conversion(redshift):
    """
    Compute conversion factor from Q (ionizing photon rate) to photon flux.
    
    photon_flux = Q / (4π * d_L^2)  [photons/s/cm^2]
    
    Returns log10(4π * d_L^2) for use in converting F1350 to Q.
    
    Parameters:
    -----------
    redshift : float
        Redshift of the object
    
    Returns:
    --------
    log_4pi_dL2 : float
        log10(4π * d_L^2) in cm^2
    """
    if redshift is None or redshift <= 0:
        # Return a default if redshift not available (won't be used)
        return None
    
    # Compute luminosity distance
    d_L = cosmo.luminosity_distance(redshift)
    d_L_cm = d_L.to(u.cm).value
    
    # photon_flux = Q / (4π * d_L^2)
    # So: Q = photon_flux * (4π * d_L^2)
    log_4pi_dL2 = np.log10(4 * np.pi * d_L_cm**2)
    
    return log_4pi_dL2


def load_model_grid(gamma_values, model_file_pattern):
    """
    Load pre-computed model grid for multiple gamma values.
    
    Parameters:
    -----------
    gamma_values : array
        Array of gamma values to load
    model_file_pattern : str
        Pattern for model file names, e.g., "mcmc_data/line_ratios_k_grid_gamma-{gamma:.1f}_rref19.00.dat"
    
    Returns:
    --------
    models : dict
        Dictionary with structure: models[gamma][k][logQ] = {'mg2c4': value, 'si4o4c4': value}
    k_values : array
        Array of k values
    logQ_values : array
        Array of logQ values
    gamma_values_loaded : array
        Array of gamma values that were successfully loaded
    """
    models = {}
    k_values_set = set()
    logQ_values_set = set()
    gamma_values_loaded = []
    
    for gamma in gamma_values:
        filename = model_file_pattern.format(gamma=gamma)
        if not os.path.exists(filename):
            print(f"Warning: Model file not found: {filename}, skipping gamma={gamma:.1f}")
            continue
        
        gamma_values_loaded.append(gamma)
        models[gamma] = {}
        current_k = None
        
        with open(filename, 'r') as f:
            for line in f:
                if line.startswith('# k ='):
                    # New k block
                    current_k = float(line.split('=')[1].strip())
                    k_values_set.add(current_k)
                    if current_k not in models[gamma]:
                        models[gamma][current_k] = {}
                
                elif not line.startswith('#') and line.strip():
                    parts = line.strip().split()
                    if len(parts) >= 4:
                        k = float(parts[0])
                        logQ = float(parts[1])
                        mg2c4 = float(parts[2])
                        si4o4c4 = float(parts[3])
                        
                        logQ_values_set.add(logQ)
                        models[gamma][k][logQ] = {'mg2c4': mg2c4, 'si4o4c4': si4o4c4}
    
    k_values = np.array(sorted(k_values_set))
    logQ_values = np.array(sorted(logQ_values_set))
    gamma_values_loaded = np.array(sorted(gamma_values_loaded))
    
    return models, k_values, logQ_values, gamma_values_loaded


def interpolate_k_gamma_grid(models, k_values, logQ_values, gamma_values, n_k_interp=100, n_gamma_interp=50):
    """
    Interpolate the k and gamma grids to have more points for smoother MCMC sampling.
    
    Parameters:
    -----------
    models : dict
        Original model grid with structure: models[gamma][k][logQ]
    k_values : array
        Original k grid values
    logQ_values : array
        logQ grid values (unchanged)
    gamma_values : array
        Original gamma grid values
    n_k_interp : int
        Number of k values in interpolated grid
    n_gamma_interp : int
        Number of gamma values in interpolated grid
    
    Returns:
    --------
    models_interp : dict
        Interpolated model grid with structure: models_interp[gamma][k][logQ]
    k_values_interp : array
        Interpolated k grid values
    gamma_values_interp : array
        Interpolated gamma grid values
    """
    k_min = k_values.min()
    k_max = k_values.max()
    k_values_interp = np.linspace(k_min, k_max, n_k_interp)
    
    gamma_min = gamma_values.min()
    gamma_max = gamma_values.max()
    gamma_values_interp = np.linspace(gamma_min, gamma_max, n_gamma_interp)
    
    models_interp = {}
    
    # For each logQ value, interpolate across k and gamma
    for logQ in logQ_values:
        # Collect all data points (k, gamma, ratio) for this logQ
        points_k = []
        points_gamma = []
        mg2c4_vals = []
        si4o4c4_vals = []
        
        for gamma in gamma_values:
            if gamma not in models:
                continue
            for k in k_values:
                if k in models[gamma] and logQ in models[gamma][k]:
                    points_k.append(k)
                    points_gamma.append(gamma)
                    mg2c4_vals.append(models[gamma][k][logQ]['mg2c4'])
                    si4o4c4_vals.append(models[gamma][k][logQ]['si4o4c4'])
        
        if len(points_k) < 3:
            continue  # Need at least 3 points for 2D interpolation
        
        points = np.column_stack([points_k, points_gamma])
        mg2c4_vals = np.array(mg2c4_vals)
        si4o4c4_vals = np.array(si4o4c4_vals)
        
        # Interpolate in log space for ratios
        log_mg2c4_vals = np.log10(mg2c4_vals)
        log_si4o4c4_vals = np.log10(si4o4c4_vals)
        
        # Create grid for interpolation
        k_grid, gamma_grid = np.meshgrid(k_values_interp, gamma_values_interp, indexing='ij')
        grid_points = np.column_stack([k_grid.ravel(), gamma_grid.ravel()])
        
        # Interpolate using griddata
        log_mg2c4_interp = griddata(points, log_mg2c4_vals, grid_points, method='linear', fill_value=np.nan)
        log_si4o4c4_interp = griddata(points, log_si4o4c4_vals, grid_points, method='linear', fill_value=np.nan)
        
        # Reshape and store
        log_mg2c4_interp = log_mg2c4_interp.reshape(k_values_interp.shape[0], gamma_values_interp.shape[0])
        log_si4o4c4_interp = log_si4o4c4_interp.reshape(k_values_interp.shape[0], gamma_values_interp.shape[0])
        
        for i, k_interp in enumerate(k_values_interp):
            for j, gamma_interp in enumerate(gamma_values_interp):
                if gamma_interp not in models_interp:
                    models_interp[gamma_interp] = {}
                if k_interp not in models_interp[gamma_interp]:
                    models_interp[gamma_interp][k_interp] = {}
                
                if not np.isnan(log_mg2c4_interp[i, j]):
                    models_interp[gamma_interp][k_interp][logQ] = {
                        'mg2c4': 10**log_mg2c4_interp[i, j],
                        'si4o4c4': 10**log_si4o4c4_interp[i, j]
                    }
    
    return models_interp, k_values_interp, gamma_values_interp


def ngp_interpolate(models, k_values, logQ_values, gamma_values, k, logQ, gamma):
    """
    Nearest Grid Point interpolation with uncertainty estimate.
    
    Parameters:
    -----------
    models : dict
        Model grid with structure: models[gamma][k][logQ]
    k_values : array
        Array of k values
    logQ_values : array
        Array of logQ values
    gamma_values : array
        Array of gamma values
    k : float
        k value to interpolate
    logQ : float
        logQ value to interpolate
    gamma : float
        gamma value to interpolate
    
    Returns:
    --------
    result : dict or None
        Dictionary with 'mg2c4', 'si4o4c4', and their uncertainties, or None if out of bounds
    """
    # Find nearest gamma
    gamma_idx = np.argmin(np.abs(gamma_values - gamma))
    gamma_nearest = gamma_values[gamma_idx]
    
    # Find nearest k
    k_idx = np.argmin(np.abs(k_values - k))
    k_nearest = k_values[k_idx]
    
    # Find nearest logQ
    logQ_idx = np.argmin(np.abs(logQ_values - logQ))
    logQ_nearest = logQ_values[logQ_idx]
    
    # Check bounds
    if (gamma_nearest not in models or 
        k_nearest not in models[gamma_nearest] or 
        logQ_nearest not in models[gamma_nearest][k_nearest]):
        return None
    
    model_ratio = models[gamma_nearest][k_nearest][logQ_nearest].copy()
    
    # Add uncertainty (fractional error)
    model_ratio['mg2c4_err'] = model_ratio['mg2c4'] * MODEL_UNCERTAINTY
    model_ratio['si4o4c4_err'] = model_ratio['si4o4c4'] * MODEL_UNCERTAINTY
    
    return model_ratio


def log_likelihood_single_ratio(params, observed_data, ratio_type, models, k_values, logQ_values, 
                                  gamma_values, log_4pi_dL2=None):
    """
    Compute log-likelihood for a single ratio type.
    
    Parameters:
    -----------
    params : array
        [k, gamma, log_C_Q, offset]
        k: metallicity gradient
        gamma: power-law index
        log_C_Q: log10 of C_Q, where F1350 = C_Q * photon_flux
        offset: multiplicative offset between observed and model ratios
    observed_data : dict
        Observed data for the specific ratio type
    ratio_type : str
        'mg2_c4' or 'si4_c4'
    models : dict
        Model grid with structure: models[gamma][k][logQ]
    k_values : array
        k grid values
    logQ_values : array
        logQ grid values
    gamma_values : array
        gamma grid values
    log_4pi_dL2 : float
        log10(4π * d_L^2) from luminosity distance (if redshift available)
    
    Returns:
    --------
    log_likelihood : float
        Log-likelihood
    """
    k, gamma, log_C_Q, offset = params
    
    # Check bounds
    if k < k_values.min() or k > k_values.max():
        return -np.inf
    if gamma < gamma_values.min() or gamma > gamma_values.max():
        return -np.inf
    
    if observed_data is None or len(observed_data['f1350']) == 0:
        return -np.inf
    
    f1350_obs = observed_data['f1350']
    ratio_obs = observed_data['ratio']
    ratio_err_obs = observed_data['ratio_err']
    
    # Convert F1350 to logQ:
    # Step 1: Q -> photon_flux: photon_flux = Q / (4π * d_L^2)
    # Step 2: photon_flux -> F1350: F1350 = C_Q * photon_flux
    # So: F1350 = C_Q * Q / (4π * d_L^2)
    # Rearranging: Q = F1350 * (4π * d_L^2) / C_Q
    # Taking log: log Q = log10(F1350) + log10(4π * d_L^2) - log10(C_Q)
    if log_4pi_dL2 is not None:
        logQ_obs = np.log10(f1350_obs) + log_4pi_dL2 - log_C_Q
    else:
        # Fallback: assume log_4pi_dL2 is included in log_C_Q
        logQ_obs = np.log10(f1350_obs) - log_C_Q
    
    log_likelihood = 0.0
    
    # Determine which model ratio to use
    model_key = 'mg2c4' if ratio_type == 'mg2_c4' else 'si4o4c4'
    model_err_key = 'mg2c4_err' if ratio_type == 'mg2_c4' else 'si4o4c4_err'
    
    # Check if converted logQ values are within model grid bounds
    if logQ_obs.min() < logQ_values.min() - 0.1 or logQ_obs.max() > logQ_values.max() + 0.1:
        # Data points outside model grid - this suggests log_C_Q is wrong
        # Return very low likelihood but not -inf to allow optimization to find better values
        return -1e6
    
    # Interpolate model ratios
    for f1350, ratio, err, logQ in zip(f1350_obs, ratio_obs, ratio_err_obs, logQ_obs):
        model_result = ngp_interpolate(models, k_values, logQ_values, gamma_values, k, logQ, gamma)
        if model_result is None:
            # Point outside grid - penalize but don't completely reject
            return -1e6
        
        model_ratio = model_result[model_key]
        model_ratio_err = model_result[model_err_key]
        
        # Apply multiplicative offset: compare (observed / offset) to model
        # offset is a multiplicative factor: ratio_corrected = ratio / offset
        ratio_corrected = ratio / offset
        
        # Total error: combine observational and model uncertainties
        total_err = np.sqrt(err**2 + model_ratio_err**2)
        
        # Gaussian likelihood
        chi2 = ((ratio_corrected - model_ratio) / total_err) ** 2
        log_likelihood += -0.5 * chi2 - 0.5 * np.log(2 * np.pi * total_err**2)
    
    return log_likelihood


def log_likelihood_joint(params, observed_data, models, k_values, logQ_values, gamma_values, log_4pi_dL2=None):
    """
    Compute joint log-likelihood for mg2c4 and (si4+o4)/c4 ratios.
    
    Parameters:
    -----------
    params : array
        [k, gamma, log_C_Q, offset_mg2, offset_si4]
        k: metallicity gradient
        gamma: power-law index
        log_C_Q: log10 of C_Q, where F1350 = C_Q * photon_flux
        Separate offsets for each ratio type
    log_4pi_dL2 : float
        log10(4π * d_L^2) from luminosity distance (if redshift available)
    """
    k, gamma, log_C_Q, offset_mg2, offset_si4 = params
    
    # Check bounds
    if k < k_values.min() or k > k_values.max():
        return -np.inf
    if gamma < gamma_values.min() or gamma > gamma_values.max():
        return -np.inf
    
    log_likelihood = 0.0
    
    # Process mg2_c4 data
    if observed_data['mg2_c4'] is not None:
        params_mg2 = [k, gamma, log_C_Q, offset_mg2]
        ll_mg2 = log_likelihood_single_ratio(
            params_mg2, observed_data['mg2_c4'], 'mg2_c4', models, k_values, logQ_values, gamma_values, log_4pi_dL2
        )
        if not np.isfinite(ll_mg2) or ll_mg2 < -1e5:
            return -np.inf
        log_likelihood += ll_mg2
    
    # Process si4_c4 data
    # NOTE: The model has (si4+o4)/c4, but observed data only has si4/c4
    # We use si4/c4 as a proxy for (si4+o4)/c4
    if observed_data['si4_c4'] is not None:
        params_si4 = [k, gamma, log_C_Q, offset_si4]
        ll_si4 = log_likelihood_single_ratio(
            params_si4, observed_data['si4_c4'], 'si4_c4', models, k_values, logQ_values, gamma_values, log_4pi_dL2
        )
        if not np.isfinite(ll_si4) or ll_si4 < -1e5:
            return -np.inf
        log_likelihood += ll_si4
    
    return log_likelihood


def log_prior(params, k_values, gamma_values, logQ_values, log_4pi_dL2=None, 
              obs_f1350_min=None, obs_f1350_max=None, is_joint=False):
    """
    Prior distribution for parameters.
    
    Parameters:
    -----------
    params : array
        For single ratio: [k, gamma, log_C_Q, offset]
        For joint: [k, gamma, log_C_Q, offset_mg2, offset_si4]
        k: metallicity gradient
        gamma: power-law index
        log_C_Q: log10 of C_Q, where F1350 = C_Q * photon_flux
    k_values : array
        k grid values (for bounds)
    gamma_values : array
        gamma grid values (for bounds)
    logQ_values : array
        logQ grid values (for computing C_Q prior)
    log_4pi_dL2 : float
        log10(4π * d_L^2) from luminosity distance
    obs_f1350_min : float
        Minimum observed F1350 value (for computing C_Q prior)
    obs_f1350_max : float
        Maximum observed F1350 value (for computing C_Q prior)
    is_joint : bool
        Whether this is a joint fit (with separate offsets)
    
    Returns:
    --------
    log_prior : float
        Log prior probability
    """
    k = params[0]
    gamma = params[1]
    log_C_Q = params[2]
    
    # Uniform prior on k within grid bounds
    if k < k_values.min() or k > k_values.max():
        return -np.inf
    
    # Uniform prior on gamma within grid bounds
    if gamma < gamma_values.min() or gamma > gamma_values.max():
        return -np.inf
    
    # Prior on log_C_Q: constrain to ensure all observed data maps to logQ range [54, 56]
    # logQ = log10(F1350) + log_4pi_dL2 - log_C_Q
    # For all data to be in [logQ_min, logQ_max]:
    #   logQ_min = log10(F1350_min) + log_4pi_dL2 - log_C_Q_max >= logQ_values.min()
    #   logQ_max = log10(F1350_max) + log_4pi_dL2 - log_C_Q_min <= logQ_values.max()
    # So:
    #   log_C_Q_max <= log10(F1350_min) + log_4pi_dL2 - logQ_values.min()
    #   log_C_Q_min >= log10(F1350_max) + log_4pi_dL2 - logQ_values.max()
    if log_4pi_dL2 is not None and obs_f1350_min is not None and obs_f1350_max is not None:
        log_F1350_min = np.log10(obs_f1350_min)
        log_F1350_max = np.log10(obs_f1350_max)
        logQ_min = logQ_values.min()
        logQ_max = logQ_values.max()
        
        # Compute HARD bounds for log_C_Q to ensure model F1350 range covers all observed data
        # model_F1350 = 10^(log_C_Q + logQ - log_4pi_dL2)
        # So: log10(model_F1350) = log_C_Q + logQ - log_4pi_dL2
        
        # Hard requirement: model_F1350_max (at logQ_max=56) >= obs_F1350_max
        #   log_C_Q + logQ_max - log_4pi_dL2 >= log_F1350_max
        #   log_C_Q >= log_F1350_max - logQ_max + log_4pi_dL2
        log_C_Q_min = log_F1350_max - logQ_max + log_4pi_dL2
        
        # Hard requirement: model_F1350_min (at logQ_min=54) <= obs_F1350_min
        #   log_C_Q + logQ_min - log_4pi_dL2 <= log_F1350_min
        #   log_C_Q <= log_F1350_min - logQ_min + log_4pi_dL2
        log_C_Q_max = log_F1350_min - logQ_min + log_4pi_dL2
        
        # These are hard boundaries - model must cover all data
        if log_C_Q < log_C_Q_min or log_C_Q > log_C_Q_max:
            return -np.inf
    else:
        # Fallback: use wider range if observed data not available
        if log_C_Q < -16.0 or log_C_Q > -12.0:
            return -np.inf
    # Uniform prior to let data determine the value
    log_prior_conv = 0.0
    
    # Prior on offset: multiplicative factor, should be positive and reasonable
    # offset is a multiplicative factor: ratio_corrected = ratio / offset
    # So offset should be > 0, typically between 0.1 and 10 (factors of 10)
    if is_joint:
        offset_mg2 = params[3]
        offset_si4 = params[4]
        if offset_mg2 <= 0 or offset_mg2 > 20 or offset_si4 <= 0 or offset_si4 > 20:
            return -np.inf
    else:
        offset = params[3]
        if offset <= 0 or offset > 20:
            return -np.inf
    
    return log_prior_conv


def log_posterior_single(params, observed_data, ratio_type, models, k_values, logQ_values, gamma_values, log_4pi_dL2=None):
    """Log posterior for single ratio."""
    # Get observed F1350 range for prior
    obs_f1350_min = None
    obs_f1350_max = None
    if observed_data is not None and 'f1350' in observed_data and len(observed_data['f1350']) > 0:
        obs_f1350_min = observed_data['f1350'].min()
        obs_f1350_max = observed_data['f1350'].max()
    
    lp = log_prior(params, k_values, gamma_values, logQ_values, log_4pi_dL2, 
                   obs_f1350_min, obs_f1350_max, is_joint=False)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood_single_ratio(params, observed_data, ratio_type, models, k_values, logQ_values, gamma_values, log_4pi_dL2)


def log_posterior_joint(params, observed_data, models, k_values, logQ_values, gamma_values, log_4pi_dL2=None):
    """Log posterior for joint fit."""
    # Get observed F1350 range from all available data
    obs_f1350_min = None
    obs_f1350_max = None
    obs_f1350_all = []
    for ratio_type in ['mg2_c4', 'si4_c4']:
        if observed_data.get(ratio_type) is not None and 'f1350' in observed_data[ratio_type]:
            obs_f1350_all.extend(observed_data[ratio_type]['f1350'])
    if len(obs_f1350_all) > 0:
        obs_f1350_all = np.array(obs_f1350_all)
        obs_f1350_min = obs_f1350_all.min()
        obs_f1350_max = obs_f1350_all.max()
    
    lp = log_prior(params, k_values, gamma_values, logQ_values, log_4pi_dL2,
                   obs_f1350_min, obs_f1350_max, is_joint=True)
    if not np.isfinite(lp):
        return -np.inf
    return lp + log_likelihood_joint(params, observed_data, models, k_values, logQ_values, gamma_values, log_4pi_dL2)


def run_mcmc(observed_data, ratio_type, models, k_values, logQ_values, gamma_values,
              k_init, gamma_init, log_C_Q_init, offset_init=1.0, offset_init2=1.0, 
              log_4pi_dL2=None, nwalkers=32, nsteps=1000, burn_in=500):
    """
    Run MCMC for a single ratio type.
    
    Returns:
    --------
    samples : array
        MCMC samples
    """
    if ratio_type == 'joint':
        ndim = 5  # k, gamma, log_C_Q, offset_mg2, offset_si4
    else:
        ndim = 4  # k, gamma, log_C_Q, offset
    
    # Starting positions around the initial guess
    if ratio_type == 'joint':
        pos = np.array([k_init, gamma_init, log_C_Q_init, offset_init, offset_init2]) + 1e-3 * np.random.randn(nwalkers, ndim)
    else:
        pos = np.array([k_init, gamma_init, log_C_Q_init, offset_init]) + 1e-3 * np.random.randn(nwalkers, ndim)
    
    # Create sampler
    if ratio_type == 'joint':
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_posterior_joint,
            args=(observed_data, models, k_values, logQ_values, gamma_values, log_4pi_dL2)
        )
    else:
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, log_posterior_single,
            args=(observed_data[ratio_type], ratio_type, models, k_values, logQ_values, gamma_values, log_4pi_dL2)
        )
    
    print(f"Running MCMC with {nwalkers} walkers for {nsteps} steps...")
    sampler.run_mcmc(pos, nsteps, progress=True)
    
    # Get samples (discard burn-in)
    samples = sampler.chain[:, burn_in:, :].reshape(-1, ndim)
    
    return samples


def plot_fit(observed_data, models, k_values, logQ_values, gamma_values, params_dict, 
             ratio_types=['mg2_c4', 'si4_c4'], filename=None, use_joint_params=False, rm_id=None):
    """
    Create fit plot with model uncertainty bands.
    
    Parameters:
    -----------
    params_dict : dict
        Dictionary with keys like 'mg2_c4', 'si4_c4', 'joint'
        Each contains: 'k_median', 'k_std', 'log_C_Q_median', 'log_C_Q_std'
    use_joint_params : bool
        If True, use joint fit parameters for all ratios (for joint fit plots)
    rm_id : str
        RM ID for plot title
    """
    n_ratios = sum(1 for rt in ratio_types if observed_data[rt] is not None)
    if n_ratios == 0:
        return
    
    fig, axes = plt.subplots(1, n_ratios, figsize=(7*n_ratios, 6))
    if n_ratios == 1:
        axes = [axes]
    
    colors = {'mg2_c4': 'dodgerblue', 'si4_c4': 'deeppink', 'c3_c4': 'C2'}
    labels = {'mg2_c4': 'Mg II/C IV', 'si4_c4': '(Si IV+O IV)/C IV', 'c3_c4': 'C III]/C IV'}
    model_keys = {'mg2_c4': 'mg2c4', 'si4_c4': 'si4o4c4', 'c3_c4': None}
    
    # Get rm_id if not provided
    if rm_id is None:
        rm_id = observed_data.get('rm_id', 'unknown')
    
    ax_idx = 0
    for ratio_type in ratio_types:
        if observed_data[ratio_type] is None:
            continue
        
        ax = axes[ax_idx]
        color = colors.get(ratio_type, 'C0')
        label = labels.get(ratio_type, ratio_type)
        model_key = model_keys.get(ratio_type)
        
        if model_key is None:
            ax_idx += 1
            continue
        
        # Get parameters - if use_joint_params is True, always use joint params
        if use_joint_params and 'joint' in params_dict:
            params = params_dict['joint']
            # Get the appropriate offset for this ratio type
            if ratio_type == 'mg2_c4':
                offset_median = params.get('offset_mg2_median', 0.0)
            elif ratio_type == 'si4_c4':
                offset_median = params.get('offset_si4_median', 0.0)
            else:
                offset_median = 0.0
        elif ratio_type in params_dict:
            params = params_dict[ratio_type]
            offset_median = params.get('offset_median', 0.0)
        elif 'joint' in params_dict:
            params = params_dict['joint']
            # Get the appropriate offset for this ratio type
            if ratio_type == 'mg2_c4':
                offset_median = params.get('offset_mg2_median', 0.0)
            elif ratio_type == 'si4_c4':
                offset_median = params.get('offset_si4_median', 0.0)
            else:
                offset_median = 0.0
        else:
            ax_idx += 1
            continue
        
        k_median = params['k_median']
        k_std = params.get('k_std', 0.0)
        gamma_median = params.get('gamma_median', -1.0)  # Default to -1.0 if not found
        log_C_Q_median = params['log_C_Q_median']
        log_4pi_dL2_plot = params.get('log_4pi_dL2', None)
        
        f1350 = observed_data[ratio_type]['f1350']
        ratio = observed_data[ratio_type]['ratio']
        ratio_err = observed_data[ratio_type]['ratio_err']
        
        # Plot data
        ax.errorbar(f1350, ratio, yerr=ratio_err, fmt='o', ms=6, 
                   alpha=0.7, label='Observed', capsize=3, color=color, 
                   elinewidth=1.5, capthick=1.5)
        
        # Use the model grid logQ values (54-56) and convert them to F1350
        # Step 1: Q -> photon_flux: photon_flux = Q / (4π * d_L²)  [photons/s/cm²]
        # Step 2: photon_flux -> F1350: F1350 = C_Q * photon_flux  [erg/cm²/s/Å]
        # So: F1350 = C_Q * Q / (4π * d_L²)
        # Taking log: log10(F1350) = log10(C_Q) + log10(Q) - log10(4π * d_L²)
        # So: log10(F1350) = log_C_Q + logQ - log_4pi_dL2
        # Therefore: F1350 = 10^(log_C_Q + logQ - log_4pi_dL2)
        # This means if logQ spans 54-56 (2 orders of mag), F1350 should also span 2 orders of mag
        if log_4pi_dL2_plot is not None:
            # Convert model logQ grid to F1350
            f1350_model = 10**(log_C_Q_median + logQ_values - log_4pi_dL2_plot)
            # Verify: logQ range should give 100x range in F1350
            expected_range = 10**(logQ_values.max() - logQ_values.min())  # Should be ~100 for 54-56
            actual_range = f1350_model.max() / f1350_model.min()
            print(f"  Model logQ: {logQ_values.min():.2f} to {logQ_values.max():.2f} (span: {logQ_values.max() - logQ_values.min():.2f} dex)")
            print(f"  Expected F1350 range: {expected_range:.1f}x, Actual: {actual_range:.1f}x")
        else:
            f1350_model = 10**(log_C_Q_median + logQ_values)
        
        # Plot best-fit model with uncertainty
        ratio_model_best = []
        ratio_model_best_err = []
        for logQ in logQ_values:
            model_result = ngp_interpolate(models, k_values, logQ_values, gamma_values, k_median, logQ, gamma_median)
            if model_result is not None:
                # Store model ratio without offset (will apply multiplicatively later)
                ratio_model_best.append(model_result[model_key])
                ratio_model_best_err.append(model_result[model_key + '_err'])
            else:
                ratio_model_best.append(np.nan)
                ratio_model_best_err.append(np.nan)
        
        ratio_model_best = np.array(ratio_model_best)
        ratio_model_best_err = np.array(ratio_model_best_err)
        
        # Sort by F1350 for plotting
        sort_idx = np.argsort(f1350_model)
        f1350_model_sorted = f1350_model[sort_idx]
        ratio_model_best_sorted = ratio_model_best[sort_idx]
        ratio_model_best_err_sorted = ratio_model_best_err[sort_idx]
        
        # Diagnostic: Check that model spans expected range
        f1350_range_model = f1350_model_sorted.max() / f1350_model_sorted.min()
        f1350_range_obs = f1350.max() / f1350.min()
        print(f"  Model F1350 range: {f1350_model_sorted.min():.2e} to {f1350_model_sorted.max():.2e} ({f1350_range_model:.1f}x)")
        print(f"  Observed F1350 range: {f1350.min():.2e} to {f1350.max():.2e} ({f1350_range_obs:.1f}x)")
        print(f"  Model should span ~100x (2 orders of mag in logQ from 54-56)")
        
        # Ensure model covers observed range - check coverage
        coverage_min = f1350_model_sorted.min() / f1350.min()  # < 1 means model extends below data
        coverage_max = f1350.max() / f1350_model_sorted.max()  # < 1 means model extends above data
        if coverage_min > 0.8 or coverage_max > 0.8:
            print(f"  Warning: Model F1350 range may not fully cover observed data range")
            print(f"    Model min / Observed min = {coverage_min:.2f} (should be < 0.8)")
            print(f"    Observed max / Model max = {coverage_max:.2f} (should be < 0.8)")
            print(f"    Consider adjusting log_C_Q prior to ensure full coverage")
        
        # Plot fiducial k models with colorbar FIRST (so best fit is on top)
        fiducial_k = np.linspace(k_values.min(), k_values.max(), 5)
        
        # Use plasma colormap for k values
        k_min_plot = min(fiducial_k)
        k_max_plot = max(fiducial_k)
        norm = plt.Normalize(vmin=k_min_plot, vmax=k_max_plot)
        cmap = plt.colormaps['plasma']
        
        for k_fid in fiducial_k:
            # Check if k_fid is in the grid
            if k_fid < k_values.min() or k_fid > k_values.max():
                continue
            
            # Get color from colormap
            fid_color = cmap(norm(k_fid))
            
            # Use same F1350_model grid (same C_Q and log_4pi_dL2)
            # Use best-fit gamma for fiducial k models
            ratio_model_fid = []
            for logQ in logQ_values:
                model_result = ngp_interpolate(models, k_values, logQ_values, gamma_values, k_fid, logQ, gamma_median)
                if model_result is not None:
                    # Store model ratio without offset (will apply multiplicatively later)
                    ratio_model_fid.append(model_result[model_key])
                else:
                    ratio_model_fid.append(np.nan)
            
            ratio_model_fid = np.array(ratio_model_fid)
            # Sort by F1350 and apply multiplicative offset
            ratio_model_fid_sorted = ratio_model_fid[sort_idx] * offset_median
            ax.plot(f1350_model_sorted, ratio_model_fid_sorted, '-', lw=2.5, 
                   alpha=0.5, color=fid_color, label=f'k={k_fid:.1f}')
        
        # Plot best-fit model with uncertainty band LAST (so it's on top)
        # Apply multiplicative offset to model
        ratio_model_best_sorted_scaled = ratio_model_best_sorted * offset_median
        ratio_model_best_err_sorted_scaled = ratio_model_best_err_sorted * offset_median
        ax.plot(f1350_model_sorted, ratio_model_best_sorted_scaled, '-', lw=3.0, 
               label=f'Best fit: $k = {k_median:.3f} \pm {k_std:.3f}$', color=color, zorder=10)
        ax.fill_between(f1350_model_sorted, 
                       ratio_model_best_sorted_scaled - ratio_model_best_err_sorted_scaled,
                       ratio_model_best_sorted_scaled + ratio_model_best_err_sorted_scaled,
                       alpha=0.2, color=color, zorder=9)
        
        # Add colorbar for k values
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label(r'$k$ (metallicity gradient)', rotation=270, labelpad=20)
        
        # Use log scale for x-axis (F1350) to match the logQ scale on top axis
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel(r'$F_{\lambda,1350}~\rm [erg~cm^{-2}~s^{-1}~\AA^{-1}]$')
        ax.set_ylabel(label)
        ax.set_title(f'{rm_id}: {label}')
        
        # Set x-axis limits to show full model range, ensuring observed data is visible
        x_min = min(f1350.min(), f1350_model_sorted.min()) * 0.8
        x_max = max(f1350.max(), f1350_model_sorted.max()) * 1.2
        ax.set_xlim(x_min, x_max)
        
        # Add secondary x-axis for log Q
        # The model uses logQ values from 54 to 56
        # We convert these to F1350 using: F1350 = 10^(log_C_Q + logQ - log_4pi_dL2)
        # So the reverse is: logQ = log10(F1350) - log_C_Q + log_4pi_dL2
        # Since bottom axis is now log(F1350), the conversion is linear: logQ = log10(F1350) - log_C_Q + log_4pi_dL2
        
        def f1350_to_logQ(f1350_val):
            """Convert F1350 to log Q using the fitted C_Q."""
            # Since x-axis is log scale, f1350_val is already in log space (matplotlib handles this)
            # But the function receives actual F1350 values, so we need log10
            f1350_val = np.asarray(f1350_val)
            # Clip to positive values for log
            f1350_val = np.maximum(f1350_val, 1e-20)
            if log_4pi_dL2_plot is not None:
                result = np.log10(f1350_val) - log_C_Q_median + log_4pi_dL2_plot
            else:
                result = np.log10(f1350_val) - log_C_Q_median
            return result
        
        def logQ_to_f1350(logQ_val):
            """Convert log Q to F1350 using the fitted C_Q."""
            # Handle array or scalar
            logQ_val = np.asarray(logQ_val)
            if log_4pi_dL2_plot is not None:
                result = 10**(logQ_val + log_C_Q_median - log_4pi_dL2_plot)
            else:
                result = 10**(logQ_val + log_C_Q_median)
            return result
        
        # Use the model logQ values for the top axis
        # Map model logQ values to their corresponding F1350 positions
        f1350_axis_min = f1350_model_sorted[0]
        f1350_axis_max = f1350_model_sorted[-1]
        
        # Create secondary axis for logQ
        # Since bottom axis is log(F1350), the top axis shows logQ in linear scale
        secax = ax.secondary_xaxis('top', functions=(f1350_to_logQ, logQ_to_f1350))
        secax.set_xlabel(r'$\log Q~\rm [s^{-1}]$', labelpad=10)
        
        # Set tick locations for logQ (54-56 range) at regular intervals
        # Use the x_min and x_max we already calculated
        logQ_ticks = np.arange(54.0, 56.5, 0.5)  # 54, 54.5, 55, 55.5, 56
        f1350_ticks = logQ_to_f1350(logQ_ticks)
        
        # Filter ticks to be within the plotted range
        valid_ticks = (f1350_ticks >= x_min) & (f1350_ticks <= x_max)
        
        if np.any(valid_ticks):
            # Set ticks at the F1350 positions, but label them with logQ values
            secax.set_xticks(f1350_ticks[valid_ticks])
            secax.set_xticklabels([f'{x:.1f}' for x in logQ_ticks[valid_ticks]], fontsize=12)
        else:
            # Fallback: use model grid points that are visible
            valid_mask = (f1350_model_sorted >= x_min) & (f1350_model_sorted <= x_max)
            if np.any(valid_mask):
                logQ_valid = logQ_values[sort_idx][valid_mask]
                f1350_valid = f1350_model_sorted[valid_mask]
                # Use every Nth point to avoid too many ticks
                step = max(1, len(f1350_valid) // 5)
                secax.set_xticks(f1350_valid[::step])
                secax.set_xticklabels([f'{x:.1f}' for x in logQ_valid[::step]], fontsize=12)
        
        # Make sure the secondary axis doesn't use log scale
        secax.set_xscale('linear')
        
        # Ensure ticks are visible on top axis with same style as primary axis
        secax.tick_params(axis='x', which='major', labelsize=12, top=True, labeltop=True,
                         length=9, width=2, direction='in')
        secax.tick_params(axis='x', which='minor', top=True, length=4, width=2, direction='in')
        
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)
        ax.minorticks_on()
        # Set primary axis tick params - explicitly disable top ticks (secondary axis handles those)
        ax.tick_params(axis='both', which='major', top=False, labeltop=False, right=True, 
                      length=9, width=2, direction='in')
        ax.tick_params(axis='both', which='minor', top=False, right=True, 
                      length=4, width=2, direction='in')
        
        ax_idx += 1
    
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()


def main(rm_id=None, data_file=None, model_file=None, output_dir='mcmc_fits', 
         plot_dir='mcmc_plots', fit_individual=False):
    """Main fitting routine."""
    # Use defaults from top of file if not provided
    if rm_id is None:
        rm_id = globals().get('rm_id', 'rm002')
    if data_file is None:
        data_file = globals().get('observed_data_file', f"observed_line_ratio_data/{rm_id}_line_ratios.dat")
    if model_file is None:
        model_file = globals().get('model_file', 'mcmc_data/line_ratios_k_grid_gamma-1.0_rref19.00.dat')
    
    print(f"Loading observed data for {rm_id}...")
    observed_data = load_observed_data(data_file)
    
    # Extract redshift and compute photon flux conversion
    redshift = observed_data.get('redshift')
    log_4pi_dL2 = None
    if redshift is not None:
        print(f"Redshift: z = {redshift:.6f}")
        log_4pi_dL2 = compute_photon_flux_conversion(redshift)
        print(f"log10(4π * d_L^2): {log_4pi_dL2:.2f} cm^2")
    else:
        print("Warning: Redshift not found in data file, cannot compute photon flux conversion")
    
    # Check what data we have
    available_ratios = [k for k, v in observed_data.items() if v is not None and k != 'redshift']
    print(f"Available ratios: {available_ratios}")
    
    if 'mg2_c4' not in available_ratios and 'si4_c4' not in available_ratios:
        print("Error: Need at least mg2_c4 or si4_c4 data for fitting")
        return
    
    # Load model grid for multiple gamma values
    gamma_values_orig = globals().get('gamma_values', np.arange(-1.5, 0.1, 0.1))
    model_file_pattern = globals().get('model_file_pattern', 'mcmc_data/line_ratios_k_grid_gamma-{gamma:.1f}_rref19.00.dat')
    
    print(f"\nLoading model grids for gamma values: {gamma_values_orig}")
    models, k_values, logQ_values, gamma_values_loaded = load_model_grid(gamma_values_orig, model_file_pattern)
    print(f"Loaded {len(gamma_values_loaded)} gamma values: {gamma_values_loaded}")
    print(f"Original model grid: {len(k_values)} k values, {len(logQ_values)} logQ values")
    print(f"k range: [{k_values.min():.2f}, {k_values.max():.2f}]")
    print(f"logQ range: [{logQ_values.min():.2f}, {logQ_values.max():.2f}]")
    print(f"gamma range: [{gamma_values_loaded.min():.2f}, {gamma_values_loaded.max():.2f}]")
    
    # Interpolate k and gamma grids to have more points for smoother MCMC
    print(f"\nInterpolating k and gamma grids...")
    models, k_values, gamma_values = interpolate_k_gamma_grid(models, k_values, logQ_values, gamma_values_loaded, 
                                                                 n_k_interp=100, n_gamma_interp=50)
    print(f"Interpolated model grid: {len(k_values)} k values, {len(gamma_values)} gamma values, {len(logQ_values)} logQ values")
    
    # Create output directories if they don't exist
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)
    
    # Initial parameter guess
    k_init = (k_values.min() + k_values.max()) / 2.0
    gamma_init = (gamma_values.min() + gamma_values.max()) / 2.0
    # Initial guess for log_C_Q: compute from observed data to ensure coverage
    # We want observed F1350 to map to model logQ range 54-56
    # logQ = log10(F1350) + log_4pi_dL2 - log_C_Q
    # So: log_C_Q = log10(F1350) + log_4pi_dL2 - logQ
    if log_4pi_dL2 is not None:
        # Get observed F1350 range from data
        obs_f1350_all = []
        for ratio_type in ['mg2_c4', 'si4_c4']:
            if observed_data.get(ratio_type) is not None:
                obs_f1350_all.extend(observed_data[ratio_type]['f1350'])
        if obs_f1350_all:
            obs_f1350_all = np.array(obs_f1350_all)
            log_F1350_min = np.log10(obs_f1350_all.min())
            log_F1350_max = np.log10(obs_f1350_all.max())
            log_F1350_mid = (log_F1350_min + log_F1350_max) / 2.0
            logQ_mid = (logQ_values.min() + logQ_values.max()) / 2.0
            # Estimate log_C_Q so middle of observed range maps to middle of logQ range
            log_C_Q_init = log_F1350_mid + log_4pi_dL2 - logQ_mid
            # Compute prior bounds to clip initial guess (matching prior calculation - hard boundaries)
            log_C_Q_max_init = log_F1350_min - logQ_values.min() + log_4pi_dL2
            log_C_Q_min_init = log_F1350_max - logQ_values.max() + log_4pi_dL2
            log_C_Q_init = np.clip(log_C_Q_init, log_C_Q_min_init, log_C_Q_max_init)
            print(f"  Observed F1350 range: {obs_f1350_all.min():.2e} to {obs_f1350_all.max():.2e}")
            print(f"  Estimated log_C_Q from data: {log_C_Q_init:.2f}")
            print(f"  Prior range for log_C_Q: [{log_C_Q_min_init:.2f}, {log_C_Q_max_init:.2f}]")
        else:
            log_C_Q_init = -14.0  # Default if no data
    else:
        log_C_Q_init = -14.0  # Default guess
    offset_init = 1.0  # Start with no offset (multiplicative: 1.0 means no change)
    
    print(f"\nInitial guess: k = {k_init:.3f}, gamma = {gamma_init:.2f}, log_C_Q = {log_C_Q_init:.2f}, offset = {offset_init:.3f}")
    
    # Store results
    params_dict = {}
    samples_dict = {}
    
    # Fit each ratio separately first (if requested)
    if fit_individual:
        for ratio_type in ['mg2_c4', 'si4_c4']:
            if observed_data[ratio_type] is None:
                continue
        
        print(f"\n{'='*60}")
        print(f"Fitting {ratio_type} separately...")
        print(f"{'='*60}")
        
        # Initial optimization
        print("Finding initial parameter estimates...")
        result = minimize(
            lambda p: -log_posterior_single(
                p, observed_data[ratio_type], ratio_type, models, k_values, logQ_values, gamma_values, log_4pi_dL2
            ),
            [k_init, gamma_init, log_C_Q_init, offset_init],
            method='Nelder-Mead',
            options={'maxiter': 1000}
        )
        
        if result.success:
            print(f"Optimization successful!")
            print(f"  k = {result.x[0]:.4f}")
            print(f"  gamma = {result.x[1]:.4f}")
            print(f"  log_C_Q = {result.x[2]:.4f}")
            print(f"  offset = {result.x[3]:.4f}")
            k_opt, gamma_opt, log_C_Q_opt, offset_opt = result.x
        else:
            print("Warning: Initial optimization did not converge, using default values")
            k_opt, gamma_opt, log_C_Q_opt, offset_opt = k_init, gamma_init, log_C_Q_init, offset_init
        
        # Run MCMC
        samples = run_mcmc(observed_data, ratio_type, models, k_values, logQ_values, gamma_values,
                          k_opt, gamma_opt, log_C_Q_opt, offset_opt, log_4pi_dL2=log_4pi_dL2,
                          nwalkers=32, nsteps=1000, burn_in=500)
        
        # Compute statistics
        k_median = np.median(samples[:, 0])
        k_std = np.std(samples[:, 0])
        gamma_median = np.median(samples[:, 1])
        gamma_std = np.std(samples[:, 1])
        log_C_Q_median = np.median(samples[:, 2])
        log_C_Q_std = np.std(samples[:, 2])
        offset_median = np.median(samples[:, 3])
        offset_std = np.std(samples[:, 3])
        
        params_dict[ratio_type] = {
            'k_median': k_median, 'k_std': k_std,
            'gamma_median': gamma_median, 'gamma_std': gamma_std,
            'log_C_Q_median': log_C_Q_median, 'log_C_Q_std': log_C_Q_std,
            'offset_median': offset_median, 'offset_std': offset_std,
            'log_4pi_dL2': log_4pi_dL2
        }
        samples_dict[ratio_type] = samples
        
        print(f"\nBest-fit parameters for {ratio_type}:")
        print(f"  k = {k_median:.4f} ± {k_std:.4f}")
        print(f"  gamma = {gamma_median:.4f} ± {gamma_std:.4f}")
        print(f"  log_C_Q = {log_C_Q_median:.4f} ± {log_C_Q_std:.4f}")
        print(f"  C_Q = {10**log_C_Q_median:.2e} erg cm^-2 s^-1 A^-1 per (photons/s/cm^2)")
        print(f"  offset = {offset_median:.4f} ± {offset_std:.4f}")
        
        # Save samples
        np.savetxt(f"{output_dir}/{rm_id}_{ratio_type}_mcmc_samples.txt", samples,
                   header="k gamma log_C_Q offset")
        
        # Create corner plot
        print("Creating corner plot...")
        # Determine offset label based on ratio type
        if ratio_type == 'mg2_c4':
            offset_label = r'$A(\mathrm{MgII})$'
        elif ratio_type == 'si4_c4':
            offset_label = r'$A(\mathrm{SiIV})$'
        else:
            offset_label = r'$A$'
        
        fig = corner.corner(samples, labels=[r'$k$', r'$\gamma$', r'$\log_{10} C_Q$', offset_label],
                           truths=[k_median, gamma_median, log_C_Q_median, offset_median],
                           show_titles=True, 
                           title_kwargs={"fontsize": 9}, 
                           label_kwargs={"fontsize": 10})
        # Make tick labels smaller and add padding between labels and tick numbers
        for ax in fig.get_axes():
            ax.tick_params(labelsize=8)
            # Add padding between axis labels and tick numbers
            ax.xaxis.labelpad = 8
            ax.yaxis.labelpad = 8
        plt.savefig(f"{plot_dir}/{rm_id}_{ratio_type}_corner.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # Now do joint fit
    if 'mg2_c4' in available_ratios and 'si4_c4' in available_ratios:
        print(f"\n{'='*60}")
        print("Fitting both ratios jointly...")
        print(f"{'='*60}")
        
        # Use average of individual fits as starting point (if available)
        if 'mg2_c4' in params_dict and 'si4_c4' in params_dict:
            k_init_joint = (params_dict['mg2_c4']['k_median'] + 
                          params_dict['si4_c4']['k_median']) / 2.0
            gamma_init_joint = (params_dict['mg2_c4'].get('gamma_median', gamma_init) + 
                              params_dict['si4_c4'].get('gamma_median', gamma_init)) / 2.0
            log_C_Q_init_joint = (params_dict['mg2_c4']['log_C_Q_median'] + 
                                 params_dict['si4_c4']['log_C_Q_median']) / 2.0
            offset_mg2_init = params_dict['mg2_c4'].get('offset_median', 1.0)
            offset_si4_init = params_dict['si4_c4'].get('offset_median', 1.0)
        else:
            k_init_joint = k_init
            gamma_init_joint = gamma_init
            log_C_Q_init_joint = log_C_Q_init
            offset_mg2_init = offset_init  # Already 1.0 for multiplicative
            offset_si4_init = offset_init
        
        # Initial optimization
        print("Finding initial parameter estimates...")
        result = minimize(
            lambda p: -log_posterior_joint(p, observed_data, models, k_values, logQ_values, gamma_values, log_4pi_dL2),
            [k_init_joint, gamma_init_joint, log_C_Q_init_joint, offset_mg2_init, offset_si4_init],
            method='Nelder-Mead',
            options={'maxiter': 1000}
        )
        
        if result.success:
            print(f"Optimization successful!")
            k_opt_joint, gamma_opt_joint, log_C_Q_opt_joint, offset_mg2_opt, offset_si4_opt = result.x
        else:
            k_opt_joint, gamma_opt_joint, log_C_Q_opt_joint = k_init_joint, gamma_init_joint, log_C_Q_init_joint
            offset_mg2_opt, offset_si4_opt = offset_mg2_init, offset_si4_init
        
        # Run MCMC
        samples_joint = run_mcmc(observed_data, 'joint', models, k_values, logQ_values, gamma_values,
                                k_opt_joint, gamma_opt_joint, log_C_Q_opt_joint, offset_mg2_opt, offset_si4_opt,
                                log_4pi_dL2=log_4pi_dL2, nwalkers=32, nsteps=1000, burn_in=500)
        
        # Compute statistics
        k_median_joint = np.median(samples_joint[:, 0])
        k_std_joint = np.std(samples_joint[:, 0])
        gamma_median_joint = np.median(samples_joint[:, 1])
        gamma_std_joint = np.std(samples_joint[:, 1])
        log_C_Q_median_joint = np.median(samples_joint[:, 2])
        log_C_Q_std_joint = np.std(samples_joint[:, 2])
        offset_mg2_median = np.median(samples_joint[:, 3])
        offset_mg2_std = np.std(samples_joint[:, 3])
        offset_si4_median = np.median(samples_joint[:, 4])
        offset_si4_std = np.std(samples_joint[:, 4])
        
        params_dict['joint'] = {
            'k_median': k_median_joint, 'k_std': k_std_joint,
            'gamma_median': gamma_median_joint, 'gamma_std': gamma_std_joint,
            'log_C_Q_median': log_C_Q_median_joint, 'log_C_Q_std': log_C_Q_std_joint,
            'offset_mg2_median': offset_mg2_median, 'offset_mg2_std': offset_mg2_std,
            'offset_si4_median': offset_si4_median, 'offset_si4_std': offset_si4_std,
            'log_4pi_dL2': log_4pi_dL2
        }
        samples_dict['joint'] = samples_joint
        
        print(f"\nBest-fit parameters (joint):")
        print(f"  k = {k_median_joint:.4f} ± {k_std_joint:.4f}")
        print(f"  gamma = {gamma_median_joint:.4f} ± {gamma_std_joint:.4f}")
        print(f"  log_C_Q = {log_C_Q_median_joint:.4f} ± {log_C_Q_std_joint:.4f}")
        print(f"  C_Q = {10**log_C_Q_median_joint:.2e} erg cm^-2 s^-1 A^-1 per (photons/s/cm^2)")
        print(f"  offset_mg2 = {offset_mg2_median:.4f} ± {offset_mg2_std:.4f}")
        print(f"  offset_si4 = {offset_si4_median:.4f} ± {offset_si4_std:.4f}")
        
        # Save samples
        np.savetxt(f"{output_dir}/{rm_id}_joint_mcmc_samples.txt", samples_joint,
                   header="k gamma log_C_Q offset_mg2 offset_si4")
        
        # Create corner plot
        print("Creating corner plot...")
        fig = corner.corner(samples_joint, 
                           labels=[r'$k$', r'$\gamma$', r'$\log_{10} C_Q$', 
                                  r'$A(\mathrm{MgII})$', r'$A(\mathrm{SiIV})$'],
                           truths=[k_median_joint, gamma_median_joint, log_C_Q_median_joint, 
                                  offset_mg2_median, offset_si4_median],
                           show_titles=True, 
                           title_kwargs={"fontsize": 9},
                           label_kwargs={"fontsize": 10})
        # Make tick labels smaller and add padding between labels and tick numbers
        for ax in fig.get_axes():
            ax.tick_params(labelsize=8)
            # Add padding between axis labels and tick numbers
            ax.xaxis.labelpad = 8
            ax.yaxis.labelpad = 8
        plt.savefig(f"{plot_dir}/{rm_id}_joint_corner.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    # Create fit plots
    print("\nCreating fit plots...")
    
    # Plot individual fits (if available)
    if fit_individual:
        for ratio_type in ['mg2_c4', 'si4_c4']:
            if ratio_type in params_dict:
                plot_fit(observed_data, models, k_values, logQ_values, gamma_values, params_dict,
                        ratio_types=[ratio_type],
                        filename=f"{plot_dir}/{rm_id}_{ratio_type}_fit.png",
                        rm_id=rm_id)
    
    # Plot joint fit (use joint parameters for both ratios)
    if 'joint' in params_dict:
        plot_fit(observed_data, models, k_values, logQ_values, gamma_values, params_dict,
                ratio_types=['mg2_c4', 'si4_c4'],
                use_joint_params=True,
                filename=f"{plot_dir}/{rm_id}_joint_fit.png",
                rm_id=rm_id)
    
    # Save best-fit parameters
    with open(f"{output_dir}/{rm_id}_bestfit.txt", 'w') as f:
        f.write(f"# Best-fit parameters for {rm_id}\n\n")
        for fit_type, params in params_dict.items():
            f.write(f"# {fit_type.upper()} FIT\n")
            f.write(f"# k (metallicity gradient)\n")
            f.write(f"k_{fit_type} = {params['k_median']:.6f} ± {params['k_std']:.6f}\n")
            f.write(f"# gamma (power-law index)\n")
            f.write(f"gamma_{fit_type} = {params.get('gamma_median', -1.0):.6f} ± {params.get('gamma_std', 0.0):.6f}\n")
            f.write(f"# log10(C_Q) where F1350 = C_Q * photon_flux\n")
            f.write(f"log_C_Q_{fit_type} = {params['log_C_Q_median']:.6f} ± {params['log_C_Q_std']:.6f}\n")
            f.write(f"C_Q_{fit_type} = {10**params['log_C_Q_median']:.6e} erg cm^-2 s^-1 A^-1 per (photons/s/cm^2)\n")
            if fit_type == 'joint':
                f.write(f"# offset (multiplicative offset between observed and model ratios)\n")
                f.write(f"offset_mg2_{fit_type} = {params['offset_mg2_median']:.6f} ± {params['offset_mg2_std']:.6f}\n")
                f.write(f"offset_si4_{fit_type} = {params['offset_si4_median']:.6f} ± {params['offset_si4_std']:.6f}\n")
            else:
                f.write(f"# offset (multiplicative offset between observed and model ratios)\n")
                f.write(f"offset_{fit_type} = {params['offset_median']:.6f} ± {params['offset_std']:.6f}\n")
            f.write("\n")
    
    print(f"\nBest-fit parameters saved to {output_dir}/{rm_id}_bestfit.txt")
    print("\nDone!")


def fit_single_object_wrapper(args):
    """
    Wrapper function for parallel processing of single object fits.
    
    Parameters:
    -----------
    args : tuple
        (rm_id, data_file, model_file, output_dir, plot_dir, fit_individual)
    
    Returns:
    --------
    result : dict
        {'rm_id': rm_id, 'success': bool, 'error': str or None}
    """
    rm_id, data_file, model_file, output_dir, plot_dir, fit_individual = args
    try:
        main(rm_id=rm_id, data_file=data_file, model_file=model_file,
             output_dir=output_dir, plot_dir=plot_dir, 
             fit_individual=fit_individual)
        return {'rm_id': rm_id, 'success': True, 'error': None}
    except Exception as e:
        import traceback
        error_msg = f"{e}\n{traceback.format_exc()}"
        return {'rm_id': rm_id, 'success': False, 'error': error_msg}


def fit_all_objects(data_dir='observed_line_ratio_data', model_file=None, 
                    output_dir='mcmc_fits', plot_dir='mcmc_plots', 
                    fit_individual=False, n_cores=None):
    """
    Fit all objects in the observed_line_ratio_data directory.
    
    Parameters:
    -----------
    data_dir : str
        Directory containing observed line ratio data files
    model_file : str
        Path to model grid file (uses default if None)
    output_dir : str
        Directory for MCMC fit results
    plot_dir : str
        Directory for plots
    fit_individual : bool
        Whether to also fit individual ratios separately
    n_cores : int or None
        Number of CPU cores to use for parallel processing.
        If None, uses all available cores.
    """
    import glob
    from multiprocessing import Pool, cpu_count
    
    # Find all data files
    pattern = os.path.join(data_dir, 'rm*_line_ratios.dat')
    data_files = sorted(glob.glob(pattern))
    
    if len(data_files) == 0:
        print(f"No data files found in {data_dir}")
        return
    
    print(f"Found {len(data_files)} data files to fit")
    
    # Extract rm_id from each file and prepare arguments
    fit_args = []
    for data_file in data_files:
        basename = os.path.basename(data_file)
        match = re.match(r'(rm\d+)_line_ratios\.dat', basename)
        if match:
            rm_id = match.group(1)
            fit_args.append((rm_id, data_file, model_file, output_dir, 
                            plot_dir, fit_individual))
        else:
            print(f"Warning: Could not extract rm_id from {basename}, skipping")
    
    if len(fit_args) == 0:
        print("No valid data files to fit")
        return
    
    # Determine number of cores
    if n_cores is None:
        n_cores = cpu_count()
    n_cores = min(n_cores, len(fit_args), cpu_count())  # Don't use more cores than jobs
    
    print(f"Using {n_cores} CPU cores for parallel processing")
    print(f"Fitting {len(fit_args)} objects...")
    
    # Run fits in parallel
    if n_cores > 1:
        with Pool(processes=n_cores) as pool:
            results = pool.map(fit_single_object_wrapper, fit_args)
    else:
        # Sequential processing if n_cores == 1
        results = [fit_single_object_wrapper(args) for args in fit_args]
    
    # Report results
    successful = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]
    
    print(f"\n{'='*80}")
    print(f"Batch fitting complete!")
    print(f"  Successful: {len(successful)}/{len(results)}")
    if len(failed) > 0:
        print(f"  Failed: {len(failed)}")
        for r in failed:
            print(f"    {r['rm_id']}: {r['error'].split(chr(10))[0]}")
    print(f"{'='*80}")


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Fit line ratios using MCMC')
    parser.add_argument('--batch', action='store_true',
                       help='Fit all objects in observed_line_ratio_data directory')
    parser.add_argument('--ncores', type=int, default=None,
                       help='Number of CPU cores for parallel processing (default: all available)')
    parser.add_argument('--fit-individual', action='store_true',
                       help='Also fit individual ratios separately (in addition to joint fit)')
    
    args = parser.parse_args()
    
    if args.batch:
        # Batch fit all objects
        fit_all_objects(fit_individual=args.fit_individual, n_cores=args.ncores)
    else:
        # Single object fit (default)
        main(fit_individual=args.fit_individual)
