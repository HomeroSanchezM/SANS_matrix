"""Fitness functions vendored from OptiSANS v0.4 ``src/fitness_evaluation.py``.

Copied on 2026-12-07 so that SANS_matrix computes ratio / product_areas with
the exact same code as OptiSANS. Only the reusable functions are kept (no CLI,
no directory discovery): ``parse_sans_file`` through ``scaling_and_compare``
are byte-identical to OptiSANS v0.4, plus one matrix-oriented helper
:func:`compute_curve_metrics` that returns ``(product_areas, ratio)`` the way
the binary HDF5 matrix stores them (gamma is applied later by
``read_matrix.py`` as ``fitness = product_areas * ratio ** gamma``).
"""

import logging
import os
import re
from typing import List, Tuple

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import griddata
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)


def parse_sans_file(filepath):
    q_values, I_values = [], []
    with open(filepath, "r") as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    q_values.append(float(parts[0]))
                    I_values.append(float(parts[1]))
                except ValueError:
                    continue
    q, I = np.array(q_values), np.array(I_values)
    if len(q) == 0:
        raise ValueError(f"No valid data points in file: {filepath}")

    return q, I


def truncate_to_q_max(q, I, q_max):
    """
    Truncate arrays to keep only values where q <= q_max.

    Args:
        q (np.array): q values
        I (np.array): I values
        q_max (float): Maximum q value

    Returns:
        tuple: (q_truncated, I_truncated)
    """
    mask = q <= q_max
    return q[mask], I[mask]


def regrid_curve(q_source, I_source, q_target):
    """
    Interpolate a curve onto a target q grid.

    Args:
        q_source (np.array): Original q values
        I_source (np.array): Original I values
        q_target (np.array): Target q values

    Returns:
        np.array: Interpolated I values
    """
    # Use cubic interpolation to regrid
    I_regridded = griddata(q_source, I_source, q_target, method="cubic")

    # Fallback to linear interpolation for NaN values
    if np.any(np.isnan(I_regridded)):
        # Fall back to linear interpolation for NaN values
        I_linear = griddata(q_source, I_source, q_target, method="linear")
        I_regridded = np.where(np.isnan(I_regridded), I_linear, I_regridded)

    return I_regridded


def scale_curves(q, I_reference, I_to_scale):
    """
    Scale I_to_scale to match I_reference using linear model: I_scaled = a * I_to_scale + b.

    Args:
        q (np.array): q values (same for both curves)
        I_reference (np.array): Reference intensity
        I_to_scale (np.array): Intensity to scale

    Returns:
        tuple: (I_scaled, a, b, chi2)
    """

    def linear_model(I, a, b):
        return a * I + b

    try:
        params, _ = curve_fit(linear_model, I_to_scale, I_reference)
        a, b = params
        I_scaled = a * I_to_scale + b

        # Calculate chi^2 (area difference metric)
        chi2 = np.sum((I_reference - I_scaled) ** 2)

        return I_scaled, a, b, chi2

    except Exception as e:
        logger.warning(f"Scaling failed: {e}")
        return I_to_scale, 1.0, 0.0, np.inf


def calculate_area_difference(q, I1, I2):
    """
    Compute the area between two curves using Simpson integration.
    """
    return simpson(np.abs(I1 - I2), x=q)


# ============================================================================
#                     RATIO CHECK
# ============================================================================

def extract_d2o_from_filename(filename):
    """
    Extract the D2O percentage from a curve filename.

    Expected filename pattern: genXX_chrXXX_d2oYY_deutAAZZ.dat (or .out)
    Example: gen01_chr003_d2o42_deutAA05.dat -> returns 42

    Args:
        filename (str): Basename or full path of the curve file

    Returns:
        int or None: D2O percentage, or None if not found in filename
    """
    basename = os.path.basename(filename)
    match = re.search(r"_d2o(\d+)", basename)
    return int(match.group(1)) if match else None


def compute_incoherent_background(d2o_percent):
    """
    Compute the incoherent scattering background for a given D2O percentage.

    Formula: background = -0.0117 * d2o_percent + 1.25

    Args:
        d2o_percent (int or float): D2O percentage (0-100)

    Returns:
        float: Background value
    """
    return -0.0117 * d2o_percent + 1.25


def ratio_check(I, d2o_percent, ratio_threshold=0.01):
    """
    Check if a curve is valid based on the Imax / background ratio.

    A curve is accepted if:
        ratio = Imax / background > threshold
    where:
        Imax       = maximum value of I (not necessarily I[0])
        background = -0.0117 * d2o_percent + 1.25

    Args:
        I (np.array): Simulated intensity array
        d2o_percent (int or float): D2O percentage extracted from the filename
        threshold (float): Minimum ratio to accept the curve (default: 0.01)

    Returns:
        bool: True if the curve passes the ratio check, False otherwise
    """
    background = compute_incoherent_background(d2o_percent)
    if background <= 0:
        logger.warning(
            f"Non-positive background ({background:.4f}) for D2O={d2o_percent}%; curve rejected"
        )
        return 0.0
    if np.max(I) < ratio_threshold:  # discard courves with Imax<0.01
        logger.debug(f"Imax too low (Imax={np.max(I):.4e}); curve rejected")
        return 0.0
    ratio = np.max(I) / background
    logger.debug(
        f"Ratio check: Imax={np.max(I):.4e}, background={background:.4f}, ratio={ratio:.4f}"
    )
    return ratio


# ============================================================================
#  SCALING AND FITNESS
# ============================================================================

def scaling_and_compare(q, I, references, q_max, ratio, gamma=2):
    """
    Compute fitness as the product of area differences against all references,
    multiplied by ratio^gamma.

    Args:
        q:          q values of the simulated curve
        I:          Intensity of the simulated curve
        references: List of (q_ref, I_ref) tuples for each reference curve
        q_max:      Truncation limit
        ratio:      Imax / background ratio for the simulated curve
        gamma:      Exponent applied to ratio (default: 2).
                    0 = no ratio weighting, 1 = linear, 2 = quadratic.

    Returns:
        float: product(area_i) * ratio^gamma
    """
    q_trunc, I_trunc = truncate_to_q_max(q, I, q_max)

    fitness_product = 1.0
    for q_ref, I_ref in references:
        q_ref_trunc, I_ref_trunc = truncate_to_q_max(q_ref, I_ref, q_max)
        I_ref_regrid = regrid_curve(q_ref_trunc, I_ref_trunc, q_trunc)
        I_scaled, _, _, _ = scale_curves(q_trunc, I_ref_regrid, I_trunc)
        area = calculate_area_difference(q_trunc, I_scaled, I_ref_regrid)
        fitness_product *= area

    return fitness_product * (ratio**gamma)


def fitness(q, I, references, q_max, file_path, ratio_threshold=0.01, gamma=2):
    """
    Compute raw fitness score for a single curve against all references.

    Args:
        q, I:            Simulated curve data
        references:      List of (q_ref, I_ref) tuples
        q_max:           q truncation limit
        file_path:       Used to extract D2O percentage for ratio check
        ratio_threshold: Minimum ratio to accept a curve
        gamma:           Exponent applied to ratio in fitness formula

    Returns:
        (float, float): (fitness_score, ratio)
    """
    d2o_percent = extract_d2o_from_filename(file_path)

    if d2o_percent is None:
        logger.debug(
            f"Could not extract D2O from '{os.path.basename(file_path)}'; ratio check skipped"
        )
        ratio = 0.0
    else:
        ratio = ratio_check(I, d2o_percent, ratio_threshold)
        if ratio < ratio_threshold:
            logger.debug(
                f"Ratio check failed for '{os.path.basename(file_path)}': ratio={ratio:.4f}"
            )
            return 0.0, ratio

    return scaling_and_compare(q, I, references, q_max, ratio, gamma=gamma), ratio


# ============================================================================
#  MATRIX-ORIENTED HELPER (SANS_matrix)
# ============================================================================

def compute_curve_metrics(
    q: np.ndarray,
    I: np.ndarray,
    d2o_percent: float,
    references: List[Tuple[np.ndarray, np.ndarray]],
    q_max: float,
    ratio_threshold: float = 0.01,
) -> Tuple[float, float]:
    """Return ``(product_areas, ratio)`` for one simulated curve.

    Built from the OptiSANS primitives above: ``ratio`` comes from
    :func:`ratio_check` on the full curve (as in OptiSANS ``fitness``), and
    ``product_areas`` is :func:`scaling_and_compare` with ``gamma=0`` so the
    ratio is stored separately in the matrix, exactly as before (gamma is
    applied later by ``read_matrix.py``). If the ratio check fails,
    ``(0.0, ratio)`` is returned, as in OptiSANS.
    """
    ratio = ratio_check(I, d2o_percent, ratio_threshold)
    if ratio < ratio_threshold:
        return 0.0, float(ratio)
    product_areas = scaling_and_compare(q, I, references, q_max, ratio, gamma=0.0)
    return float(product_areas), float(ratio)
