"""
Correction architectures for QCardCorr.

Each function combines:
- a classical baseline prediction (base)
- a quantum correction term (corr)

Architectures follow the definitions introduced in:
Winker et al. (2025), QCardEst / QCardCorr
"""

import numpy as np


# -------------------------
# Linear corrections
# -------------------------

def linear_add(base, corr):
    """
    Additive linear correction:
    y_hat = y_base + g_theta(x)
    """
    return base + corr


def linear_mul(base, corr):
    """
    Multiplicative linear correction:
    y_hat = y_base * (1 + g_theta(x))
    """
    return base * (1.0 + corr)


# -------------------------
# Rational corrections
# -------------------------

def rational_add(base, corr, eps=1e-6):
    """
    Additive rational correction.
    The denominator stabilizes large corrections.
    """
    return base + corr / (1.0 + np.abs(corr) + eps)


def rational_mul(base, corr, eps=1e-6):
    """
    Multiplicative rational correction.
    """
    return base * (1.0 + corr / (1.0 + np.abs(corr) + eps))


# -------------------------
# RationalLog corrections
# -------------------------

def rationallog_add(base, corr, eps=1e-6):
    """
    Additive rational-log correction.
    Log compression reduces sensitivity to large outputs.
    """
    return base + np.log1p(np.abs(corr) + eps) * np.sign(corr)


def rationallog_mul(base, corr, eps=1e-6):
    """
    Multiplicative rational-log correction.
    """
    return base * (1.0 + np.log1p(np.abs(corr) + eps) * np.sign(corr))


# -------------------------
# PlaceValue± corrections
# -------------------------

def placevalue_add(base, corr):
    """
    Additive PlaceValue± correction.
    Hyperbolic tangent bounds the correction.
    """
    return base + np.tanh(corr)


def placevalue_mul(base, corr):
    """
    Multiplicative PlaceValue± correction.
    """
    return base * (1.0 + np.tanh(corr))


# -------------------------
# Registry of architectures
# -------------------------

def get_architecture_fns():
    """
    Returns a dictionary mapping architecture names
    to their corresponding correction functions.
    """
    return {
        "linear_add": linear_add,
        "linear_mul": linear_mul,
        "rational_add": rational_add,
        "rational_mul": rational_mul,
        "rationallog_add": rationallog_add,
        "rationallog_mul": rationallog_mul,
        "placevalue+_add": placevalue_add,
        "placevalue+_mul": placevalue_mul,
    }
