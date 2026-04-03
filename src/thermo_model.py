"""
Thermodynamic equilibrium model of synthetic phosphorylation circuits.

Faithful reproduction of the biophysical model from:
  Yang et al., "Engineering synthetic phosphorylation signaling networks in human cells"
  Science (2025) 387:74-81
  Code: https://github.com/Emergent-Behaviors-in-Biology/syn-phospho-circuits

The model computes STEADY-STATE phosphorylation levels (not dynamics).
Each phosphorylation cycle is solved as a polynomial root-finding problem
based on thermodynamic binding equilibria and enzymatic activity.

Key variables:
  - WT: Writer (kinase) total concentration (MOCU)
  - ET: Eraser (phosphatase) total concentration (MOCU)
  - ST: Substrate total concentration (MOCU)
  - vbgp: Background phosphorylation rate (dimensionless)
  - vWSp: Writer-substrate phosphorylation rate (dimensionless)
  - alphaWS: Writer-substrate dissociation constant (MOCU)
  - vESu: Eraser-substrate dephosphorylation rate (dimensionless)
  - alphaES: Eraser-substrate dissociation constant (MOCU)

MOCU = Molecules of Equivalent Calibrated Units (fluorescence-calibrated).
"""

import numpy as np
from dataclasses import dataclass


# ============================================================
# Fitted parameters from the paper (log10 scale)
# Source: data/220520_pushpull/results/model_params.csv
# ============================================================

FITTED_PARAMS_PUSHPULL = {
    "phospho_sigma": 1.4218,
    "sub_bg_phospho_rate": -2.7830,       # log10(vbgp)
    "kinase_dead": -5.5927,               # log10(vWSp) for dead kinase
    "kinase_wt": 0.4630,                  # log10(vWSp) for WT kinase
    "kinase_non-binding": 5.3498,         # log10(alphaWS) non-binding
    "L+A": 0.2320,                        # log10(alphaWS) L+A zipper
    "E+A": 3.1169,                        # log10(alphaWS) E+A zipper
    "E+E": 4.0456,                        # log10(alphaWS) E+E zipper
    "375": -1.0589,                       # log10(vWSp) for variant 375
    "419": -0.3835,                       # log10(vWSp) for variant 419
    "pptase_dead": -2.5523,               # log10(vESu) dead phosphatase
    "pptase_wt": 0.9058,                  # log10(vESu) WT phosphatase
    "pptase_non-binding": 5.6015,         # log10(alphaES) non-binding
    "pptase_weak": -0.3079,               # log10(vESu) weak phosphatase
}

# Two-layer model parameters
# Source: data/221123_secondlayer/results/model_params.csv
FITTED_PARAMS_TWOLAYER = {
    "phospho_sigma": 1.3551,
    "kinase2_phospho_sigma": 1.5876,
    "kin2_bg_phospho_rate": -2.3295,      # log10(vbgp) for kinase2 layer
    "sub2_bg_phospho_rate": -3.1498,      # log10(vbgp) for substrate2 layer
}


def _positive_real_root(coeffs: np.ndarray) -> float:
    """Find the smallest positive real root of a polynomial."""
    roots = np.roots(coeffs)
    # Select roots with minimal imaginary component
    real_mask = np.abs(roots.imag) < 1e-8
    positive_mask = roots.real > 0
    valid = roots[real_mask & positive_mask].real
    if len(valid) == 0:
        # Fallback: pick root closest to real positive axis
        candidates = roots[roots.real > 0]
        if len(candidates) == 0:
            return 0.0
        return candidates[np.argmin(np.abs(candidates.imag))].real
    return float(np.min(valid))


# ============================================================
# Model 1: Substrate Only (background phosphorylation)
# ============================================================

def predict_substrate_only(ST: np.ndarray, vbgp: float) -> np.ndarray:
    """
    Phosphorylation from background rate only (no kinase).

    SpT = ST * vbgp / (vbgp + 1)
    """
    ST = np.asarray(ST, dtype=float)
    return ST * vbgp / (vbgp + 1.0)


# ============================================================
# Model 2: Push (kinase only, no phosphatase)
# ============================================================

def predict_push(
    WT: np.ndarray,
    ST: np.ndarray,
    vbgp: float,
    vWSp: float,
    alphaWS: float,
) -> np.ndarray:
    """
    Push model: kinase phosphorylates substrate, background dephosphorylation.

    Solves for free substrate (Sf) via quadratic:
      Sf^2 + (1 + (WT - ST)/alphaWS) * Sf - ST/alphaWS = 0

    Then computes writer participation and phosphorylation fraction.
    """
    WT = np.asarray(WT, dtype=float)
    ST = np.asarray(ST, dtype=float)
    SpT = np.zeros_like(ST)

    for i in range(len(ST)):
        if ST[i] <= 0:
            continue
        # Quadratic for Sf/alphaWS
        a2 = 1.0
        a1 = 1.0 + (WT[i] - ST[i]) / alphaWS
        a0 = -ST[i] / alphaWS
        coeffs = [a2, a1, a0]
        x = _positive_real_root(coeffs)
        Spf = x * alphaWS  # Free substrate conc

        # Writer free fraction
        Wf = WT[i] / (1.0 + Spf / alphaWS)
        # Writer participation in phosphorylation
        pWSu = (Wf / alphaWS) / (1.0 + Wf / alphaWS)

        # Steady-state phosphorylation
        SpT[i] = ST[i] * (vWSp * pWSu + vbgp) / (vWSp * pWSu + vbgp + 1.0)

    return SpT


# ============================================================
# Model 3: Push-Pull (kinase + phosphatase)
# ============================================================

def predict_pushpull(
    WT: np.ndarray,
    ET: np.ndarray,
    ST: np.ndarray,
    vbgp: float,
    vWSp: float,
    alphaWS: float,
    vESu: float,
    alphaES: float,
) -> np.ndarray:
    """
    Push-pull model: kinase (writer) + phosphatase (eraser) on substrate.

    Solves cubic for free substrate, then computes phosphorylation.
    """
    WT = np.asarray(WT, dtype=float)
    ET = np.asarray(ET, dtype=float)
    ST = np.asarray(ST, dtype=float)
    SpT = np.zeros_like(ST)

    for i in range(len(ST)):
        if ST[i] <= 0:
            continue

        sqrtAlpha = np.sqrt(alphaWS * alphaES)

        # Cubic polynomial coefficients
        a3 = 1.0
        a2 = (alphaWS + alphaES + WT[i] + ET[i] - ST[i]) / sqrtAlpha
        a1 = 1.0 + (WT[i] - ST[i]) / alphaWS + (ET[i] - ST[i]) / alphaES
        a0 = -ST[i] / sqrtAlpha

        coeffs = [a3, a2, a1, a0]
        x = _positive_real_root(coeffs)
        Sf = x * sqrtAlpha

        # Writer and eraser free fractions
        Wf = WT[i] / (1.0 + Sf / alphaWS)
        Ef = ET[i] / (1.0 + Sf / alphaES)

        # Participation fractions
        pWSu = (Wf / alphaWS) / (1.0 + Wf / alphaWS + Ef / alphaES)
        pESu = (Ef / alphaES) / (1.0 + Wf / alphaWS + Ef / alphaES)

        # Steady-state phosphorylation
        num = vWSp * pWSu + vbgp
        den = vWSp * pWSu + vbgp + vESu * pESu + 1.0
        SpT[i] = ST[i] * num / den

    return SpT


# ============================================================
# Model 4: Two-layer cascade
# ============================================================

def predict_twolayer(
    WT: np.ndarray,      # Layer 1 writer (kinase)
    ET: np.ndarray,      # Layer 1 eraser (phosphatase)
    K2T: np.ndarray,     # Layer 2 kinase (= phospho substrate from layer 1)
    S2T: np.ndarray,     # Layer 2 substrate
    vbgp1: float,        # Background phospho rate layer 1
    vWSp: float,         # Writer activity
    alphaWS: float,      # Writer-substrate affinity
    vESu: float,         # Eraser activity
    alphaES: float,      # Eraser-substrate affinity
    vK2Sp: float,        # Kinase2 activity
    alphaK2S: float,     # Kinase2-substrate2 affinity
    vbgp2: float = 0.001,  # Background phospho rate layer 2
) -> tuple[np.ndarray, np.ndarray]:
    """
    Two-layer cascade: Writer/Eraser on substrate1 (kinase2),
    then phospho-kinase2 phosphorylates substrate2.

    Returns (S1pT, S2pT) = phosphorylated levels of layer1 and layer2.
    """
    WT = np.asarray(WT, dtype=float)
    ET = np.asarray(ET, dtype=float)
    K2T = np.asarray(K2T, dtype=float)
    S2T = np.asarray(S2T, dtype=float)

    S1pT = np.zeros_like(WT)
    S2pT = np.zeros_like(S2T)

    for i in range(len(WT)):
        if K2T[i] <= 0 or S2T[i] <= 0:
            continue

        # Layer 1: Push-pull on kinase2
        s1p = predict_pushpull(
            WT[i:i+1], ET[i:i+1], K2T[i:i+1],
            vbgp1, vWSp, alphaWS, vESu, alphaES,
        )[0]
        S1pT[i] = s1p

        # Layer 2: Push using phospho-kinase2
        s2p = predict_push(
            np.array([s1p]), S2T[i:i+1],
            vbgp2, vK2Sp, alphaK2S,
        )[0]
        S2pT[i] = s2p

    return S1pT, S2pT


# ============================================================
# Convenience: dose-response curves
# ============================================================

@dataclass
class PushPullParams:
    """Parameters for a push-pull phosphorylation cycle."""
    vbgp: float = 10**(-2.783)   # Background phospho rate
    vWSp: float = 10**(0.463)    # Kinase WT activity
    alphaWS: float = 10**(0.232) # Kinase-substrate Kd (L+A zipper)
    vESu: float = 10**(0.906)    # Phosphatase WT activity
    alphaES: float = 10**(0.232) # Phosphatase-substrate Kd (L+A zipper)


def dose_response_kinase(
    kinase_range: np.ndarray | None = None,
    ET: float = 1000.0,
    ST: float = 1000.0,
    params: PushPullParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute phosphorylation fraction vs kinase concentration."""
    if params is None:
        params = PushPullParams()
    if kinase_range is None:
        kinase_range = np.logspace(0, 5, 200)

    ET_arr = np.full_like(kinase_range, ET)
    ST_arr = np.full_like(kinase_range, ST)

    SpT = predict_pushpull(
        kinase_range, ET_arr, ST_arr,
        params.vbgp, params.vWSp, params.alphaWS,
        params.vESu, params.alphaES,
    )
    fraction = SpT / ST
    return kinase_range, fraction


def dose_response_substrate(
    substrate_range: np.ndarray | None = None,
    WT: float = 1000.0,
    ET: float = 1000.0,
    params: PushPullParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute phosphorylation fraction vs substrate concentration."""
    if params is None:
        params = PushPullParams()
    if substrate_range is None:
        substrate_range = np.logspace(0, 5, 200)

    WT_arr = np.full_like(substrate_range, WT)
    ET_arr = np.full_like(substrate_range, ET)

    SpT = predict_pushpull(
        WT_arr, ET_arr, substrate_range,
        params.vbgp, params.vWSp, params.alphaWS,
        params.vESu, params.alphaES,
    )
    fraction = SpT / substrate_range
    return substrate_range, fraction


def kinase_phosphatase_ratio_response(
    ratio_range: np.ndarray | None = None,
    ET: float = 1000.0,
    ST: float = 1000.0,
    params: PushPullParams | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute phosphorylation fraction vs kinase/phosphatase ratio."""
    if params is None:
        params = PushPullParams()
    if ratio_range is None:
        ratio_range = np.logspace(-2, 2, 200)

    WT_arr = ratio_range * ET
    ET_arr = np.full_like(ratio_range, ET)
    ST_arr = np.full_like(ratio_range, ST)

    SpT = predict_pushpull(
        WT_arr, ET_arr, ST_arr,
        params.vbgp, params.vWSp, params.alphaWS,
        params.vESu, params.alphaES,
    )
    fraction = SpT / ST
    return ratio_range, fraction


def compare_kinase_variants(
    kinase_range: np.ndarray | None = None,
    ET: float = 1000.0,
    ST: float = 1000.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compare push-pull response for different kinase variants."""
    if kinase_range is None:
        kinase_range = np.logspace(0, 5, 200)

    base = PushPullParams()
    variants = {
        "WT kinase": PushPullParams(
            vWSp=10**(0.463), alphaWS=10**(0.232),
            vESu=base.vESu, alphaES=base.alphaES, vbgp=base.vbgp,
        ),
        "Variant 375": PushPullParams(
            vWSp=10**(-1.059), alphaWS=10**(0.232),
            vESu=base.vESu, alphaES=base.alphaES, vbgp=base.vbgp,
        ),
        "Variant 419": PushPullParams(
            vWSp=10**(-0.383), alphaWS=10**(0.232),
            vESu=base.vESu, alphaES=base.alphaES, vbgp=base.vbgp,
        ),
        "Dead kinase": PushPullParams(
            vWSp=10**(-5.593), alphaWS=10**(0.232),
            vESu=base.vESu, alphaES=base.alphaES, vbgp=base.vbgp,
        ),
        "Non-binding kinase": PushPullParams(
            vWSp=10**(0.463), alphaWS=10**(5.350),
            vESu=base.vESu, alphaES=base.alphaES, vbgp=base.vbgp,
        ),
    }

    results = {}
    for name, p in variants.items():
        _, frac = dose_response_kinase(kinase_range, ET, ST, p)
        results[name] = (kinase_range, frac)

    return results


def compare_phosphatase_variants(
    kinase_range: np.ndarray | None = None,
    ET: float = 1000.0,
    ST: float = 1000.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compare push-pull response for different phosphatase variants."""
    if kinase_range is None:
        kinase_range = np.logspace(0, 5, 200)

    base = PushPullParams()
    variants = {
        "WT phosphatase": PushPullParams(
            vESu=10**(0.906), alphaES=10**(0.232),
            vWSp=base.vWSp, alphaWS=base.alphaWS, vbgp=base.vbgp,
        ),
        "Weak phosphatase": PushPullParams(
            vESu=10**(-0.308), alphaES=10**(0.232),
            vWSp=base.vWSp, alphaWS=base.alphaWS, vbgp=base.vbgp,
        ),
        "Dead phosphatase": PushPullParams(
            vESu=10**(-2.552), alphaES=10**(0.232),
            vWSp=base.vWSp, alphaWS=base.alphaWS, vbgp=base.vbgp,
        ),
        "Non-binding phosphatase": PushPullParams(
            vESu=10**(0.906), alphaES=10**(5.602),
            vWSp=base.vWSp, alphaWS=base.alphaWS, vbgp=base.vbgp,
        ),
    }

    results = {}
    for name, p in variants.items():
        _, frac = dose_response_kinase(kinase_range, ET, ST, p)
        results[name] = (kinase_range, frac)

    return results


def compare_zipper_affinities(
    kinase_range: np.ndarray | None = None,
    ET: float = 1000.0,
    ST: float = 1000.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Compare push-pull response for different leucine zipper affinities."""
    if kinase_range is None:
        kinase_range = np.logspace(0, 5, 200)

    base = PushPullParams()
    zippers = {
        "L+A (strong, Kd~1.7)": PushPullParams(
            alphaWS=10**(0.232), alphaES=10**(0.232),
            vWSp=base.vWSp, vESu=base.vESu, vbgp=base.vbgp,
        ),
        "E+A (medium, Kd~1308)": PushPullParams(
            alphaWS=10**(3.117), alphaES=10**(3.117),
            vWSp=base.vWSp, vESu=base.vESu, vbgp=base.vbgp,
        ),
        "E+E (weak, Kd~11107)": PushPullParams(
            alphaWS=10**(4.046), alphaES=10**(4.046),
            vWSp=base.vWSp, vESu=base.vESu, vbgp=base.vbgp,
        ),
        "Non-binding (Kd~2e5)": PushPullParams(
            alphaWS=10**(5.350), alphaES=10**(5.602),
            vWSp=base.vWSp, vESu=base.vESu, vbgp=base.vbgp,
        ),
    }

    results = {}
    for name, p in zippers.items():
        _, frac = dose_response_kinase(kinase_range, ET, ST, p)
        results[name] = (kinase_range, frac)

    return results
