"""Pointwise nonlinear coefficients."""

import numpy as np


# forcing

def insolation(x, p, t=0.0):
    """S(t,x) = S0 - S1 x cos(omega t) - S2 x^2."""
    s = p.S0 - p.S2 * x**2
    if p.S1 != 0.0:
        s = s - p.S1 * x * np.cos(2.0 * np.pi * t)
    return s


def dimming(x, p):
    """Solar dimming, uniform within a latitude band."""
    d = np.zeros_like(x)
    if p.sai_magnitude == 0.0:
        return d

    pat = p.sai_pattern

    if pat.startswith("b") and "_" in pat:
        lo_deg, hi_deg = (float(v) for v in pat[1:].split("_"))
    elif pat == "polar":
        lo_deg, hi_deg = 60.0, 90.0
    elif pat == "midlat":
        lo_deg, hi_deg = 30.0, 60.0
    elif pat == "tropical":
        lo_deg, hi_deg = 0.0, 30.0
    elif pat == "uniform":
        lo_deg, hi_deg = 0.0, 90.0
    else:
        raise ValueError(f"unknown sai_pattern: {pat!r}")

    lo = np.sin(np.radians(lo_deg))
    hi = np.sin(np.radians(hi_deg))
    d[(x >= lo) & (x <= hi)] = p.sai_magnitude
    return d


def absorbed_sw(Ts, x, p, cfg, t=0.0):
    """(1 - alpha)(S - dS)."""
    return (1.0 - albedo(Ts, x, p, cfg)) * (insolation(x, p, t) - dimming(x, p))


# state-dependent coefficients

def albedo(Ts, x, p, cfg):
    """a0 + a2 x^2, or a_ice where Ts <= Tf_a."""
    smooth = p.a0 + p.a2 * x**2
    if not cfg.albedo_jump:
        return smooth
    return np.where(Ts > p.Tf_a, smooth, p.a_ice)


def mixing(Ts, p, cfg):
    """Vertical mixing coefficient k."""
    if not cfg.mixing_jump:
        return np.full_like(Ts, p.k_cov)
    return np.where(Ts > p.Tf_o, p.k_free, p.k_cov)


def T_sml(Ts, p, cfg):
    """Effective mixed-layer temperature."""
    if not cfg.sml_clamp:
        return Ts
    return np.where(Ts > p.Tf_o, Ts, p.Tf_o)


def coupling(Ts, k, p, cfg):
    """Implicit part of the vertical flux, K."""
    if not cfg.sml_clamp:
        return k
    return np.where(Ts > p.Tf_o, k, 0.0)


def coefficients(Ts, x, p, cfg):
    a = albedo(Ts, x, p, cfg)
    k = mixing(Ts, p, cfg)
    K = coupling(Ts, k, p, cfg)
    return a, k, K


def vertical_flux(Ts, Td, p, cfg):
    """Upward flux across the halocline, k (Td - T_SML)."""
    k = mixing(Ts, p, cfg)
    return k * (Td - T_sml(Ts, p, cfg))


# matrix cache

def state_key(Ts, p, cfg):
    if not (cfg.mixing_jump or cfg.sml_clamp):
        return -1
    return int(np.count_nonzero(Ts > p.Tf_o))
