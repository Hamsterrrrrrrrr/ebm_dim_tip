"""Diagnostics computed from saved states."""

import numpy as np

import physics as phys


def vertical_heat_flux(Ts, Td, p, cfg):
    """k (Td - T_SML), W m^-2."""
    return phys.vertical_flux(Ts, Td, p, cfg)


def absorbed_shortwave(Ts, p, cfg, grid):
    """(1 - alpha)(S - dS), W m^-2."""
    return phys.absorbed_sw(Ts, grid.x, p, cfg)


def olr(Ts, p):
    """A + B (Ts - Tf_o), W m^-2."""
    return p.A + p.B * (Ts - p.Tf_o)


def diffusive_convergence(T, D, grid):
    """D * Lambda T, W m^-2."""
    return D * (grid.Lambda @ np.asarray(T))


def heat_transport(T, D, grid):
    """-D (1 - x^2) dT/dx at cell centres."""
    T = np.asarray(T)
    dTdx = np.zeros(grid.N_x + 1)
    dTdx[1:-1] = (T[1:] - T[:-1]) / grid.dx
    HT = -D * (1.0 - grid.x_half**2) * dTdx
    return 0.5 * (HT[:-1] + HT[1:])


def ice_line_indices(Ts, p):
    """(n_o, n_a): number of ice-free cells for each threshold."""
    return (int(np.count_nonzero(Ts > p.Tf_o)),
            int(np.count_nonzero(Ts > p.Tf_a)))


def is_monotonic(Ts):
    return bool(np.all(np.diff(np.asarray(Ts)) <= 0))


def energy_budget(Ts, Td, p, cfg, grid):
    return dict(
        absorbed_sw=absorbed_shortwave(Ts, p, cfg, grid),
        olr=olr(Ts, p),
        transport_s=diffusive_convergence(Ts, p.Ds, grid),
        transport_d=diffusive_convergence(Td, p.Dd, grid),
        vertical=vertical_heat_flux(Ts, Td, p, cfg),
    )


def budget_residual(Ts, Td, p, cfg, grid):
    """Forcing F implied by the equilibrium surface balance."""
    b = energy_budget(Ts, Td, p, cfg, grid)
    return -(b['absorbed_sw'] - b['olr'] + b['transport_s'] + b['vertical'])


def deep_budget_residual(Td, Ts, p, cfg, grid):
    """Residual of 0 = Dd Lambda Td + k (T_SML - Td)."""
    vert = -vertical_heat_flux(Ts, Td, p, cfg)
    return diffusive_convergence(Td, p.Dd, grid) + vert
