"""Implicit Euler time integration."""

import warnings
import numpy as np
from scipy.linalg import lu_factor, lu_solve

import physics as phys
from grid import Grid


class Stepper:
    """Advances (Ts, Td) one step at a time.

    Linear terms are implicit, the nonlinear coefficients are lagged one
    step (Beer et al. 2023, appendix A). Since tau_fast_free < dt with
    the default parameters, check dt convergence.

    Factorised matrices are cached on the number of ice-free cells; k and
    K only change at Tf_o, so the cache is exact.
    """

    def __init__(self, p, cfg, grid=None):
        self.p = p
        self.cfg = cfg
        self.grid = grid if grid is not None else Grid(p.N_x)
        self._cache = {}
        self._warned = False
        self._dimming = phys.dimming(self.grid.x, p)

    def _factor(self, Ts):
        key = phys.state_key(Ts, self.p, self.cfg)
        hit = self._cache.get(key)
        if hit is not None:
            return hit

        p, g = self.p, self.grid
        _, k, K = phys.coefficients(Ts, g.x, p, self.cfg)

        Ms = p.B * g.I - p.Ds * g.Lambda + np.diag(K)
        Ns = np.diag(k)
        Md = -p.Dd * g.Lambda + np.diag(k)
        Nd = np.diag(K)

        Ad_inv = np.linalg.solve(g.I + (p.dt / p.cd) * Md, g.I)
        LHS = (g.I + (p.dt / p.cs) * Ms
               - (p.dt ** 2 / (p.cs * p.cd)) * Ns @ Ad_inv @ Nd)

        entry = (lu_factor(LHS), Ad_inv, Ns, Nd)
        self._cache[key] = entry
        return entry

    def _check_monotonic(self, Ts):
        if self._warned:
            return
        if np.any(np.diff(Ts) > 0):
            warnings.warn(
                "Ts is not monotonic poleward; the ice-line diagnostics "
                "and the matrix cache assume a single threshold crossing.",
                RuntimeWarning)
            self._warned = True

    def step(self, Ts, Td, F, t=0.0):
        """One implicit Euler step at forcing F and time t (years)."""
        p, g = self.p, self.grid
        lu, Ad_inv, Ns, Nd = self._factor(Ts)

        alb = phys.albedo(Ts, g.x, p, self.cfg)
        S_eff = phys.insolation(g.x, p, t) - self._dimming
        C = (1.0 - alb) * S_eff - p.A + F

        us = Ts - p.Tf_o
        ud = Td - p.Tf_o

        rhs = us + (p.dt / p.cs) * C + (p.dt / p.cs) * (Ns @ (Ad_inv @ ud))
        us_new = lu_solve(lu, rhs)
        ud_new = Ad_inv @ (ud + (p.dt / p.cd) * (Nd @ us_new))

        return us_new + p.Tf_o, ud_new + p.Tf_o

    def run(self, Ts, Td, F, n_steps, t0=0.0, check=True):
        """Integrate n_steps at fixed F. Returns (Ts, Td, t_end)."""
        t = t0
        for _ in range(n_steps):
            Ts, Td = self.step(Ts, Td, F, t)
            t += self.p.dt
        if check:
            self._check_monotonic(Ts)
        return Ts, Td, t

    def set_dimming(self, magnitude):
        # only enters the RHS, so the matrix cache stays valid
        self.p = self.p.replace(sai_magnitude=magnitude)
        self._dimming = phys.dimming(self.grid.x, self.p)

    @property
    def cache_size(self):
        return len(self._cache)


def initial_state(p, branch="cold", grid=None):
    """Initial (Ts, Td) on the 'cold' or 'warm' branch."""
    g = grid if grid is not None else Grid(p.N_x)
    x = g.x
    if branch == "cold":
        Ts = 25.0 * (1 - x) + (p.Tf_o - 8.0) * x
        Td = 15.0 * (1 - x) + 0.0 * x
    elif branch == "warm":
        Ts = 35.0 * (1 - x) + 10.0 * x
        Td = 25.0 * (1 - x) + 10.0 * x
    else:
        raise ValueError("branch must be 'cold' or 'warm'")
    return Ts, Td
