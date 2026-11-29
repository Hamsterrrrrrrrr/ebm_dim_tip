"""Spatial grid and the spherical diffusion operator."""

import numpy as np


class Grid:
    """Cell-centred grid on x = sin(lat), x in [0, 1]."""

    def __init__(self, N_x):
        self.N_x = int(N_x)
        self.dx = 1.0 / self.N_x
        self.x = (np.arange(self.N_x) + 0.5) * self.dx
        self.lat = np.degrees(np.arcsin(self.x))

        xh = np.empty(self.N_x + 1)
        xh[0] = 0.0
        xh[-1] = 1.0
        xh[1:-1] = 0.5 * (self.x[:-1] + self.x[1:])
        self.x_half = xh

        self.Lambda = self._diffusion_matrix()
        self.I = np.eye(self.N_x)

    def _diffusion_matrix(self):
        # d/dx[(1 - x^2) d/dx] in flux form; no flux at the equator,
        # and (1 - x^2) = 0 at the pole
        coeff = (1.0 - self.x_half**2) / self.dx**2
        coeff[0] = 0.0

        L = np.zeros((self.N_x, self.N_x))
        for i in range(self.N_x):
            L[i, i] = -(coeff[i] + coeff[i + 1])
            if i > 0:
                L[i, i - 1] = coeff[i]
            if i < self.N_x - 1:
                L[i, i + 1] = coeff[i + 1]
        return L

    def mean(self, field):
        """Area-weighted hemispheric mean (uniform in x)."""
        return float(np.sum(np.asarray(field) * self.dx))

    def __repr__(self):
        return f"Grid(N_x={self.N_x}, dx={self.dx:.3e})"
