"""Parameters and case configuration for the two-layer Arctic EBM."""

from dataclasses import dataclass, replace, asdict, field


@dataclass(frozen=True)
class Config:
    """Which nonlinearities are switched on."""
    albedo_jump: bool = True   # albedo switches to a_ice at Tf_a
    mixing_jump: bool = True   # k switches k_cov <-> k_free at Tf_o
    sml_clamp: bool = True     # T_SML pinned at Tf_o where Ts <= Tf_o
    label: str = "both"

    def to_dict(self):
        return asdict(self)


CASE_OCEAN_ONLY = Config(albedo_jump=False, mixing_jump=True,
                         sml_clamp=True, label="ocean_only")
CASE_ALBEDO_ONLY = Config(albedo_jump=True, mixing_jump=False,
                          sml_clamp=True, label="albedo_only")
CASE_BOTH = Config(albedo_jump=True, mixing_jump=True,
                   sml_clamp=True, label="both")

CASES = {c.label: c for c in (CASE_OCEAN_ONLY, CASE_ALBEDO_ONLY, CASE_BOTH)}


@dataclass(frozen=True)
class Params:
    """Model parameters."""
    # insolation: S(t,x) = S0 - S1 x cos(omega t) - S2 x^2
    S0: float = 420.0
    S1: float = 0.0
    S2: float = 240.0

    # albedo: a0 + a2 x^2 where ice-free, a_ice where ice-covered
    a0: float = 0.3
    a2: float = 0.1
    a_ice: float = 0.62

    # OLR: A + B (Ts - Tf_o)
    A: float = 192.0
    B: float = 2.1

    # horizontal diffusion
    Ds: float = 0.5
    Dd: float = 0.15

    # vertical mixing
    k_free: float = 5.0
    k_cov: float = 2.0

    # thresholds (deg C)
    Tf_o: float = -2.0
    Tf_a: float = -4.0

    # heat capacities (W yr m^-2 K^-1)
    cs: float = 6.53
    cd: float = 78.4

    # solar dimming
    sai_magnitude: float = 0.0
    sai_pattern: str = "polar"   # polar | midlat | tropical | uniform

    # numerics
    N_x: int = 720
    dt: float = 1.0              # years

    @property
    def seasonal(self):
        return self.S1 != 0.0

    @property
    def dTf(self):
        """Width of the transition zone (K); 0 means a single ice line."""
        return self.Tf_o - self.Tf_a

    @property
    def tau_fast_free(self):
        """Surface e-folding time where ice-free (yr)."""
        return self.cs / (self.B + self.k_free)

    @property
    def tau_fast_cov(self):
        """Surface e-folding time where ice-covered (yr)."""
        return self.cs / (self.B + self.k_cov)

    @property
    def tau_slow(self):
        """Deep-layer e-folding time (yr)."""
        k = self.k_cov
        return self.cd * (self.B + k) / (self.B * k)

    def replace(self, **kw):
        return replace(self, **kw)

    def with_dTf(self, dT):
        return replace(self, Tf_a=self.Tf_o - dT)

    def to_dict(self):
        return asdict(self)


DEFAULT = Params()

ALTERNATIVE = Params(Ds=0.1, Dd=0.5, k_cov=1.0, A=177.0)

REGIMES = {"default": DEFAULT, "alt": ALTERNATIVE}
