"""Equilibrium profiles at F = 0 for ocean-only and coupled.

    python3 run_cases_profiles.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

from params import DEFAULT, CASE_BOTH, CASE_OCEAN_ONLY
from grid import Grid
from stepper import Stepper, initial_state
from store import save_run

N_X = 720
DT = 1.0
DS = 0.5
DD = 0.15
A = 192.0
S1 = 0.0
F = 0.0
SPINUP_YEARS = 5000

CASES = {"ocean_only": CASE_OCEAN_ONLY, "both": CASE_BOTH}
OUT = "data/cases"

os.makedirs(OUT, exist_ok=True)

for case, cfg in CASES.items():
    p = DEFAULT.replace(N_x=N_X, dt=DT, S1=S1, A=A, Ds=DS, Dd=DD)
    g = Grid(N_X)
    st = Stepper(p, cfg, grid=g)
    Ts, Td = initial_state(p, "cold", grid=g)
    Ts, Td, _ = st.run(Ts, Td, F, SPINUP_YEARS, check=False)

    k_o = int(np.count_nonzero(Ts > p.Tf_o))
    k_a = int(np.count_nonzero(Ts > p.Tf_a))
    edge_o = g.lat[k_o - 1] if 0 < k_o < N_X else (90.0 if k_o else 0.0)
    edge_a = g.lat[k_a - 1] if 0 < k_a < N_X else (90.0 if k_a else 0.0)

    save_run(f"{OUT}/profile_{case}.npz",
             dict(x=g.x, lat=g.lat, Ts=Ts, Td=Td), p, cfg,
             case=case, F=F, edge_o=float(edge_o), edge_a=float(edge_a))
    print(f"{case:12s} pole Ts {Ts[-1]:7.2f} C, Td {Td[-1]:6.3f} C, "
          f"x_o {edge_o:5.2f} N, x_a {edge_a:5.2f} N")
