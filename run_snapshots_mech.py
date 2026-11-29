"""Snapshots for the mechanism figures.

Part 1: cold and warm branches at Dd = 0.15, F = 5.3, for S1 = 0 and 50
(F = 5.3 is inside the loop in both).
Part 2: equilibrium at F = 0 from a cold start, Dd = 0.10 and 0.40.

    screen -S mechsnap
    python3 run_snapshots_mech.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import time
from multiprocessing import Pool

import numpy as np

from params import DEFAULT, CASE_BOTH
from grid import Grid
from stepper import Stepper, initial_state
from ramp import hysteresis_F
from store import save_run

N_X = 720
DS = 0.5
A = 192.0
SPINUP_YEARS = 3000
RAMP_YEARS = 53000
F_MIN, F_MAX = -10.0, 30.0
SAVE_YEARS = 10

# part 1
DD_SEASON = 0.15
F_SNAP = 5.3
S1_SEASON = [0.0, 50.0]

# part 2
S1_CLIM = 0.0
DD_CLIM = [0.10, 0.40]
F_CLIM = 0.0

OUT = "data/snapshots"


def run_branches(S1):
    """Part 1: both branches at one S1."""
    tag = f"mech_season_s1_{S1:04.0f}"
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag} already done"

    t0 = time.time()
    dt = 0.01
    per_year = int(round(1.0 / dt))
    p = DEFAULT.replace(N_x=N_X, dt=dt, S1=S1, A=A, Ds=DS, Dd=DD_SEASON)
    g = Grid(N_X)

    up, down = hysteresis_F(
        p, CASE_BOTH, F_min=F_MIN, F_max=F_MAX,
        n_spinup=SPINUP_YEARS * per_year,
        n_ramp=RAMP_YEARS * per_year,
        save_every=SAVE_YEARS * per_year,
        branch="cold", snapshots=True)

    i_up = int(np.argmin(np.abs(up["snap_ctrl"] - F_SNAP)))
    i_dn = int(np.argmin(np.abs(down["snap_ctrl"] - F_SNAP)))
    arrays = dict(
        x=g.x, lat=g.lat,
        Ts_cold=up["snap_Ts"][i_up], Td_cold=up["snap_Td"][i_up],
        Ts_warm=down["snap_Ts"][i_dn], Td_warm=down["snap_Td"][i_dn],
        F_cold=up["snap_ctrl"][i_up], F_warm=down["snap_ctrl"][i_dn])
    save_run(f"{OUT}/{tag}.partial.npz", arrays, p, CASE_BOTH,
             S1=S1, Dd=DD_SEASON, Ds=DS, A_olr=A, F_snap=F_SNAP)
    os.replace(f"{OUT}/{tag}.partial.npz", out)

    d = arrays["Ts_warm"][-1] - arrays["Ts_cold"][-1]
    return (f"{tag} SAVED  pole cold {arrays['Ts_cold'][-1]:6.2f}, "
            f"warm {arrays['Ts_warm'][-1]:6.2f}, diff {d:5.2f} K  "
            f"{(time.time() - t0) / 60:.0f} min")


def run_clim(Dd):
    """Part 2: equilibrium at F = 0 from a cold start."""
    tag = f"mech_clim_dd{Dd:.2f}"
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag} already done"

    t0 = time.time()
    p = DEFAULT.replace(N_x=N_X, dt=1.0, S1=S1_CLIM, A=A, Ds=DS, Dd=Dd)
    g = Grid(N_X)
    st = Stepper(p, CASE_BOTH, grid=g)
    Ts, Td = initial_state(p, "cold", grid=g)
    Ts, Td, _ = st.run(Ts, Td, F_CLIM, 5000, check=False)

    k_o = int(np.count_nonzero(Ts > p.Tf_o))
    k_a = int(np.count_nonzero(Ts > p.Tf_a))
    edge_o = g.lat[k_o - 1] if 0 < k_o < N_X else (90.0 if k_o else 0.0)
    edge_a = g.lat[k_a - 1] if 0 < k_a < N_X else (90.0 if k_a else 0.0)

    save_run(f"{OUT}/{tag}.partial.npz",
             dict(x=g.x, lat=g.lat, Ts=Ts, Td=Td), p, CASE_BOTH,
             S1=S1_CLIM, Dd=Dd, Ds=DS, A_olr=A, F=F_CLIM,
             edge_o=float(edge_o), edge_a=float(edge_a))
    os.replace(f"{OUT}/{tag}.partial.npz", out)

    return (f"{tag} SAVED  pole Ts {Ts[-1]:6.2f}, Td {Td[-1]:6.3f}, "
            f"x_o {edge_o:5.2f} N  {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print(f"part 1: Dd={DD_SEASON}, F={F_SNAP}, S1={S1_SEASON}", flush=True)
    print(f"part 2: S1={S1_CLIM}, F={F_CLIM}, Dd={DD_CLIM}", flush=True)

    for msg in map(run_clim, DD_CLIM):
        print(msg, flush=True)
    with Pool(processes=len(S1_SEASON)) as pool:
        for msg in pool.imap_unordered(run_branches, S1_SEASON):
            print(msg, flush=True)
