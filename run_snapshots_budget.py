"""Cold and warm branch fields at F_SNAP for the energy budget, S1 = 0, 50.

Both branches are taken from the same ramp (up leg = cold, down leg = warm).

    screen -S snapbudget
    python3 run_snapshots_budget.py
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
from ramp import hysteresis_F
from store import save_run

N_X = 720
DS = 0.5
DD = 0.15
A = 192.0
SPINUP_YEARS = 3000
RAMP_YEARS = 53000
F_MIN = -10.0
F_MAX = 30.0
SAVE_YEARS = 10

S1_VALUES = [0.0, 50.0]

# inside the loop for both S1 (4.1-5.7 at S1 = 0, 5.0-5.6 at S1 = 50)
F_SNAP = 5.3

OUT = "data/snapshots"


def run_one(S1):
    tag = f"budget_s1_{S1:04.0f}"
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag} already done"

    t0 = time.time()
    dt = 1.0 if S1 == 0.0 else 0.01
    per_year = int(round(1.0 / dt))
    p = DEFAULT.replace(N_x=N_X, dt=dt, S1=S1, A=A, Ds=DS, Dd=DD)
    g = Grid(N_X)

    up, down = hysteresis_F(
        p, CASE_BOTH, F_min=F_MIN, F_max=F_MAX,
        n_spinup=SPINUP_YEARS * per_year,
        n_ramp=RAMP_YEARS * per_year,
        save_every=SAVE_YEARS * per_year,
        branch="cold", snapshots=True)

    # cold branch from the up leg, warm branch from the down leg
    i_up = int(np.argmin(np.abs(up["snap_ctrl"] - F_SNAP)))
    i_dn = int(np.argmin(np.abs(down["snap_ctrl"] - F_SNAP)))

    arrays = dict(
        x=g.x, lat=g.lat,
        Ts_cold=up["snap_Ts"][i_up], Td_cold=up["snap_Td"][i_up],
        Ts_warm=down["snap_Ts"][i_dn], Td_warm=down["snap_Td"][i_dn],
        F_cold=up["snap_ctrl"][i_up], F_warm=down["snap_ctrl"][i_dn],
        pole_cold=up["snap_Ts"][i_up][-1],
        pole_warm=down["snap_Ts"][i_dn][-1],
    )
    save_run(f"{OUT}/{tag}.partial.npz", arrays, p, CASE_BOTH,
             S1=S1, Dd=DD, Ds=DS, A_olr=A, F_snap=F_SNAP)
    os.replace(f"{OUT}/{tag}.partial.npz", out)

    dpole = arrays["pole_warm"] - arrays["pole_cold"]
    return (f"{tag} SAVED  F={F_SNAP}  pole cold {arrays['pole_cold']:.2f} C, "
            f"warm {arrays['pole_warm']:.2f} C, diff {dpole:.2f} K  "
            f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print(f"{len(S1_VALUES)} runs, snapshot at F = {F_SNAP}", flush=True)
    with Pool(processes=len(S1_VALUES)) as pool:
        for msg in pool.imap_unordered(run_one, S1_VALUES):
            print(msg, flush=True)
