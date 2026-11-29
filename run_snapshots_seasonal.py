"""Full fields at every step of one year after spin-up, F = 0.

    screen -S snapseason
    python3 run_snapshots_seasonal.py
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
from store import save_run

N_X = 720
DT = 0.01
DS = 0.5
DD = 0.15
A = 192.0
F = 0.0
SPINUP_YEARS = 2000

S1_VALUES = [0.0, 50.0, 300.0]
OUT = "data/snapshots"


def run_one(S1):
    tag = f"seasonal_s1_{S1:04.0f}"
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag} already done"

    t0 = time.time()
    p = DEFAULT.replace(N_x=N_X, dt=DT, S1=S1, A=A, Ds=DS, Dd=DD)
    g = Grid(N_X)
    st = Stepper(p, CASE_BOTH, grid=g)
    Ts, Td = initial_state(p, "cold", grid=g)

    n_year = int(round(1.0 / DT))
    t = 0.0
    for _ in range(SPINUP_YEARS * n_year):
        Ts, Td = st.step(Ts, Td, F, t)
        t += DT

    Ts_all = np.empty((n_year, N_X))
    Td_all = np.empty((n_year, N_X))
    tt = np.empty(n_year)
    edge_o = np.empty(n_year)
    edge_a = np.empty(n_year)
    for i in range(n_year):
        Ts, Td = st.step(Ts, Td, F, t)
        t += DT
        Ts_all[i], Td_all[i] = Ts, Td
        tt[i] = i * DT
        for arr, Tf in ((edge_o, p.Tf_o), (edge_a, p.Tf_a)):
            k = int(np.count_nonzero(Ts > Tf))
            arr[i] = g.lat[k - 1] if 0 < k < N_X else (90.0 if k else 0.0)

    arrays = dict(x=g.x, lat=g.lat, t=tt,
                  Ts=Ts_all, Td=Td_all,
                  ice_edge_o=edge_o, ice_edge_a=edge_a)
    save_run(f"{OUT}/{tag}.partial.npz", arrays, p, CASE_BOTH,
             S1=S1, F=F, Dd=DD, Ds=DS, A_olr=A,
             spinup_years=SPINUP_YEARS)
    os.replace(f"{OUT}/{tag}.partial.npz", out)

    return (f"{tag} SAVED  pole Ts {Ts_all[:, -1].min():.2f} to "
            f"{Ts_all[:, -1].max():.2f} C (range "
            f"{np.ptp(Ts_all[:, -1]):.2f} K),  "
            f"pole Td range {np.ptp(Td_all[:, -1]):.4f} K,  "
            f"edge {edge_o.min():.1f} to {edge_o.max():.1f} N  "
            f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print(f"{len(S1_VALUES)} runs, {SPINUP_YEARS} yr spin-up "
          f"then one recorded year", flush=True)
    with Pool(processes=len(S1_VALUES)) as pool:
        for msg in pool.imap_unordered(run_one, S1_VALUES):
            print(msg, flush=True)
