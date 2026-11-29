"""Ds x Dd sweep at S1 = 0, 40, 80, 160.

A is fixed at 192; the ice edge at F = 0 is saved for each run.

    screen -S diff ; python3 run_diffusion_sweep.py
"""

import os

# one BLAS thread per worker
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
from store import save_hysteresis

N_X = 720
A = 192.0
SPINUP_YEARS = 3000
RAMP_YEARS = 40000
F_MAX = 20.0
SAVE_YEARS = 10

DS_VALUES = [0.5, 0.3, 0.1]
DD_VALUES = [0.15, 0.3, 0.5]
S1_VALUES = [0.0, 40.0, 80.0, 160.0]

OUT = "data/diff"


def edge_at_F0(p, cfg, years=400):
    """Annual-mean ice edge at F = 0."""
    g = Grid(p.N_x)
    st = Stepper(p, cfg, grid=g)
    Ts, Td = initial_state(p, "cold", grid=g)
    t = 0.0
    for _ in range(int(round(years / p.dt))):
        Ts, Td = st.step(Ts, Td, 0.0, t)
        t += p.dt
    per_year = max(1, int(round(1.0 / p.dt)))
    e = []
    for _ in range(per_year):
        Ts, Td = st.step(Ts, Td, 0.0, t)
        t += p.dt
        k = int(np.count_nonzero(Ts > p.Tf_o))
        e.append(g.lat[k - 1] if 0 < k < g.N_x else (90.0 if k else 0.0))
    return float(np.mean(e))


def run_one(job):
    Ds, Dd, S1 = job
    tag = f"ds{Ds:.2f}_dd{Dd:.2f}_s1_{S1:05.1f}"
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag:30s} already done"

    dt = 1.0 if S1 == 0.0 else 0.01
    per_year = int(round(1.0 / dt))
    p = DEFAULT.replace(N_x=N_X, dt=dt, S1=S1, A=A, Ds=Ds, Dd=Dd)

    t0 = time.time()
    e0 = edge_at_F0(p, CASE_BOTH)

    up, down = hysteresis_F(
        p, CASE_BOTH, F_min=0.0, F_max=F_MAX,
        n_spinup=SPINUP_YEARS * per_year,
        n_ramp=RAMP_YEARS * per_year,
        save_every=SAVE_YEARS * per_year,
        branch="cold", snapshots=False)

    tmp = out.replace(".npz", ".partial.npz")
    save_hysteresis(tmp, up, down, p, CASE_BOTH, axis="F",
                    S1=S1, Ds=Ds, Dd=Dd, edge_at_F0=e0,
                    ramp_years=RAMP_YEARS)
    os.replace(tmp, out)

    xd = np.interp(up["ctrl"], down["ctrl"][::-1], down["ice_edge_o"][::-1])
    sep = np.abs(up["ice_edge_o"] - xd)
    i = int(sep.argmax())
    return (f"Ds={Ds:.2f} Dd={Dd:.2f} S1={S1:5.0f}  edge0={e0:5.2f}  "
            f"maxsep={sep.max():5.2f} at F={up['ctrl'][i]:5.2f}  "
            f"{time.time() - t0:5.0f}s")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    jobs = [(ds, dd, s1)
            for ds in DS_VALUES for dd in DD_VALUES for s1 in S1_VALUES]
    jobs.sort(key=lambda j: -j[2])      # seasonal runs start first

    n_proc = min(len(jobs), 40)
    print(f"{len(jobs)} runs on {n_proc} processes, "
          f"ramp {RAMP_YEARS} yr, F_max {F_MAX}", flush=True)

    t0 = time.time()
    with Pool(processes=n_proc) as pool:
        for msg in pool.imap_unordered(run_one, jobs):
            print(msg, flush=True)

    print(f"\nall done in {time.time() - t0:.0f}s", flush=True)
