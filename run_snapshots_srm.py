"""Equilibrium response to dimming in 10-degree bands.

Every band gets the same hemispheric-mean dimming (local = mean / area).
The reference run has no dimming.

    screen -S snapsrm
    python3 run_snapshots_srm.py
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
F = 6.0
S1 = 20.0
SPINUP_YEARS = 2000

# hemispheric mean, W m-2
GLOBAL_MEAN = 0.5

BAND_LO = np.arange(0, 90, 10)
BANDS = [f"b{lo:02d}_{lo + 10:02d}" for lo in BAND_LO]
AREA = np.sin(np.radians(BAND_LO + 10)) - np.sin(np.radians(BAND_LO))

OUT = "data/snapshots"


def spin(p, years=SPINUP_YEARS):
    """Spin up and return the mean over the final year."""
    g = Grid(p.N_x)
    st = Stepper(p, CASE_BOTH, grid=g)
    Ts, Td = initial_state(p, "warm", grid=g)
    n_year = int(round(1.0 / p.dt))
    t = 0.0
    for _ in range(years * n_year):
        Ts, Td = st.step(Ts, Td, F, t)
        t += p.dt
    acc_s = np.zeros_like(Ts)
    acc_d = np.zeros_like(Td)
    for _ in range(n_year):
        Ts, Td = st.step(Ts, Td, F, t)
        t += p.dt
        acc_s += Ts
        acc_d += Td
    return acc_s / n_year, acc_d / n_year


def run_one(job):
    band, area = job
    tag = f"srmspace_{band}" if band else "srmspace_ref"
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag} already done"

    t0 = time.time()
    local = 0.0 if band is None else GLOBAL_MEAN / area
    p = DEFAULT.replace(N_x=N_X, dt=DT, S1=S1, A=A, Ds=DS, Dd=DD,
                        sai_pattern=band or "polar",
                        sai_magnitude=local)
    Ts, Td = spin(p)
    g = Grid(N_X)

    save_run(f"{OUT}/{tag}.partial.npz",
             dict(x=g.x, lat=g.lat, Ts=Ts, Td=Td), p, CASE_BOTH,
             band=band or "none", area=float(area), local=float(local),
             global_mean=GLOBAL_MEAN, F=F, S1=S1)
    os.replace(f"{OUT}/{tag}.partial.npz", out)

    return (f"{tag} SAVED  local={local:6.2f}  pole Ts={Ts[-1]:7.3f}  "
            f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(None, 1.0)] + list(zip(BANDS, AREA))
    print(f"{len(jobs)} runs (one reference, nine bands) at "
          f"{GLOBAL_MEAN} W m-2 hemispheric mean, F={F}, S1={S1}",
          flush=True)
    for b, a in zip(BANDS, AREA):
        print(f"  {b[1:].replace('_','-'):>7} N  area {a:.3f}  "
              f"local {GLOBAL_MEAN / a:6.2f} W m-2", flush=True)

    with Pool(processes=len(jobs)) as pool:
        for msg in pool.imap_unordered(run_one, jobs):
            print(msg, flush=True)
