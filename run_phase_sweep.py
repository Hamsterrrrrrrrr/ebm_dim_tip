"""S1 x Dd sweep, A = 192.

F starts at -10 so the loop closes at large Dd.

    screen -S sweep
    python3 run_phase_sweep.py
"""

import os

# one BLAS thread per worker
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import time
import traceback
from multiprocessing import Pool

import numpy as np

from params import DEFAULT, CASE_BOTH
from grid import Grid
from stepper import Stepper, initial_state
from ramp import hysteresis_F
from store import save_hysteresis

N_X = 720
DS = 0.5
A = 192.0
SPINUP_YEARS = 3000
F_MIN = -10.0
F_MAX = 30.0
RAMP_YEARS = 53000          # keeps dF/dt at 0.5 W m-2 per kyr
SAVE_YEARS = 10
N_PROC = 60

S1_VALUES = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0,
             30.0, 35.0, 40.0, 45.0, 50.0, 75, 100, 150, 200, 250, 300, 338]


DD_VALUES = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


OUT = "data/phase"


def tag_for(job):
    S1, Dd = job
    return f"s1_{S1:05.1f}_dd{Dd:.2f}"


def make_log(tag, t0):
    def log(msg):
        print(f"{time.strftime('%H:%M:%S')}  {tag:22s}  "
              f"+{(time.time() - t0) / 60:6.1f} min  {msg}", flush=True)
    return log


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


def _run_one(job):
    S1, Dd = job
    tag = tag_for(job)
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag:22s} already done"

    t0 = time.time()
    log = make_log(tag, t0)

    dt = 1.0 if S1 == 0.0 else 0.01
    per_year = int(round(1.0 / dt))
    p = DEFAULT.replace(N_x=N_X, dt=dt, S1=S1, A=A, Ds=DS, Dd=Dd)

    log(f"start (pid {os.getpid()}, dt={dt})")
    e0 = edge_at_F0(p, CASE_BOTH)
    log(f"edge at F=0: {e0:.2f} N")

    up, down = hysteresis_F(
        p, CASE_BOTH, F_min=F_MIN, F_max=F_MAX,
        n_spinup=SPINUP_YEARS * per_year,
        n_ramp=RAMP_YEARS * per_year,
        save_every=SAVE_YEARS * per_year,
        branch="cold", snapshots=False, log=log)

    # write to a temp file first so a crash never leaves a partial .npz
    tmp = out.replace(".npz", ".partial.npz")
    save_hysteresis(tmp, up, down, p, CASE_BOTH, axis="F",
                    S1=S1, Dd=Dd, A_olr=A, Ds=DS, edge_at_F0=e0,
                    ramp_years=RAMP_YEARS, F_min=F_MIN, F_max=F_MAX)
    os.replace(tmp, out)

    err = f"{OUT}/{tag}.error.txt"
    if os.path.exists(err):
        os.remove(err)

    xd = np.interp(up["ctrl"], down["ctrl"][::-1], down["ice_edge_o"][::-1])
    sep = np.abs(up["ice_edge_o"] - xd)
    closed_lo = abs(up["ice_edge_o"][0] - down["ice_edge_o"][-1])
    closed_hi = abs(up["ice_edge_o"][-1] - down["ice_edge_o"][0])

    return (f"{tag:22s} SAVED  edge0={e0:5.2f}  sepmax={sep.max():6.2f}  "
            f"gap@Fmin={closed_lo:5.2f}  gap@Fmax={closed_hi:5.2f}  "
            f"{(time.time() - t0) / 60:6.1f} min")


def run_one(job):
    try:
        return _run_one(job)
    except Exception:
        tag = tag_for(job)
        tb = traceback.format_exc()
        with open(f"{OUT}/{tag}.error.txt", "w") as f:
            f.write(tb)
        return (f"{tag:22s} FAILED  ({tb.strip().splitlines()[-1]})  "
                f"-> {tag}.error.txt")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)

    jobs = sorted((s1, dd) for s1 in S1_VALUES for dd in DD_VALUES)

    done = sum(os.path.exists(f"{OUT}/{tag_for(j)}.npz") for j in jobs)
    n_proc = min(len(jobs), N_PROC)
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {len(jobs)} runs "
          f"({done} already saved) on {n_proc} processes", flush=True)
    print(f"N_x={N_X}  A={A}  Ds={DS}  F={F_MIN} to {F_MAX}  "
          f"ramp={RAMP_YEARS} yr  "
          f"dF/dt={(F_MAX - F_MIN) / RAMP_YEARS * 1000:.3f} W m-2 per kyr",
          flush=True)

    t0 = time.time()
    n_done = 0
    with Pool(processes=n_proc) as pool:
        for msg in pool.imap_unordered(run_one, jobs):
            n_done += 1
            print(f"{time.strftime('%H:%M:%S')}  [{n_done:2d}/{len(jobs)}]  "
                  f"{msg}", flush=True)

    print(f"\nall done in {(time.time() - t0) / 3600:.2f} h", flush=True)
