"""Ocean-only (Beer et al. 2023, no albedo jump) vs coupled, S1 = 0.

Same settings as the main sweep. In the ocean-only runs x_a is just the
Ts = Tf_a contour.

    screen -S cases
    python3 run_cases.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import time
import traceback
from multiprocessing import Pool

import numpy as np

from params import DEFAULT, CASE_BOTH, CASE_OCEAN_ONLY
from grid import Grid
from stepper import Stepper, initial_state
from ramp import hysteresis_F
from store import save_hysteresis

N_X = 720
DS = 0.5
A = 192.0
S1 = 0.0
DT = 1.0
SPINUP_YEARS = 3000
F_MIN = -10.0
F_MAX = 30.0
RAMP_YEARS = 53000
SAVE_YEARS = 10

DD_VALUES = [0.15]
CASES = {"ocean_only": CASE_OCEAN_ONLY, "both": CASE_BOTH}

OUT = "data/cases"


def edge_at_F0(p, cfg, years=400):
    g = Grid(p.N_x)
    st = Stepper(p, cfg, grid=g)
    Ts, Td = initial_state(p, "cold", grid=g)
    t = 0.0
    for _ in range(int(round(years / p.dt))):
        Ts, Td = st.step(Ts, Td, 0.0, t)
        t += p.dt
    k = int(np.count_nonzero(Ts > p.Tf_o))
    return float(g.lat[k - 1] if 0 < k < g.N_x else (90.0 if k else 0.0))


def _run_one(job):
    case, Dd = job
    tag = f"{case}_dd{Dd:.2f}"
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag:24s} already done"

    t0 = time.time()
    cfg = CASES[case]
    p = DEFAULT.replace(N_x=N_X, dt=DT, S1=S1, A=A, Ds=DS, Dd=Dd)

    e0 = edge_at_F0(p, cfg)
    up, down = hysteresis_F(
        p, cfg, F_min=F_MIN, F_max=F_MAX,
        n_spinup=SPINUP_YEARS, n_ramp=RAMP_YEARS,
        save_every=SAVE_YEARS, branch="cold", snapshots=False)

    tmp = out.replace(".npz", ".partial.npz")
    save_hysteresis(tmp, up, down, p, cfg, axis="F",
                    S1=S1, Dd=Dd, A_olr=A, Ds=DS, case=case,
                    edge_at_F0=e0, ramp_years=RAMP_YEARS,
                    F_min=F_MIN, F_max=F_MAX)
    os.replace(tmp, out)

    xd = np.interp(up["ctrl"], down["ctrl"][::-1], down["ice_edge_o"][::-1])
    sep = np.abs(up["ice_edge_o"] - xd)
    gap = abs(up["ice_edge_o"][0] - down["ice_edge_o"][-1])
    return (f"{tag:24s} SAVED  edge0={e0:5.2f}  sepmax={sep.max():6.2f}  "
            f"gap@Fmin={gap:5.2f}  {(time.time() - t0) / 60:5.1f} min")


def run_one(job):
    try:
        return _run_one(job)
    except Exception:
        case, Dd = job
        tag = f"{case}_dd{Dd:.2f}"
        tb = traceback.format_exc()
        with open(f"{OUT}/{tag}.error.txt", "w") as f:
            f.write(tb)
        return f"{tag:24s} FAILED  ({tb.strip().splitlines()[-1]})"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(c, dd) for c in CASES for dd in DD_VALUES]

    print(f"{len(jobs)} runs  (S1={S1}, dt={DT}, N_x={N_X}, "
          f"F {F_MIN} to {F_MAX}, ramp {RAMP_YEARS} yr)", flush=True)
    t0 = time.time()
    with Pool(processes=min(len(jobs), 14)) as pool:
        for i, msg in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"[{i:2d}/{len(jobs)}] {msg}", flush=True)
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min", flush=True)
