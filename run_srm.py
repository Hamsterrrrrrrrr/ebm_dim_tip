"""SRM hysteresis in nine 10-degree bands at fixed F.

Dimming is ramped 0 -> SRM_MAX -> 0 (local W m-2). dt = 0.01 for all S1,
including S1 = 0.

    screen -S srm
    python3 run_srm.py
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import time
import traceback
from multiprocessing import Pool

import numpy as np

from params import DEFAULT, CASE_BOTH
from ramp import hysteresis_SRM
from store import save_hysteresis

N_X = 720
DT = 0.01
DS = 0.5
DD = 0.15
A = 192.0
SPINUP_YEARS = 3000
RAMP_YEARS = 53000
SRM_MAX = 40.0
SAVE_YEARS = 10
N_PROC = 60

S1_VALUES = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]
F_VALUES = [6.0]
BANDS = [f"b{lo:02d}_{lo + 10:02d}" for lo in range(0, 90, 10)]

OUT = "data/srm"


def tag_for(job):
    S1, F, band = job
    return f"s1_{S1:04.0f}_f{F:04.1f}_{band}"


def _run_one(job):
    S1, F, band = job
    tag = tag_for(job)
    out = f"{OUT}/{tag}.npz"
    if os.path.exists(out):
        return f"{tag:26s} already done"

    t0 = time.time()
    per_year = int(round(1.0 / DT))
    p = DEFAULT.replace(N_x=N_X, dt=DT, S1=S1, A=A, Ds=DS, Dd=DD,
                        sai_pattern=band)

    up, down = hysteresis_SRM(
        p, CASE_BOTH, F_fixed=F, srm_max=SRM_MAX,
        n_spinup=SPINUP_YEARS * per_year,
        n_ramp=RAMP_YEARS * per_year,
        save_every=SAVE_YEARS * per_year,
        branch="cold", snapshots=False)

    tmp = out.replace(".npz", ".partial.npz")
    save_hysteresis(tmp, up, down, p, CASE_BOTH, axis="SRM",
                    S1=S1, F_fixed=F, band=band, Dd=DD, Ds=DS, A_olr=A,
                    ramp_years=RAMP_YEARS, srm_max=SRM_MAX)
    os.replace(tmp, out)

    xd = np.interp(up["ctrl"], down["ctrl"][::-1], down["ice_edge_o"][::-1])
    sep = np.abs(up["ice_edge_o"] - xd)
    return (f"{tag:26s} SAVED  edge@SRM0={up['ice_edge_o'][0]:5.2f}  "
            f"edge@SRMmax={up['ice_edge_o'][-1]:5.2f}  "
            f"sepmax={sep.max():6.2f}  {(time.time() - t0) / 60:5.1f} min")


def run_one(job):
    try:
        return _run_one(job)
    except Exception:
        tag = tag_for(job)
        tb = traceback.format_exc()
        with open(f"{OUT}/{tag}.error.txt", "w") as f:
            f.write(tb)
        return f"{tag:26s} FAILED  ({tb.strip().splitlines()[-1]})"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = sorted((s1, f, b) for s1 in S1_VALUES
                  for f in F_VALUES for b in BANDS)

    todo = [j for j in jobs if not os.path.exists(f"{OUT}/{tag_for(j)}.npz")]
    n_proc = min(max(len(todo), 1), N_PROC)
    print(f"{len(jobs)} runs, {len(todo)} to do, on {n_proc} processes "
          f"(N_x={N_X}, dt={DT}, Dd={DD}, SRM 0 to {SRM_MAX}, "
          f"ramp {RAMP_YEARS} yr)", flush=True)
    print(f"bands: {', '.join(BANDS)}", flush=True)

    t0 = time.time()
    n = 0
    with Pool(processes=n_proc) as pool:
        for msg in pool.imap_unordered(run_one, jobs):
            n += 1
            print(f"{time.strftime('%H:%M:%S')}  [{n:2d}/{len(jobs)}]  {msg}",
                  flush=True)
    print(f"\nall done in {(time.time() - t0) / 3600:.2f} h", flush=True)
