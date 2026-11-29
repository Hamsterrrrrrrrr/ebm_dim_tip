"""Response to the same hemispheric-mean dimming applied in each band.

Same setup as run_delay.py. Stage 1 is the no-dimming reference run,
stage 2 restarts from the saved delays with S_HEMI in each band.

    screen -S response
    python3 run_dimming_response.py 2>&1 | tee dimming_response.log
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
from stepper import Stepper, initial_state
from ramp import ice_edges
from store import load_run, save_run

N_X = 720
DT = 0.01
DS = 0.5
DD = 0.15
A = 192.0
S1 = 0.0
F0 = 5.0
F1 = 6.0

SPINUP_YEARS = 3000
T_REF = 1000          # years of the no-dimming run after the step
T_POST = 300          # years of each dimming run

DELAYS = [20]
S_HEMI = [2.0]        # hemispheric-mean dimming (W m-2), same in every band
BANDS = ["b00_30", "b30_60", "b60_90", "b00_90"]

OUT = "data/dimming_response_s1_000"
REF = f"{OUT}/reference.npz"
PER_YEAR = int(round(1.0 / DT))
N_PROC = 16

BASE = DEFAULT.replace(N_x=N_X, dt=DT, S1=S1, A=A, Ds=DS, Dd=DD)


def run_years_profiles(st, Ts, Td, F, t, years, state_years=()):
    """Integrate whole years at fixed F, saving annual-mean profiles."""
    g, p = st.grid, st.p
    Ts_prof = np.empty((years, g.N_x))
    Td_prof = np.empty((years, g.N_x))
    edge_a = np.empty(years)
    edge_o = np.empty(years)
    state_set = set(state_years)
    states = {}
    for yr in range(years):
        if yr in state_set:
            states[yr] = (Ts.copy(), Td.copy(), t)
        aTs = np.zeros_like(Ts)
        aTd = np.zeros_like(Td)
        ea = eo = 0.0
        for _ in range(PER_YEAR):
            Ts, Td = st.step(Ts, Td, F, t)
            t += DT
            o, a = ice_edges(Ts, p, g)
            eo += o
            ea += a
            aTs += Ts
            aTd += Td
        Ts_prof[yr] = aTs / PER_YEAR
        Td_prof[yr] = aTd / PER_YEAR
        edge_a[yr] = ea / PER_YEAR
        edge_o[yr] = eo / PER_YEAR
    arrays = dict(years=np.arange(1, years + 1), lat=g.lat,
                  Ts=Ts_prof, Td=Td_prof, edge_a=edge_a, edge_o=edge_o)
    return Ts, Td, t, arrays, states


def area(band):
    """Area fraction of the band (its width in x)."""
    lo, hi = (float(v) for v in band[1:].split("_"))
    return np.sin(np.radians(hi)) - np.sin(np.radians(lo))


def stage1():
    if os.path.exists(REF):
        return load_run(REF)
    t0 = time.time()
    st = Stepper(BASE, CASE_BOTH)
    Ts, Td = initial_state(BASE, "cold", grid=st.grid)
    t = 0.0
    for _ in range(SPINUP_YEARS * PER_YEAR):
        Ts, Td = st.step(Ts, Td, F0, t)
        t += DT
    edge_cold = float(ice_edges(Ts, BASE, st.grid)[1])
    print(f"spinup at F0={F0}: cold edge {edge_cold:.2f} N "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    Ts, Td, t, arr, states = run_years_profiles(st, Ts, Td, F1, t, T_REF,
                                                state_years=DELAYS)
    for D, (a, b, tt) in states.items():
        arr[f"state_Ts_{D}"] = a
        arr[f"state_Td_{D}"] = b
        arr[f"state_t_{D}"] = np.array(tt)
    crit = 0.5 * (edge_cold + 90.0)
    lost = np.where(arr["edge_a"] > crit)[0]
    year_lost = int(lost[0] + 1) if lost.size else -1
    save_run(REF, arr, BASE, CASE_BOTH, stage="reference", F0=F0, F1=F1,
             edge_cold=edge_cold, criterion=crit, year_lost=year_lost,
             delays=DELAYS)
    print(f"ice lost after {year_lost} yr (delay experiment: 86 yr) "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return load_run(REF)


def tag_for(job):
    band, D, sh = job
    return f"{band}_D{D:04d}_h{sh:.2f}"


def _run_one(job):
    band, D, sh = job
    tag = tag_for(job)
    path = f"{OUT}/{tag}.npz"
    if os.path.exists(path):
        return f"{tag:24s} already done"
    t0 = time.time()
    ref, _ = load_run(REF)
    Ts = ref[f"state_Ts_{D}"].copy()
    Td = ref[f"state_Td_{D}"].copy()
    t = float(ref[f"state_t_{D}"])

    s = sh / area(band)
    p = BASE.replace(sai_pattern=band, sai_magnitude=s)
    st = Stepper(p, CASE_BOTH)
    Ts, Td, t, arr, _ = run_years_profiles(st, Ts, Td, F1, t, T_POST)
    save_run(path, arr, p, CASE_BOTH, stage="dimming", band=band, delay=D,
             s_local=s, s_hemi=sh, F0=F0, F1=F1)
    return (f"{tag:24s} saved  s_local={s:6.2f}  "
            f"edge_end={arr['edge_a'][-1]:5.1f}  "
            f"{(time.time() - t0) / 60:5.1f} min")


def run_one(job):
    try:
        return _run_one(job)
    except Exception:
        tag = tag_for(job)
        tb = traceback.format_exc()
        with open(f"{OUT}/{tag}.error.txt", "w") as fh:
            fh.write(tb)
        return f"{tag:24s} FAILED  ({tb.strip().splitlines()[-1]})"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    stage1()
    jobs = [(b, D, sh) for b in BANDS for D in DELAYS for sh in S_HEMI]
    with Pool(processes=min(len(jobs), N_PROC)) as pool:
        for msg in pool.imap_unordered(run_one, jobs):
            print(f"{time.strftime('%H:%M:%S')}  {msg}", flush=True)
    print("all done", flush=True)
