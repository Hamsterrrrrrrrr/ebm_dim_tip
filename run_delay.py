"""Constant dimming switched on D years after a step from F0 to F1.

Stage 1: spin up at F0, step to F1 and run without dimming, saving the
state at each delay. Stage 2: from each saved state, run with dimming
s = frac * (band's restoration threshold) for T_POST years.

    screen -S delay
    python3 run_delay.py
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

F0 = 5.0              # starting forcing, below F_w (cold branch)
F1 = 6.0              # forcing after the step, beyond F_w
SPINUP_YEARS = 3000
T_WARM = 3000         # no-dimming trajectory after the step
T_POST = 3000         # integration after dimming is switched on

DELAYS = [1, 5, 10, 20, 50, 55, 60, 65, 70, 75, 80, 90, 100, 200, 500, 1000]


BANDS = ["b00_30", "b30_60", "b60_90", "b00_90"]

# fraction of each band's restoration threshold
FRACS = [0.10, 0.15, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32,
         0.34, 0.37, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80, 0.85, 0.90,
         0.92, 0.94, 0.96, 0.98, 1.00, 1.10, 1.25, 1.50]

# annual-mean profiles saved at these years after the start of a segment
SNAP_YEARS = list(range(10, 500, 10)) + list(range(500, 3001, 100))

N_PROC = 60
OUT = "data/delay_s1_000"
TRAJ = f"{OUT}/trajectory.npz"
PER_YEAR = int(round(1.0 / DT))

BASE = DEFAULT.replace(N_x=N_X, dt=DT, S1=S1, A=A, Ds=DS, Dd=DD)


def run_years(st, Ts, Td, F, t, years, snap_years=(), state_years=()):
    """Integrate whole years at fixed F and record annual means.

    The state is also saved at state_years for restarts.
    Returns (Ts, Td, t, arrays, states).
    """
    g, p = st.grid, st.p
    keys = ("edge_a", "edge_o", "Ts_pole", "Td_pole", "Ts_mean", "Td_mean")
    ser = {k: np.empty(years) for k in keys}
    snap_set, state_set = set(snap_years), set(state_years)
    snap_yr, snap_Ts, snap_Td = [], [], []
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
        aTs /= PER_YEAR
        aTd /= PER_YEAR
        ser["edge_a"][yr] = ea / PER_YEAR
        ser["edge_o"][yr] = eo / PER_YEAR
        ser["Ts_pole"][yr] = aTs[-1]
        ser["Td_pole"][yr] = aTd[-1]
        ser["Ts_mean"][yr] = g.mean(aTs)
        ser["Td_mean"][yr] = g.mean(aTd)
        if yr + 1 in snap_set:
            snap_yr.append(yr + 1)
            snap_Ts.append(aTs.copy())
            snap_Td.append(aTd.copy())

    arrays = dict(years=np.arange(1, years + 1), lat=g.lat,
                  snap_years=np.array(snap_yr),
                  snap_Ts=np.array(snap_Ts), snap_Td=np.array(snap_Td),
                  **ser)
    return Ts, Td, t, arrays, states


def area(band):
    lo, hi = (float(v) for v in band[1:].split("_"))
    return np.sin(np.radians(hi)) - np.sin(np.radians(lo))


def restoration_local(band, edge="ice_edge_a", frac=0.2, min_peak=1.0):
    """Restoration threshold (local units) from the SRM ramp run."""
    d, _ = load_run(f"data/srm/s1_{S1:04.0f}_f{F1:04.1f}_{band}.npz")
    C = d["up_ctrl"]
    xd = np.interp(C, d["down_ctrl"][::-1], d[f"down_{edge}"][::-1])
    sep = np.abs(d[f"up_{edge}"] - xd)
    i = int(sep.argmax())
    if sep[i] < min_peak:
        raise RuntimeError(f"no hysteresis loop found for {band}")
    b = np.where(sep[i:] < frac * sep[i])[0]
    return float(C[i + b[0]] if b.size else C[-1])


def stage1():
    if os.path.exists(TRAJ):
        d, meta = load_run(TRAJ)
        return d, meta

    t0 = time.time()
    st = Stepper(BASE, CASE_BOTH)
    Ts, Td = initial_state(BASE, "cold", grid=st.grid)
    Ts, Td, t, spin, _ = run_years(st, Ts, Td, F0, 0.0, SPINUP_YEARS)
    edge_cold = float(spin["edge_a"][-1])
    print(f"spinup at F0={F0}: cold edge {edge_cold:.2f} N "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    Ts, Td, t, arr, states = run_years(st, Ts, Td, F1, t, T_WARM,
                                       snap_years=SNAP_YEARS,
                                       state_years=DELAYS)
    edge_warm = float(arr["edge_a"][-1])
    crit = 0.5 * (edge_cold + edge_warm)

    for D, (a, b, tt) in states.items():
        arr[f"state_Ts_{D}"] = a
        arr[f"state_Td_{D}"] = b
        arr[f"state_t_{D}"] = np.array(tt)
    arr["spin_edge_a"] = spin["edge_a"]

    lost = np.where(arr["edge_a"] > crit)[0]
    year_lost = int(lost[0] + 1) if lost.size else -1
    save_run(TRAJ, arr, BASE, CASE_BOTH, stage="trajectory", F0=F0, F1=F1,
             edge_cold=edge_cold, edge_warm=edge_warm, criterion=crit,
             year_lost=year_lost, delays=DELAYS)

    print(f"warm edge {edge_warm:.2f} N, criterion {crit:.2f} N, ice lost "
          f"after {year_lost if year_lost > 0 else 'never'} yr "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return load_run(TRAJ)


def tag_for(job):
    band, D, f = job
    return f"{band}_D{D:04d}_f{f:.2f}"


def _run_one(job):
    band, D, f = job
    tag = tag_for(job)
    path = f"{OUT}/{tag}.npz"
    if os.path.exists(path):
        return f"{tag:24s} already done"

    t0 = time.time()
    traj, tmeta = load_run(TRAJ)
    crit = tmeta["criterion"]
    Ts = traj[f"state_Ts_{D}"].copy()
    Td = traj[f"state_Td_{D}"].copy()
    t = float(traj[f"state_t_{D}"])

    s_rest = restoration_local(band)
    s = f * s_rest
    p = BASE.replace(sai_pattern=band, sai_magnitude=s)
    st = Stepper(p, CASE_BOTH)

    Ts, Td, t, arr, _ = run_years(st, Ts, Td, F1, t, T_POST,
                                  snap_years=SNAP_YEARS)
    e_end = float(arr["edge_a"][-1])
    kept = bool(e_end < crit)

    save_run(path, arr, p, CASE_BOTH, stage="dimming", band=band, delay=D,
             frac=f, s_local=s, s_hemi=s * area(band), s_rest_local=s_rest,
             F0=F0, F1=F1, criterion=crit, edge_end=e_end, kept=kept)

    return (f"{tag:24s} s={s:7.3f} local ({s * area(band):6.3f} hemi)  "
            f"edge_end={e_end:5.1f}  {'KEPT' if kept else 'lost'}  "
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
    print(f"S1={S1}  Dd={DD}  F {F0} -> {F1}  dt={DT}\n"
          f"delays={DELAYS}\nbands={BANDS}\nfracs={FRACS}", flush=True)

    _, tmeta = stage1()
    gap = tmeta["edge_warm"] - tmeta["edge_cold"]
    if gap < 5.0:
        raise SystemExit(f"cold and warm edges only {gap:.1f} deg apart: "
                         f"F0={F0} may not be on the cold branch, or "
                         f"F1={F1} may not be past F_w")

    jobs = [(b, D, f) for b in BANDS for D in DELAYS for f in FRACS]
    n_proc = min(len(jobs), N_PROC)
    print(f"{len(jobs)} runs on {n_proc} processes", flush=True)
    t0 = time.time()
    with Pool(processes=n_proc) as pool:
        for n, msg in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"{time.strftime('%H:%M:%S')}  [{n:3d}/{len(jobs)}]  {msg}",
                  flush=True)
    print(f"\nall done in {(time.time() - t0) / 3600:.2f} h", flush=True)
