"""Years until the ice is lost after a step from F0 to F1 near F_w.

F_w is estimated from the phase-sweep ramp; some F1 values are a bit
below the estimate.

    screen -S window
    python3 run_window.py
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

F0 = 5.0               # as in run_delay.py
SPINUP_YEARS = 3000
T_MAX = 10000
T_AFTER = 100          # years to keep running after the ice is lost

# F1 = F_w_est + offset
OFFSETS = [-0.3, -0.2, -0.1, 0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]

N_PROC = 60
OUT = "data/window_s1_000"
SPIN = f"{OUT}/spinup.npz"
PER_YEAR = int(round(1.0 / DT))

BASE = DEFAULT.replace(N_x=N_X, dt=DT, S1=S1, A=A, Ds=DS, Dd=DD)


def estimate_F_w(edge="ice_edge_a", frac=0.2, F_skip=-8.0):
    """F_w from the phase-sweep ramp (same method as Fig. 3)."""
    d, _ = load_run(f"data/phase/s1_{S1:05.1f}_dd{DD:.2f}.npz")
    m = d["up_ctrl"] >= F_skip
    F = d["up_ctrl"][m]
    xd = np.interp(d["up_ctrl"], d["down_ctrl"][::-1],
                   d[f"down_{edge}"][::-1])
    sep = np.abs(d[f"up_{edge}"] - xd)[m]
    i = int(sep.argmax())
    level = frac * sep[i]
    b = np.where(sep[i:] < level)[0]
    j = i + b[0] if b.size else len(sep) - 1
    if j - 1 < i or sep[j] == sep[j - 1]:
        return float(F[j])
    return float(F[j] + (level - sep[j]) / (sep[j - 1] - sep[j])
                 * (F[j - 1] - F[j]))


def one_year(st, Ts, Td, F, t):
    """One year; returns the state and annual means."""
    g, p = st.grid, st.p
    ea = eo = Tsp = Tdp = 0.0
    for _ in range(PER_YEAR):
        Ts, Td = st.step(Ts, Td, F, t)
        t += DT
        o, a = ice_edges(Ts, p, g)
        ea += a
        eo += o
        Tsp += Ts[-1]
        Tdp += Td[-1]
    n = PER_YEAR
    return Ts, Td, t, ea / n, eo / n, Tsp / n, Tdp / n


def spinup():
    if os.path.exists(SPIN):
        z = np.load(SPIN)
        return z["Ts"], z["Td"], float(z["t"]), float(z["edge_cold"])
    t0 = time.time()
    st = Stepper(BASE, CASE_BOTH)
    Ts, Td = initial_state(BASE, "cold", grid=st.grid)
    t = 0.0
    for _ in range(SPINUP_YEARS):
        Ts, Td, t, ea, _, _, _ = one_year(st, Ts, Td, F0, t)
    np.savez(SPIN, Ts=Ts, Td=Td, t=t, edge_cold=ea)
    print(f"spinup at F0={F0}: cold edge {ea:.2f} N "
          f"({(time.time() - t0) / 60:.1f} min)", flush=True)
    return Ts, Td, t, ea


def tag_for(F1):
    return f"F{F1:.3f}"


def _run_one(job):
    F1, F_w_est = job
    tag = tag_for(F1)
    path = f"{OUT}/{tag}.npz"
    if os.path.exists(path):
        return f"{tag}  already done"

    t0 = time.time()
    z = np.load(SPIN)
    Ts, Td, t = z["Ts"].copy(), z["Td"].copy(), float(z["t"])
    crit = 0.5 * (float(z["edge_cold"]) + 90.0)

    st = Stepper(BASE, CASE_BOTH)
    ser = {k: [] for k in ("edge_a", "edge_o", "Ts_pole", "Td_pole")}
    year_lost = -1
    for yr in range(1, T_MAX + 1):
        Ts, Td, t, ea, eo, tsp, tdp = one_year(st, Ts, Td, F1, t)
        ser["edge_a"].append(ea)
        ser["edge_o"].append(eo)
        ser["Ts_pole"].append(tsp)
        ser["Td_pole"].append(tdp)
        if year_lost < 0 and ea > crit:
            year_lost = yr
        if year_lost > 0 and yr >= year_lost + T_AFTER:
            break

    arrays = {k: np.array(v) for k, v in ser.items()}
    arrays["years"] = np.arange(1, len(arrays["edge_a"]) + 1)
    save_run(path, arrays, BASE, CASE_BOTH, F0=F0, F1=F1,
             F_w_est=F_w_est, overshoot_est=F1 - F_w_est,
             criterion=crit, year_lost=year_lost)

    lost = f"{year_lost:6d} yr" if year_lost > 0 else f"not by {T_MAX} yr"
    return (f"{tag}  overshoot {F1 - F_w_est:+.3f}  ice lost: {lost}  "
            f"({(time.time() - t0) / 60:5.1f} min)")


def run_one(job):
    try:
        return _run_one(job)
    except Exception:
        tag = tag_for(job[0])
        tb = traceback.format_exc()
        with open(f"{OUT}/{tag}.error.txt", "w") as fh:
            fh.write(tb)
        return f"{tag}  FAILED  ({tb.strip().splitlines()[-1]})"


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    F_w_est = estimate_F_w()
    F1s = [round(F_w_est + o, 3) for o in OFFSETS]
    print(f"S1={S1}  Dd={DD}  F0={F0}  dt={DT}\n"
          f"F_w estimate from ramp: {F_w_est:.3f} W m-2\n"
          f"F1 values: {F1s}", flush=True)
    if min(F1s) <= F0:
        raise SystemExit("some F1 values are not above F0")

    spinup()

    jobs = [(F1, F_w_est) for F1 in F1s]
    t0 = time.time()
    with Pool(processes=min(len(jobs), N_PROC)) as pool:
        for n, msg in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"{time.strftime('%H:%M:%S')}  [{n:2d}/{len(jobs)}]  {msg}",
                  flush=True)
    print(f"\nall done in {(time.time() - t0) / 3600:.2f} h", flush=True)
