"""Convergence of the thresholds in dt and N_x.

    screen -S conv ; python3 run_convergence.py
"""

import time

import numpy as np

from params import DEFAULT, CASE_BOTH
from grid import Grid
from ramp import hysteresis_F, hysteresis_SRM
from thresholds import loop_width

# durations in years, step counts scale with 1/dt
SPINUP_YEARS = 3000
RAMP_YEARS = 15000
SAVE_YEARS = 10

print(f"tau_fast_free = {DEFAULT.tau_fast_free:.3f} yr")
print(f"tau_fast_cov  = {DEFAULT.tau_fast_cov:.3f} yr")
print(f"tau_slow      = {DEFAULT.tau_slow:.1f} yr\n")


def steps(dt):
    return (int(round(SPINUP_YEARS / dt)),
            int(round(RAMP_YEARS / dt)),
            max(1, int(round(SAVE_YEARS / dt))))


# dt, SRM ramp
print("=== dt convergence: SRM ramp, F=8, polar, N_x=720 ===", flush=True)
print(f"{'dt':>6} {'up':>8} {'down':>8} {'dSRM':>8} {'loops':>6} {'secs':>6}")

ref = None
for dt in [1.0, 0.5, 0.25, 0.125]:
    ns, nr, se = steps(dt)
    p = DEFAULT.replace(N_x=720, dt=dt, sai_pattern="polar")
    t0 = time.time()
    up, down = hysteresis_SRM(p, CASE_BOTH, F_fixed=8.0,
                              n_spinup=ns, n_ramp=nr, save_every=se)
    d = {f"up_{k}": v for k, v in up.items()}
    d.update({f"down_{k}": v for k, v in down.items()})
    r = loop_width(d, Grid(720))
    if ref is None:
        ref = r["width"]
    err = abs(r["width"] - ref) / ref * 100 if np.isfinite(r["width"]) else np.nan
    print(f"{dt:>6.3f} {r['up']:>8.3f} {r['down']:>8.3f} {r['width']:>8.3f} "
          f"{r['n_loops']:>6d} {time.time()-t0:>6.0f}   ({err:.1f}% vs dt=1)",
          flush=True)


# dt, F ramp
print("\n=== dt convergence: GHG ramp, case 3, default, N_x=720 ===",
      flush=True)
print(f"{'dt':>6} {'F_w':>8} {'F_c':>8} {'dF':>8} {'jumps':>7} {'secs':>6}")

for dt in [1.0, 0.5, 0.25, 0.125]:
    ns, nr, se = steps(dt)
    p = DEFAULT.replace(N_x=720, dt=dt)
    t0 = time.time()
    up, down = hysteresis_F(p, CASE_BOTH, F_min=0.0, F_max=10.0,
                            n_spinup=ns, n_ramp=nr, save_every=se)
    d = {f"up_{k}": v for k, v in up.items()}
    d.update({f"down_{k}": v for k, v in down.items()})
    r = loop_width(d, Grid(720))
    print(f"{dt:>6.3f} {r['up']:>8.3f} {r['down']:>8.3f} {r['width']:>8.3f} "
          f"{len(r['up_all'])}/{len(r['down_all']):<4} "
          f"{time.time()-t0:>6.0f}", flush=True)


# N_x, SRM ramp
print("\n=== N_x convergence: SRM ramp, F=8, polar, dt=0.5 ===", flush=True)
print(f"{'N_x':>6} {'up':>8} {'down':>8} {'dSRM':>8} {'loops':>6} {'secs':>6}")

ns, nr, se = steps(0.5)
for N in [360, 720, 1440]:
    p = DEFAULT.replace(N_x=N, dt=0.5, sai_pattern="polar")
    t0 = time.time()
    up, down = hysteresis_SRM(p, CASE_BOTH, F_fixed=8.0,
                              n_spinup=ns, n_ramp=nr, save_every=se)
    d = {f"up_{k}": v for k, v in up.items()}
    d.update({f"down_{k}": v for k, v in down.items()})
    r = loop_width(d, Grid(N))
    print(f"{N:>6d} {r['up']:>8.3f} {r['down']:>8.3f} {r['width']:>8.3f} "
          f"{r['n_loops']:>6d} {time.time()-t0:>6.0f}", flush=True)

print("\ndone", flush=True)
