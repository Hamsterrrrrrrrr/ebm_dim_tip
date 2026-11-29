"""GHG ramp experiments: 3 cases x 2 regimes.

    nohup python -u run_ghg.py > data/run_ghg.log 2>&1 &
"""

import time

import numpy as np

from params import REGIMES, CASES
from grid import Grid
from ramp import hysteresis_F
from store import save_hysteresis, save_run

N_X = 720
DT = 1.0
N_SPINUP = 3000
N_RAMP = 15000
SAVE_EVERY = 10
F_MAX = {"default": 10.0, "alt": 25.0}
F_SNAP = 5.0

grid = Grid(N_X)

for regime, base in REGIMES.items():
    for label, cfg in CASES.items():
        p = base.replace(N_x=N_X, dt=DT)
        print(f"\n=== {regime} / {label} ===", flush=True)
        t0 = time.time()

        up, down = hysteresis_F(
            p, cfg, F_min=0.0, F_max=F_MAX[regime],
            n_spinup=N_SPINUP, n_ramp=N_RAMP,
            save_every=SAVE_EVERY, branch="cold", snapshots=True)

        # cold branch from the up leg, warm branch from the down leg
        i_up = int(np.argmin(np.abs(up["snap_ctrl"] - F_SNAP)))
        i_dn = int(np.argmin(np.abs(down["snap_ctrl"] - F_SNAP)))

        Ts_cold, Td_cold = up["snap_Ts"][i_up], up["snap_Td"][i_up]
        Ts_warm, Td_warm = down["snap_Ts"][i_dn], down["snap_Td"][i_dn]

        snap = dict(
            x=grid.x, lat=grid.lat,
            Ts_cold=Ts_cold, Td_cold=Td_cold,
            Ts_warm=Ts_warm, Td_warm=Td_warm,
            F_cold=up["snap_ctrl"][i_up],
            F_warm=down["snap_ctrl"][i_dn],
            pole_cold=Ts_cold[-1], pole_warm=Ts_warm[-1],
        )

        thin = lambda d: {k: v for k, v in d.items()
                          if not k.startswith("snap_")}

        save_hysteresis(f"data/ramp_{regime}_{label}.npz",
                        thin(up), thin(down), p, cfg, axis="F")
        save_run(f"data/snapshot_{regime}_{label}.npz",
                 snap, p, cfg, F_snap=F_SNAP)

        dpole = Ts_warm[-1] - Ts_cold[-1]
        print(f"  {time.time()-t0:.0f}s   "
              f"pole at F={F_SNAP}: cold {Ts_cold[-1]:.2f} C, "
              f"warm {Ts_warm[-1]:.2f} C, diff {dpole:.2f} K", flush=True)

print("\nall done", flush=True)
