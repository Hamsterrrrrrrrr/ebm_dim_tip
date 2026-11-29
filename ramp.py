"""Spinup, ramps and hysteresis experiments."""

import numpy as np

import physics as phys
from stepper import Stepper, initial_state


def ice_edges(Ts, p, grid):
    """Ice-line latitudes (deg N) for Tf_o and Tf_a.

    90 means ice-free everywhere, 0 means ice everywhere.
    """
    out = []
    for Tf in (p.Tf_o, p.Tf_a):
        n = int(np.count_nonzero(Ts > Tf))
        if n == 0:
            out.append(0.0)
        elif n == grid.N_x:
            out.append(90.0)
        else:
            out.append(float(grid.lat[n - 1]))
    return out[0], out[1]


def ramp(stepper, Ts, Td, axis, start, end, n_steps, t0=0.0,
         save_every=10, n_snapshots=0, F_fixed=None):
    """Ramp F (axis='F') or dimming at F_fixed (axis='SRM') linearly.

    Output is averaged over each save_every interval, so the seasonal
    swing of the ice edge is not picked up as a jump. For seasonal runs
    save_every should be a whole number of years.
    """
    g = stepper.grid
    if axis not in ("F", "SRM"):
        raise ValueError("axis must be 'F' or 'SRM'")
    if axis == "SRM" and F_fixed is None:
        raise ValueError("axis='SRM' needs F_fixed")

    dt = stepper.p.dt
    t = t0

    ctrl, Ts_p, Td_p, xo, xa = [], [], [], [], []
    snaps_Ts, snaps_Td, snaps_ctrl = [], [], []

    acc = np.zeros(5)
    n_acc = 0

    for n in range(n_steps):
        val = start + (end - start) * n / max(n_steps - 1, 1)
        if axis == "F":
            Ts, Td = stepper.step(Ts, Td, val, t)
        else:
            stepper.set_dimming(val)
            Ts, Td = stepper.step(Ts, Td, F_fixed, t)
        t += dt

        a, b = ice_edges(Ts, stepper.p, g)
        acc += (val, Ts[-1], Td[-1], a, b)
        n_acc += 1

        if (n + 1) % save_every == 0:
            m = acc / n_acc
            ctrl.append(m[0]); Ts_p.append(m[1]); Td_p.append(m[2])
            xo.append(m[3]); xa.append(m[4])
            acc[:] = 0.0
            n_acc = 0
            if n_snapshots:
                snaps_Ts.append(Ts.copy())
                snaps_Td.append(Td.copy())
                snaps_ctrl.append(val)

    stepper._check_monotonic(Ts)

    out = dict(
        ctrl=np.array(ctrl),
        Ts_pole=np.array(Ts_p),
        Td_pole=np.array(Td_p),
        ice_edge_o=np.array(xo),
        ice_edge_a=np.array(xa),
    )
    if n_snapshots:
        out["snap_ctrl"] = np.array(snaps_ctrl)
        out["snap_Ts"] = np.array(snaps_Ts)
        out["snap_Td"] = np.array(snaps_Td)
    return out, Ts, Td, t


def hysteresis_F(p, cfg, F_min=0.0, F_max=10.0, n_spinup=3000,
                 n_ramp=15000, save_every=10, branch="cold",
                 snapshots=False, log=None):
    """Ramp F up then back down. Returns (up, down).

    n_spinup and n_ramp are in steps. log, if given, is called with a
    progress message at the start of each phase.
    """
    say = log if log is not None else (lambda msg: None)

    st = Stepper(p, cfg)
    Ts, Td = initial_state(p, branch, grid=st.grid)

    say(f"spinup at F={F_min:g}")
    Ts, Td, t = st.run(Ts, Td, F_min, n_spinup, t0=0.0, check=False)

    say(f"ramp up {F_min:g}->{F_max:g}  (cache {st.cache_size})")
    up, Ts, Td, t = ramp(st, Ts, Td, "F", F_min, F_max, n_ramp, t0=t,
                         save_every=save_every, n_snapshots=snapshots)

    say(f"spinup at F={F_max:g}  (cache {st.cache_size}, "
        f"pole reached={bool(up['ice_edge_o'][-1] >= 89.99)})")
    Ts, Td, t = st.run(Ts, Td, F_max, n_spinup, t0=t, check=False)

    say(f"ramp down {F_max:g}->{F_min:g}  (cache {st.cache_size})")
    down, Ts, Td, t = ramp(st, Ts, Td, "F", F_max, F_min, n_ramp, t0=t,
                           save_every=save_every, n_snapshots=snapshots)

    say(f"integration finished  (cache {st.cache_size})")
    return up, down


def hysteresis_SRM(p, cfg, F_fixed, srm_max=30.0, n_spinup=3000,
                   n_ramp=15000, save_every=10, branch="cold",
                   snapshots=False):
    """At fixed F, ramp dimming up then back down. Returns (up, down).

    The up leg gives the restoration threshold, the down leg the
    maintenance threshold.
    """
    st = Stepper(p.replace(sai_magnitude=0.0), cfg)
    Ts, Td = initial_state(p, branch, grid=st.grid)

    st.set_dimming(0.0)
    Ts, Td, t = st.run(Ts, Td, F_fixed, n_spinup, t0=0.0, check=False)
    up, Ts, Td, t = ramp(st, Ts, Td, "SRM", 0.0, srm_max, n_ramp, t0=t,
                         save_every=save_every, n_snapshots=snapshots,
                         F_fixed=F_fixed)

    st.set_dimming(srm_max)
    Ts, Td, t = st.run(Ts, Td, F_fixed, n_spinup, t0=t, check=False)
    down, Ts, Td, t = ramp(st, Ts, Td, "SRM", srm_max, 0.0, n_ramp, t0=t,
                           save_every=save_every, n_snapshots=snapshots,
                           F_fixed=F_fixed)

    return up, down
