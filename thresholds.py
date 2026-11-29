"""Tipping thresholds from ramp trajectories.

Thresholds come from jumps in the ice-edge latitude. crossing_thresholds
(polar temperature crossing a level) only works in the alternative
regime; in the default regime the pole stays ice-covered and the fold
happens at mid-latitudes.
"""

import numpy as np

SENTINEL_HI = 89.999   # ice_edges returns 90 for "ice-free everywhere"
SENTINEL_LO = 0.001    # and 0 for "ice everywhere"


def find_jumps(ctrl, edge_deg, grid, min_cells=3, merge_gap=2):
    """Jumps in an ice-edge trajectory, counted in grid cells.

    min_cells is the cutoff at N_x = 720 and is scaled with N_x (never
    below 2). Hits within merge_gap steps are merged into one jump.
    Returns a list of (ctrl, size_deg, n_cells).
    """
    y = np.asarray(edge_deg, dtype=float)
    ctrl = np.asarray(ctrl, dtype=float)
    if y.size < 3:
        return []

    idx = np.clip(np.searchsorted(grid.lat, y), 0, grid.N_x - 1)
    steps = np.abs(np.diff(idx))

    floor = max(2, int(round(min_cells * grid.N_x / 720)))
    hits = np.where(steps >= floor)[0]
    if hits.size == 0:
        return []

    groups, cur = [], [hits[0]]
    for i in hits[1:]:
        if i - cur[-1] <= merge_gap:
            cur.append(i)
        else:
            groups.append(cur)
            cur = [i]
    groups.append(cur)

    out = []
    for gr in groups:
        i0, i1 = gr[0], gr[-1] + 1
        out.append((float(0.5 * (ctrl[i0] + ctrl[i1])),
                    float(y[i1] - y[i0]),
                    int(abs(idx[i1] - idx[i0]))))
    return out


def hysteresis_thresholds(d, prefix_up="up", prefix_down="down",
                          edge="ice_edge_o", n_sigma=8.0, min_deg=1.0,
                          merge_gap=3, grid=None, min_cells=4):
    """Largest jump on each leg and the loop width.

    width is nan (not 0) if either leg has no jump. All jumps are kept
    in up_all / down_all.
    """
    kw = dict(n_sigma=n_sigma, min_deg=min_deg, merge_gap=merge_gap,
              grid=grid, min_cells=min_cells)
    up = find_jumps(d[f"{prefix_up}_ctrl"], d[f"{prefix_up}_{edge}"], **kw)
    dn = find_jumps(d[f"{prefix_down}_ctrl"], d[f"{prefix_down}_{edge}"], **kw)

    def biggest(js):
        if not js:
            return np.nan, np.nan
        loc, size = max(js, key=lambda t: abs(t[1]))
        return loc, size

    up_loc, up_size = biggest(up)
    dn_loc, dn_size = biggest(dn)

    width = (abs(up_loc - dn_loc)
             if np.isfinite(up_loc) and np.isfinite(dn_loc) else np.nan)

    return dict(
        up=up_loc, down=dn_loc, width=width,
        up_size=up_size, down_size=dn_size,
        n_up=len(up), n_down=len(dn),
        up_all=up, down_all=dn,
    )


def is_cascade(t, min_size=1.0):
    """True if either leg has more than one jump of at least min_size."""
    big_up = [j for j in t["up_all"] if abs(j[1]) >= min_size]
    big_dn = [j for j in t["down_all"] if abs(j[1]) >= min_size]
    return len(big_up) > 1 or len(big_dn) > 1


def crossing_thresholds(d, p, prefix_up="up", prefix_down="down",
                        var="Ts_pole", level=None):
    """Thresholds where var crosses level (default Tf_o).

    Only useful in the alternative regime, where the pole flips.
    """
    if level is None:
        level = p.Tf_o

    def cross(ctrl, y):
        y = np.asarray(y, dtype=float)
        ctrl = np.asarray(ctrl, dtype=float)
        s = np.sign(y - level)
        idx = np.where(s[:-1] * s[1:] < 0)[0]
        if idx.size == 0:
            return np.nan
        i = idx[0]
        y0, y1 = y[i], y[i + 1]
        f = (level - y0) / (y1 - y0)
        return float(ctrl[i] + f * (ctrl[i + 1] - ctrl[i]))

    up_loc = cross(d[f"{prefix_up}_ctrl"], d[f"{prefix_up}_{var}"])
    dn_loc = cross(d[f"{prefix_down}_ctrl"], d[f"{prefix_down}_{var}"])

    width = (abs(up_loc - dn_loc)
             if np.isfinite(up_loc) and np.isfinite(dn_loc) else np.nan)

    return dict(up=up_loc, down=dn_loc, width=width, level=level)


def summarize(paths, loader, edge="ice_edge_o", **kw):
    """hysteresis_thresholds for each file in paths (label -> path)."""
    out = {}
    for label, path in paths.items():
        arrays, meta = loader(path)
        t = hysteresis_thresholds(arrays, edge=edge, **kw)
        t["meta"] = meta
        out[label] = t
    return out


def plot_detection(ax, d, t, prefix_up="up", prefix_down="down",
                   edge="ice_edge_o", color="k"):
    """Both legs, with all detected jumps (thin) and the fold (thick)."""
    ax.plot(d[f"{prefix_up}_ctrl"], d[f"{prefix_up}_{edge}"],
            "-", color=color, lw=2)
    ax.plot(d[f"{prefix_down}_ctrl"], d[f"{prefix_down}_{edge}"],
            "--", color=color, lw=2)
    for loc, _ in t["up_all"]:
        ax.axvline(loc, color="k", lw=0.6, alpha=0.3)
    for loc, _ in t["down_all"]:
        ax.axvline(loc, color="k", lw=0.6, alpha=0.3, ls=":")
    if np.isfinite(t["up"]):
        ax.axvline(t["up"], color="k", lw=1.8)
    if np.isfinite(t["down"]):
        ax.axvline(t["down"], color="k", lw=1.8, ls=":")
    return ax


def pair_jumps(up_jumps, down_jumps, min_sep=1.0):
    """Pair up/down jumps (largest first, nearest ctrl) into loops.

    Pairs closer than min_sep are dropped. Sorted by width, descending.
    """
    ups = sorted(up_jumps, key=lambda t: -abs(t[1]))
    dns = list(down_jumps)
    pairs = []
    for u_loc, u_size, u_n in ups:
        if not dns:
            break
        j = min(range(len(dns)), key=lambda i: abs(dns[i][0] - u_loc))
        d_loc, d_size, d_n = dns.pop(j)
        w = abs(u_loc - d_loc)
        if w >= min_sep:
            pairs.append(dict(up=u_loc, down=d_loc, width=w,
                              up_size=u_size, down_size=d_size,
                              up_cells=u_n, down_cells=d_n))
    return sorted(pairs, key=lambda p: -p["width"])


def loop_width(d, grid, prefix_up="up", prefix_down="down",
               edge="ice_edge_o", min_sep=1.0, **kw):
    """Loop width from the widest jump pair; nan if there is none."""
    up = find_jumps(d[f"{prefix_up}_ctrl"], d[f"{prefix_up}_{edge}"],
                    grid, **kw)
    dn = find_jumps(d[f"{prefix_down}_ctrl"], d[f"{prefix_down}_{edge}"],
                    grid, **kw)
    pairs = pair_jumps(up, dn, min_sep=min_sep)
    return dict(
        width=pairs[0]["width"] if pairs else np.nan,
        up=pairs[0]["up"] if pairs else np.nan,
        down=pairs[0]["down"] if pairs else np.nan,
        n_loops=len(pairs),
        pairs=pairs,
        up_all=up, down_all=dn,
    )
