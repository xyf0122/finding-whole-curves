"""Circle fits and record helpers shared by the benchmark implementations."""
import numpy as np
from ..geometry import turning_angles
from ..records import Record
FT = 0.3048
CERTIFICATE = 'none; published empirical baseline'

def _as_xy(xy):
    p = np.asarray(xy, float)
    if p.ndim != 2 or p.shape[1] != 2 or (not np.isfinite(p).all()):
        raise ValueError('finite Nx2 coordinates required')
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0]
    return p[keep]

def kasa_fit(points):
    q = np.asarray(points, float)
    m = q.mean(axis=0)
    u = q - m
    extent = float(np.max(np.linalg.norm(u, axis=1))) if len(u) else 0.0
    if len(q) < 3 or extent <= 0:
        return (np.nan, np.nan, np.inf)
    sv = np.linalg.svd(u, compute_uv=False)
    if sv[-1] <= 1e-06 * sv[0]:
        return (np.nan, np.nan, np.inf)
    a = np.c_[u, np.ones(len(u))]
    rhs = -(u * u).sum(axis=1)
    sol, *_ = np.linalg.lstsq(a, rhs, rcond=None)
    cx, cy = (-sol[0] / 2, -sol[1] / 2)
    r2 = cx * cx + cy * cy - sol[2]
    if not np.isfinite(r2) or r2 <= 0:
        return (np.nan, np.nan, np.inf)
    r = float(np.sqrt(r2))
    if r > 10000.0 * extent:
        return (np.nan, np.nan, np.inf)
    fit = (float(cx + m[0]), float(cy + m[1]), r)
    line = (np.nan, np.nan, np.inf)
    if np.sum(_circle_residuals(q, line)) <= np.sum(_circle_residuals(q, fit)):
        return line
    return fit

def _circle_residuals(points, fit):
    """Unsigned geometric residuals |d_k - R|; line residuals when R = inf."""
    q = np.asarray(points, float)
    cx, cy, r = fit
    if np.isfinite(r):
        return np.abs(np.hypot(q[:, 0] - cx, q[:, 1] - cy) - r)
    u = q - q.mean(axis=0)
    _, _, vt = np.linalg.svd(u, full_matrices=False)
    return np.abs(u @ vt[-1])

def _net_turn(p):
    """Signed net heading change (rad, left/CCW positive) along a polyline."""
    return float(np.sum(turning_angles(p))) if len(p) >= 3 else 0.0

def _record(method, route_id, n, s0, s1, xy0, xy1, turn, delta, radius, length, flags, diagnostics, cluster):
    return Record(str(route_id), cluster, method + str(n), 'curve', float(s0), float(s1), pc_xy=tuple(map(float, xy0)), pt_xy=tuple(map(float, xy1)), turn=int(turn), delta=None if delta is None else float(delta), radius=None if radius is None or not np.isfinite(radius) else float(radius), length=float(length), tag=TAGS[method], certificate_rule=CERTIFICATE, intervals={}, standard_errors={}, flags=list(flags), fit_diagnostics=dict(diagnostics))
TAGS = dict(ai='Ai-Tsai iterative circular regression (Ai & Tsai 2015; Ge et al. 2024)', roca='ROCA naive Bayes (Bil et al. 2018; Andrasik & Bil 2016)', bej='Dynamic deflection threshold (Bejleri et al. 2021)')

def _runs(mask):
    out = []
    i = 0
    n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out
