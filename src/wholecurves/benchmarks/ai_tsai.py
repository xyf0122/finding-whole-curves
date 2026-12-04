"""Ai and Tsai (2015): spline resampling and iterative circular fitting."""
from scipy.interpolate import CubicSpline
import numpy as np
from .common import FT, _as_xy, _net_turn, _record, kasa_fit
from ..geometry import stations
AI_DEFAULTS = dict(spacing_m=5.0, delta_min_deg=5.0, j_min=3, window_max_m=1000.0, tie_tol_m=0.05, heading_tol_deg=15.0, r_max_m=10000 * FT, defl_min_deg=1.7)

def spline_resample(xy, spacing):
    """Ge et al. (2024) Sec. 3.2(a)-(e): cubic spline through the vertices, re-parameterized by arc length, sampled every `spacing` metres."""
    p = _as_xy(xy)
    s = stations(p)
    if len(p) < 3:
        n = max(int(np.ceil(s[-1] / spacing)), 1)
        t = np.linspace(0.0, s[-1], n + 1)
        return (np.c_[np.interp(t, s, p[:, 0]), np.interp(t, s, p[:, 1])], t)
    cs = CubicSpline(s, p, bc_type='natural')
    fine = np.linspace(0.0, s[-1], max(20 * int(np.ceil(s[-1] / spacing)), 2 * len(p)) + 1)
    q = cs(fine)
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    n = max(int(np.round(arc[-1] / spacing)), 1)
    target = np.linspace(0.0, arc[-1], n + 1)
    t = np.interp(target, arc, fine)
    vertex_arc = np.interp(s, fine, arc)
    return (cs(t), np.interp(target, vertex_arc, s))

def ai_segments(q, *, j_min, j_max, tie_tol_m, start=0, stop=None):
    stop = len(q) - 1 if stop is None else stop
    out = []
    i = start
    while i < stop:
        last = min(j_max, stop - i)
        if last < j_min:
            fit = kasa_fit(q[i:stop + 1]) if stop - i >= 2 else (np.nan, np.nan, np.inf)
            out.append((i, stop, fit))
            break
        errors, fits = _window_errors(q[i:i + last + 1], j_min)
        tied = np.flatnonzero(errors <= errors.min() + tie_tol_m)
        m = int(tied[-1]) + j_min
        out.append((i, i + m, fits[m - j_min]))
        i = i + m + 1
    return out

def _window_errors(w, j_min):
    """E_j and Kasa fits for every window w[0..j], j = j_min..len(w)-1."""
    m = w.mean(axis=0)
    u = w - m
    x, y = (u[:, 0], u[:, 1])
    cols = np.c_[np.ones_like(x), x, y, x * x, x * y, y * y, x ** 3, x * x * y, x * y * y, y ** 3]
    cum = np.cumsum(cols, axis=0)[j_min:]
    n = cum[:, 0]
    ex, ey, exx, exy, eyy, exxx, exxy, exyy, eyyy = (cum[:, k] / n for k in range(1, 10))
    cxx, cxy, cyy = (exx - ex * ex, exy - ex * ey, eyy - ey * ey)
    mxxx = exxx - 3 * ex * exx + 2 * ex ** 3
    myyy = eyyy - 3 * ey * eyy + 2 * ey ** 3
    mxyy = exyy - ex * eyy - 2 * ey * exy + 2 * ex * ey * ey
    mxxy = exxy - ey * exx - 2 * ex * exy + 2 * ey * ex * ex
    gx, gy = (mxxx + mxyy, mxxy + myyy)
    tr, det = (cxx + cyy, cxx * cyy - cxy * cxy)
    disc = np.sqrt(np.maximum(tr * tr / 4 - det, 0.0))
    lmax, lmin = (tr / 2 + disc, np.maximum(tr / 2 - disc, 0.0))
    ok = lmin > 1e-12 * np.maximum(lmax, 1e-300)
    safe = np.where(ok, det, 1.0)
    a = np.where(ok, -(cyy * gx - cxy * gy) / safe, np.nan)
    b = np.where(ok, -(cxx * gy - cxy * gx) / safe, np.nan)
    cx, cy = (ex - a / 2, ey - b / 2)
    r2 = (a * a + b * b) / 4 + tr
    k = np.arange(len(w))
    jj = np.arange(j_min, len(w))
    inside = k[None, :] <= jj[:, None]
    dist_mean = np.hypot(x[None, :] - ex[:, None], y[None, :] - ey[:, None])
    extent = np.where(inside, dist_mean, 0.0).max(axis=1)
    r = np.where(ok & (r2 > 0), np.sqrt(np.where(ok & (r2 > 0), r2, 0.0)), np.inf)
    r = np.where(r > 10000.0 * extent, np.inf, r)
    ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    nx, ny = (-np.sin(ang), np.cos(ang))
    line_res = np.abs((x[None, :] - ex[:, None]) * nx[:, None] + (y[None, :] - ey[:, None]) * ny[:, None])
    line_sum = np.where(inside, line_res, 0.0).sum(axis=1)
    res = line_res
    circle = np.isfinite(r)
    if circle.any():
        d = np.hypot(x[None, :] - cx[circle, None], y[None, :] - cy[circle, None])
        circ_res = np.abs(d - r[circle, None])
        better = np.where(inside[circle], circ_res, 0.0).sum(axis=1) < line_sum[circle]
        idx = np.flatnonzero(circle)
        res = line_res.copy()
        res[idx[better]] = circ_res[better]
        r[idx[~better]] = np.inf
    errors = np.where(inside, res, 0.0).sum(axis=1) / jj
    fits = [(float(c0 + m[0]), float(c1 + m[1]), float(c2)) if np.isfinite(c2) else (np.nan, np.nan, np.inf) for c0, c1, c2 in zip(cx, cy, r)]
    return (errors, fits)

def _heading(q, a, b):
    d = q[b] - q[a]
    return float(np.arctan2(d[1], d[0]))

def ai_records(xy, route_id='route', **params):
    cfg = dict(AI_DEFAULTS, **params)
    p = _as_xy(xy)
    if len(p) < 2:
        return []
    q, qs = spline_resample(p, cfg['spacing_m'])
    if len(q) < 4:
        return []
    base = stations(p)
    j_max = max(cfg['j_min'] + 1, int(round(cfg['window_max_m'] / cfg['spacing_m'])))
    tol = np.deg2rad(cfg['heading_tol_deg'])
    thr = np.deg2rad(cfg['delta_min_deg'])

    def classify(a, b, fit):
        length = cfg['spacing_m'] * (b - a)
        r = fit[2]
        delta = 0.0 if not np.isfinite(r) else length / r
        sign = np.sign(_net_turn(q[a:b + 1])) or 1.0
        return dict(a=a, b=b, fit=fit, delta=float(sign * delta), curved=bool(delta > thr))
    segments = []
    for a, b, fit in ai_segments(q, j_min=cfg['j_min'], j_max=j_max, tie_tol_m=cfg['tie_tol_m']):
        seg = classify(a, b, fit)
        if seg['curved'] and b - a >= 2 * (cfg['j_min'] + 1):
            change = np.angle(np.exp(1j * (_heading(q, b - 1, b) - _heading(q, a, a + 1))))
            if abs(abs(change) - abs(seg['delta'])) > tol:
                half = max(cfg['j_min'] + 1, (b - a) // 2)
                parts = ai_segments(q, j_min=cfg['j_min'], j_max=half, tie_tol_m=cfg['tie_tol_m'], start=a, stop=b)
                segments.extend((classify(*part) for part in parts))
                continue
        segments.append(seg)
    runs = []
    for seg in segments:
        if not seg['curved']:
            runs.append(None)
            continue
        prev = runs[-1] if runs else None
        if prev is not None and np.sign(prev[-1]['delta']) == np.sign(seg['delta']):
            prev.append(seg)
        else:
            runs.append([seg])
    records = []
    section = 0
    for k, run in enumerate(runs):
        if run is None:
            continue
        if k == 0 or runs[k - 1] is None:
            section += 1
        a, b = (run[0]['a'], run[-1]['b'])
        fit = kasa_fit(q[a:b + 1]) if len(run) > 1 else run[0]['fit']
        delta = float(sum((r['delta'] for r in run)))
        radius = fit[2]
        if not (np.isfinite(radius) and radius <= cfg['r_max_m'] and (abs(np.rad2deg(delta)) >= cfg['defl_min_deg'])):
            continue
        ends = [np.array([np.interp(v, base, p[:, 0]), np.interp(v, base, p[:, 1])]) for v in (qs[a], qs[b])]
        records.append(_record('ai', route_id, len(records), qs[a], qs[b], ends[0], ends[1], np.sign(delta), delta, radius, qs[b] - qs[a], ['published-method reimplementation', 'spiral update not applied'], dict(method='Ai-Tsai 2015 / Ge 2024', segments=len(run), segment_center_angles_deg=[float(np.rad2deg(r['delta'])) for r in run], parameters={k: float(v) for k, v in cfg.items()}, curve_type='simple' if len(run) == 1 else 'compound', resampled_range=[int(a), int(b)]), 'ai_section' + str(section)))
    return records
