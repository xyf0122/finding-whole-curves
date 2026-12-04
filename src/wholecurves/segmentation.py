"""Curve segmentation in the heading domain and the calibrated deflection interval (Sections 3.2 and 3.3)."""
from copy import deepcopy
from dataclasses import replace
from scipy.linalg import solveh_banded
import numpy as np
from . import recurrences as _recurrences
from .geometry import stations
from .records import Record
DEFAULT = dict(penalty=1.0, tangent_slope=1 / 5000, minimum_length=40.0)
TAG = 'measured, calibrated (conformal calibration)'

def heading_covariance(xy, noise, *, _stations=None):
    """Local small-error MA(1) headings: white vertex errors + BM increments."""
    edge = np.diff(xy, axis=0)
    c = np.linalg.norm(edge, axis=1)
    if np.any(c <= 0):
        raise ValueError('distinct retained vertices required')
    e = {} if noise is None else noise.estimates
    sw = float(e.get('sigma_w') or 0.0)
    k = float(e.get('kappa') or 0.0)
    theta = np.unwrap(np.arctan2(edge[:, 1], edge[:, 0]))
    diagonal = 2 * sw ** 2 / c ** 2 + 2 * k / c
    diagonal = np.maximum(diagonal, 1e-12)
    off = -sw ** 2 * np.cos(np.diff(theta)) / (c[:-1] * c[1:])
    s = stations(xy) if _stations is None else _stations
    return ((s[:-1] + s[1:]) / 2, theta, diagonal, off)

def linear_partition(x, y, variance, penalty, active_limit=128):
    """Bounded-active-set PELT linear proposals, then a continuous spline."""
    n = len(x)
    if n < 3:
        return (np.array([0, n]), np.array([x[0], x[-1]]), np.array([y[0], y[-1]]))
    x = x - x[0]
    w = 1 / variance
    sums = np.vstack([np.r_[0.0, np.cumsum(v)] for v in (w, w * x, w * x * x, w * y, w * x * y, w * y * y)])
    parent = None
    if isinstance(active_limit, (int, np.integer)) and active_limit >= 1 and isinstance(penalty, (int, float, np.integer, np.float64)) and (sums.dtype == np.float64) and np.isfinite(sums).all() and np.isfinite(penalty):
        kernels = _recurrences.compiled()
        if kernels is not None:
            parents, valid = kernels.pelt_parents(sums, float(penalty), int(min(n, active_limit)))
            if valid:
                parent = parents
    if parent is None:
        parent = _pelt_parents_numpy(sums, penalty, active_limit)
    ends = [n]
    end = n
    while end > 0:
        end = int(parent[end])
        ends.append(end)
    cuts = np.array(ends[::-1])
    knots = np.r_[x[0], [(x[i - 1] + x[i]) / 2 for i in cuts[1:-1]], x[-1]]
    return (cuts, knots, spline_refit(x, y, variance, knots))

def _pelt_parents_numpy(sums, penalty, active_limit):
    """Original bounded-active-set updates, including NumPy's nonfinite behavior."""
    n = sums.shape[1] - 1
    F = np.full(n + 1, np.inf)
    F[0] = -penalty
    parent = np.zeros(n + 1, int)
    active = [0]
    for end in range(2, n + 1):
        if end >= 4:
            active.append(end - 2)
        ids = np.array(active, int)
        W, X, XX, Y, XY, YY = sums[:, end, None] - sums[:, ids]
        det = np.maximum(W * XX - X * X, 1e-30)
        cost = np.maximum(0.0, YY - (XX * Y * Y - 2 * X * Y * XY + W * XY * XY) / det)
        objective = F[ids] + cost
        best = int(np.argmin(objective))
        F[end] = objective[best] + penalty
        parent[end] = ids[best]
        keep = ids[objective <= F[end] + 1e-10]
        if len(keep) > active_limit:
            keep = ids[np.argsort(objective, kind='stable')[:active_limit]]
        active = list(keep)
    return parent

def spline_refit(x, y, variance, knots, flat=None):
    """Continuous spline WLS; adjacent nodes tied on operational tangents."""
    flat = np.zeros(len(knots) - 1, bool) if flat is None else np.asarray(flat, bool)
    group = np.r_[0, np.cumsum(~flat)]
    size = group[-1] + 1
    index = np.clip(np.searchsorted(knots, x, side='right') - 1, 0, len(knots) - 2)
    u = (x - knots[index]) / np.maximum(knots[index + 1] - knots[index], 1e-12)
    a = 1 - u
    w = 1 / variance
    left, right = (group[index], group[index + 1])
    same = left == right
    diagonal = np.bincount(left, w * a * a, minlength=size) + np.bincount(right, w * u * u, minlength=size)
    diagonal += np.bincount(left[same], 2 * w[same] * a[same] * u[same], minlength=size)
    cross = np.bincount(left[~same], w[~same] * a[~same] * u[~same], minlength=size)
    rhs = np.bincount(left, w * a * y, minlength=size) + np.bincount(right, w * u * y, minlength=size)
    band = np.zeros((2, size))
    band[0] = diagonal + max(diagonal.max(), 1.0) * 1e-12
    band[1, :-1] = cross[:-1]
    beta = rhs / band[0] if size == 1 else solveh_banded(band, rhs, lower=True, check_finite=False)
    return beta[group]

def local_line(x, y, diagonal, off):
    """WLS line and MA(1) sandwich covariance on a fixed selected segment."""
    origin = float(np.mean(x))
    z = x - origin
    X = np.c_[np.ones(len(z)), z]
    w = 1 / diagonal
    A = X.T @ (w[:, None] * X)
    G = np.linalg.pinv(A) @ (X.T * w)
    covariance = G * diagonal @ G.T
    if len(off):
        covariance += G[:, :-1] * off @ G[:, 1:].T + G[:, 1:] * off @ G[:, :-1].T
    return (G @ y, covariance, origin)

def _full_run_gls_slope(x, y, diagonal, off, origin, wls_slope, wls_se):
    """Slope and conditional SE on one fixed support under ."""
    if not np.any(off):
        slope, se = (float(wls_slope), float(wls_se))
    else:
        design = np.column_stack((np.ones(len(x)), x - origin))
        band = np.zeros((2, len(x)))
        band[0] = diagonal
        band[1, :-1] = off
        try:
            solved = solveh_banded(band, np.column_stack((design, y)), lower=True)
            information = design.T @ solved[:, :2]
            rhs = np.column_stack((design.T @ solved[:, 2], [0.0, 1.0]))
            coefficients = np.linalg.solve(information, rhs)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return None
        slope, variance = coefficients[1]
        if not np.isfinite(variance) or variance <= 0:
            return None
        se = np.sqrt(variance)
    if not np.isfinite([slope, se]).all() or slope == 0 or se <= 0:
        return None
    return (float(slope), float(se))

def _xy_at(xy, s, value):
    return tuple((np.interp(value, s, xy[:, i]) for i in (0, 1)))

def curve_records(xy, noise, spec=None, route_id='route', clusters=()):
    """Heading knots, signed runs, and significant compound components."""
    spec = DEFAULT if spec is None else spec
    if len(xy) < 4:
        return []
    s = stations(xy)
    x, y, var, off = heading_covariance(xy, noise, _stations=s)
    cuts, knot, beta = linear_partition(x, y, var, spec['penalty'])
    knot = knot + x[0]
    models = []
    slopes = np.diff(beta) / np.maximum(np.diff(knot), 1e-12)
    for a, b in zip(cuts[:-1], cuts[1:]):
        models.append(local_line(x[a:b], y[a:b], var[a:b], off[a:max(a, b - 1)]))
    flat = abs(slopes) < spec['tangent_slope']
    beta = spline_refit(x, y, var, knot, flat)
    slopes = np.diff(beta) / np.maximum(np.diff(knot), 1e-12)
    signs = np.where(~flat, np.sign(slopes), 0).astype(int)
    groups = []
    start = None
    for i, sign in enumerate(signs):
        split = False
        if start is not None and i > start:
            se = np.sqrt(max(0.0, models[i - 1][1][1, 1] + models[i][1][1, 1]))
            split = sign != signs[i - 1] or abs(slopes[i] - slopes[i - 1]) > 2.5758293035 * se
        if start is not None and (sign == 0 or split):
            groups.append((start, i))
            start = None
        if sign and start is None:
            start = i
    if start is not None:
        groups.append((start, len(signs)))
    out = []
    for a, b in groups:
        pc, pt = (float(knot[a]), float(knot[b]))
        length = pt - pc
        delta = float(beta[b] - beta[a])
        if length < spec['minimum_length'] or abs(delta) < 1e-08:
            continue
        lo, hi = (cuts[a], cuts[b])
        fit, cov, origin = local_line(x[lo:hi], y[lo:hi], var[lo:hi], off[lo:max(lo, hi - 1)])
        radius = length / abs(delta)
        slope = fit[1]
        se_delta = float(length * np.sqrt(max(cov[1, 1], 0.0)))
        h = float(np.median(np.diff(s)[lo:hi]))
        endpoint = []
        for boundary, side in ((pc, a - 1), (pt, b)):
            v = np.array([1.0, boundary - origin])
            heading_var = float(v @ cov @ v)
            if 0 <= side < len(models):
                _, C, o = models[side]
                v = np.array([1.0, boundary - o])
                heading_var += float(v @ C @ v)
            endpoint.append(np.sqrt(max(0.0, heading_var) / max(abs(delta / length), 1e-10) ** 2 + h * h / 12))
        se_length = float(np.hypot(*endpoint))
        se_log = float(np.hypot(se_length / length, se_delta / abs(delta)))
        e = {} if noise is None else noise.estimates
        location_var = float(e.get('sigma_w') or 0.0) ** 2 + 2 * float(e.get('kappa') or 0.0) * h
        pcxy = _xy_at(xy, s, pc)
        ptxy = _xy_at(xy, s, pt)
        u = np.array([np.cos(beta[a]), np.sin(beta[a])])
        v = np.array([np.cos(beta[b]), np.sin(beta[b])])
        pi = None
        if abs(np.linalg.det(np.c_[u, -v])) > 1e-06:
            pi = tuple(np.asarray(pcxy) + np.linalg.solve(np.c_[u, -v], np.asarray(ptxy) - pcxy)[0] * u)
        parent = next((c.cluster_id for c in clusters if c.pc_station <= pc and pt <= c.pt_station), 'unbounded_floor_support')
        rec = Record(str(route_id), parent, 'cal' + str(len(out)), 'curve', pc, pt, pc_xy=pcxy, pt_xy=ptxy, pi_xy=pi, turn=int(np.sign(delta)), delta=delta, radius=radius, length=length, standard_errors=dict(radius=radius * se_log, log_radius=se_log, delta=se_delta, length=se_length, pc_station=endpoint[0], pt_station=endpoint[1], pc_xy=float(np.sqrt(endpoint[0] ** 2 + location_var)), pt_xy=float(np.sqrt(endpoint[1] ** 2 + location_var))), tag='point estimate; calibration pending', certificate_rule='none; empirical heading-layer estimate', lineage_class='S', flags=['spiral unknown', 'conditional local-line delta scales; knot/selection uncertainty empirical'], fit_diagnostics=dict(method='continuous heading spline', arc_slope=float(slope), radius_from_arc_slope=None if abs(slope) < 1e-12 else float(1 / abs(slope)), operational_bounding_tangents=bool(a > 0 and b < len(signs) and (signs[a - 1] == 0) and (signs[b] == 0)), knots=[pc, pt], segments=[dict(pc=float(knot[j]), pt=float(knot[j + 1]), slope=float(slopes[j]), slope_se=float(np.sqrt(max(0.0, models[j][1][1, 1])))) for j in range(a, b)], spec=dict(spec)))
        if spec.get('radius_method') == 'single_circle_gls' and spec.get('endpoint_convention', 'outer') == 'outer' and (b - a >= 2):
            estimate = _full_run_gls_slope(x[lo:hi], y[lo:hi], var[lo:hi], off[lo:hi - 1], origin, slope, se_delta / length)
            if estimate is not None:
                rec.fit_diagnostics['outer_gls_slope'] = dict(slope=estimate[0], slope_se=estimate[1], support=[pc, pt], n_segments=b - a, n_headings=int(hi - lo))
        out.append(rec)
    return out

def stratum(record):
    return (str(int(np.searchsorted([300.0, 800.0, 2000.0], record.radius, side='right'))), str(int(record.length >= 200.0)))

def apply_conformal(record, calibration, transfer=False):
    """Empirical marginal intervals; PC/PT are radial balls, not certificates."""
    r, l = stratum(record)
    keys = ('R' + r + '/L' + l, 'R' + r, 'all')
    partition = calibration.get('spacing_partition')
    if partition in ('isolated_radius30', 'lh_delta30'):
        from .calibration import sharp_key
        from .calibration import spacing_bin
        sharp = sharp_key(record)
        keys = (sharp,) + keys
        if partition == 'lh_delta30':
            pool = calibration['lh_pool'].get(spacing_bin(record), 'all')
            keys = (sharp + '/' + pool, 'all/' + pool)
    key = next((k for k in keys if k in calibration['strata']))
    row = calibration['strata'][key]
    q = {k: np.inf if v is None else float(v) for k, v in row['q'].items()}
    se = record.standard_errors
    record.intervals = {}
    width = q['log_radius'] * se['log_radius']
    record.intervals['radius'] = (0.0, np.inf) if not np.isfinite(width) or width > 700 else (record.radius * np.exp(-width), record.radius * np.exp(width))
    for name in ('delta', 'length'):
        value = getattr(record, name)
        w = q[name] * se[name]
        record.intervals[name] = (value - w, value + w)
    for name, xy in [('pc_station', 'pc_xy'), ('pt_station', 'pt_xy')]:
        w = q[xy] * se[xy]
        value = getattr(record, name)
        record.intervals[name] = (value - w, value + w)
        record.measurements[xy] = dict(value=getattr(record, xy), radius_m=w, interval=(np.asarray(getattr(record, xy)) - w, np.asarray(getattr(record, xy)) + w), region='Euclidean ball; box for display only')
    record.tag = TAG + ('; transferred to WA' if transfer else '')
    record.certificate_rule = 'empirical split conformal; NOT a certificate'
    record.fit_diagnostics['conformal'] = dict(source=calibration['source'], stratum=key, n=row['n'], q=q, transferred=transfer, alpha=calibration['alpha'])
    if 'quantity_counts' in row:
        record.fit_diagnostics['conformal'].update(quantity_counts=row['quantity_counts'], quantity_strata=row['quantity_strata'])
    return record

def calibrated_bend_significant(record):
    """bend test: the fixed calibrated 95% signed Delta interval excludes zero."""
    conformal = (record.fit_diagnostics or {}).get('conformal', {})
    alpha = conformal.get('alpha')
    if alpha is not None and float(alpha) != 0.05:
        raise ValueError('The bend test requires calibrated 95% Delta intervals')
    interval = (record.intervals or {}).get('delta')
    if interval is None or len(interval) != 2:
        return False
    lo, hi = map(float, interval)
    return bool(not np.isnan([lo, hi]).any() and lo <= hi and (lo > 0 or hi < 0))

def filter_calibrated_bends(view):
    """Separate bend test view from one fitted/calibrated view, without recomputation."""
    routes = []
    rejected = list(getattr(view, 'calibrated_rejections', []))
    for index, route in enumerate(view.routes):
        accepted = []
        for record in route.elements:
            if calibrated_bend_significant(record):
                accepted.append(record)
                continue
            copy = replace(record, fit_diagnostics=deepcopy(record.fit_diagnostics or {}), flags=list(record.flags))
            copy.fit_diagnostics.update(detection_status='not significant', bend_significance=dict(alpha=0.05, interval=(record.intervals or {}).get('delta'), decision='not significant', cluster_floor_only=True, rule='calibrated 95% Delta interval excludes zero'))
            copy.tag = 'not significant; cluster-floor-only'
            copy.flags.append('not significant; calibrated curve withheld; cluster floor retained')
            rejected.append((index, copy))
        routes.append(replace(route, elements=accepted, clusters=accepted))
    result = replace(view, routes=routes)
    result.calibrated_rejections = rejected
    return result

def curve_view(solution, routes, spec=None, route_filter=None):
    """Bend records of every digitised road, on a copy of the layer solution."""
    views = []
    for source, route, report in zip(routes, solution.routes, solution.layer_report.route_reports):
        records = []
        if report.lineage_class.startswith('S') and (route_filter is None or route_filter(source.route_id)):
            xy = route.source_mapping.xy
            records = [] if report.noise is None or not report.noise.estimates else curve_records(xy, report.noise, spec, source.route_id, route.clusters)
            for record in records:
                record.lineage_class = report.lineage_class
                if source.measures is not None:
                    record.measure_range = tuple(route.source_mapping.to_source_measure([record.pc_station, record.pt_station], source.measures))
        views.append(replace(route, elements=records, clusters=records))
    return replace(solution, routes=views)
