"""Recognition of exactly sampled circular arcs and clothoids."""
from functools import lru_cache
from scipy.optimize import least_squares
import numpy as np
from .geometry import _nonlinear_displacement, curvature_geometry, stations
from .lineage import coordinate_precision

def _wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi

def _circle(points, tolerance):
    """Fit a circle from separated vertices and verify every radial residual."""
    p = np.asarray(points, float)
    q = p - p[0]
    u = q[len(q) // 2]
    v = q[-1]
    det = u[0] * v[1] - u[1] * v[0]
    if abs(det) <= tolerance * max(np.linalg.norm(u) + np.linalg.norm(v), 1.0):
        return None
    uu = float(u @ u)
    vv = float(v @ v)
    local = np.array([uu * v[1] - vv * u[1], vv * u[0] - uu * v[0]]) / (2 * det)
    radius = float(np.linalg.norm(local))
    den = np.linalg.norm(q - local, axis=1) + radius
    residual = float(np.max(abs(np.sum(q * q, axis=1) - 2 * q @ local) / den))
    if not np.isfinite(radius) or radius <= 0 or residual > 8 * tolerance:
        return None
    sign = float(np.sign(det))
    angle = np.unwrap(np.arctan2(q[:, 1] - local[1], q[:, 0] - local[0]))
    increments = sign * np.diff(angle)
    if np.any(increments <= 0) or np.any(increments >= np.pi) or np.sum(increments) >= np.pi:
        return None
    h01 = np.arctan2(u[1], u[0])
    h12 = np.arctan2(v[1] - u[1], v[0] - u[0])
    h02 = np.arctan2(v[1], v[0])
    start = float(h01 + h02 - h12)
    end = float(h12 + h02 - h01)
    vertex_stations = np.r_[0.0, radius * np.cumsum(increments)]
    k = sign / radius
    return dict(kind='arc', center=p[0] + local, radius=radius, signed_radius=1 / k, kappa0=k, kappa1=k, rate=0.0, length=float(vertex_stations[-1]), vertex_stations=vertex_stations, start_heading=start, end_heading=end, residual=residual, conditions=['exact concyclic vertices in a minor circular primitive', 'tangent-chord geometry'])

@lru_cache(maxsize=1)
def _four_point_kernel():
    """Import the optional compiler only when an eligible first seed fails."""
    try:
        from .circle_intervals import seed_mask
    except (ImportError, OSError):
        return None
    return seed_mask

def _four_point_rejections(p, tolerance):
    if type(p) is not np.ndarray or p.ndim != 2 or p.shape[1] != 2 or (p.dtype != np.float64) or (not p.flags.c_contiguous) or (not p.flags.aligned) or (type(tolerance) not in (float, np.float64)) or (not 2.0 ** (-100) <= tolerance <= 2.0 ** 100) or any((mode not in ('ignore', 'warn') for mode in np.geterr().values())):
        return None
    kernel = _four_point_kernel()
    return kernel(p, tolerance) if kernel is not None else None

def _circle_runs(p, tolerance):
    """Maximal >=4-vertex circle witnesses, allowing a shared junction vertex."""
    n = len(p)
    runs = []
    lo = 0
    rejected = None
    tried_screen = False
    while lo + 4 <= n:
        if rejected is not None and rejected[lo]:
            lo += 1
            continue
        found = _circle(p[lo:lo + 4], tolerance)
        if found is None:
            lo += 1
            if not tried_screen and lo + 4 <= n:
                tried_screen = True
                rejected = _four_point_rejections(p, tolerance)
            continue
        hi = lo + 4
        step = 4
        while hi < n:
            trial = min(n, hi + step)
            candidate = _circle(p[lo:trial], tolerance)
            if candidate is not None:
                hi = trial
                found = candidate
                step *= 2
                continue
            while trial - hi > 1:
                middle = (hi + trial) // 2
                candidate = _circle(p[lo:middle], tolerance)
                if candidate is None:
                    trial = middle
                else:
                    hi = middle
                    found = candidate
            break
        found.update(lo=int(lo), hi=int(hi))
        runs.append(found)
        lo = hi - 1
    return runs

def _sparse_c1_rejections(p, arcs, tolerance, occupied):
    reject = np.zeros(len(p), dtype=bool)
    if len(p) < 5 or p.dtype != np.float64 or (not p.flags.c_contiguous) or (not np.isfinite(tolerance)) or (tolerance <= 0) or (not np.isfinite(p).all()) or np.any((p == 0) & np.signbit(p)) or any((mode in ('raise', 'call', 'log', 'print') for mode in np.geterr().values())):
        return reject
    indices = np.flatnonzero(~occupied[1:-2] & ~occupied[2:-1]) + 1
    if not len(indices):
        return reject

    def norms(rows):
        return np.fromiter((np.linalg.norm(row) for row in rows), float, count=len(rows))

    def headings(rows):
        return np.fromiter((np.arctan2(row[1], row[0]) for row in rows), float, count=len(rows))
    with np.errstate(all='ignore'):
        windows = p[indices[:, None] + np.arange(3)]
        q = windows - windows[:, :1]
        u, v = (q[:, 1], q[:, 2])
        det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        norm_sum = norms(u) + norms(v)
        valid = np.isfinite(q).all(axis=(1, 2)) & ~np.any((q == 0) & np.signbit(q), axis=(1, 2)) & np.isfinite(det) & np.isfinite(norm_sum) & (abs(det) > tolerance * np.maximum(norm_sum, 1.0))
        if not np.any(valid):
            return reject
        indices, q, det = (indices[valid], q[valid], det[valid])
        u, v = (q[:, 1], q[:, 2])
        uu = np.fromiter((float(row @ row) for row in u), float, count=len(u))
        vv = np.fromiter((float(row @ row) for row in v), float, count=len(v))
        local = np.column_stack((uu * v[:, 1] - vv * u[:, 1], vv * u[:, 0] - uu * v[:, 0])) / (2 * det[:, None])
        radius = norms(local)
        limit = np.sqrt(np.finfo(float).max) / 4
        valid = (abs(q) <= limit).all(axis=(1, 2)) & (abs(local) <= limit).all(axis=1) & ~np.any((local == 0) & np.signbit(local), axis=1) & np.isfinite(radius) & (radius > 0)
        if not np.any(valid):
            return reject
        indices, q, local, radius, sign = (indices[valid], q[valid], local[valid], radius[valid], np.sign(det[valid]))
        raw = np.stack([np.arctan2(row[:, 1] - center[1], row[:, 0] - center[0]) for row, center in zip(q, local)])
        differences = np.diff(raw, axis=1)
        increments = sign[:, None] * differences
        turn = increments[:, 0] + increments[:, 1]
        valid = np.isfinite(raw).all(axis=1) & (raw != 0).all(axis=1) & (abs(differences) < np.pi).all(axis=1) & (increments > 0).all(axis=1) & (turn < np.pi)
        if not np.any(valid):
            return reject
        indices, q, length = (indices[valid], q[valid], radius[valid] * turn[valid])
        edges = p[1:] - p[:-1]
        edge_lengths, edge_headings = (norms(edges), headings(edges))
        h01, h02, h12 = (edge_headings[indices], headings(q[:, 2]), headings(q[:, 2] - q[:, 1]))
        start, end = (h01 + h02 - h12, h12 + h02 - h01)
        valid = np.isfinite(length) & (length > 0) & np.isfinite(start) & np.isfinite(end) & (start != 0) & (end != 0) & ~((h01 == 0) & np.signbit(h01)) & ~((h02 == 0) & np.signbit(h02)) & ~((h12 == 0) & np.signbit(h12))
        left_arcs = {r['hi'] - 1: r['end_heading'] for r in reversed(arcs)}
        right_arcs = {r['lo']: r['start_heading'] for r in reversed(arcs)}
        for j in np.flatnonzero(valid):
            lo = int(indices[j])
            left = left_arcs.get(lo, edge_headings[lo - 1])
            right = right_arcs.get(lo + 2, edge_headings[lo + 2])
            before, after = (edge_lengths[lo - 1], edge_lengths[lo + 2])
            if not (0 < before < np.inf and 0 < after < np.inf and np.isfinite(left) and np.isfinite(right)):
                continue
            if left == 0 and np.signbit(left) or (right == 0 and np.signbit(right)):
                continue
            bound = 64 * tolerance / max(min(before, after, float(length[j])), tolerance)
            if np.isfinite(bound):
                reject[lo] = abs(_wrap(float(start[j]) - left)) > bound or abs(_wrap(float(end[j]) - right)) > bound
    return reject

def _supported_sparse_circles(p, arcs, tolerance):
    occupied = np.zeros(len(p) - 1, bool)
    for run in arcs:
        occupied[run['lo']:run['hi'] - 1] = True
    rejected = _sparse_c1_rejections(p, arcs, tolerance, occupied)
    added = []
    for lo in range(1, len(p) - 3):
        hi = lo + 3
        if rejected[lo] or np.any(occupied[lo:hi - 1]):
            continue
        candidate = _circle(p[lo:hi], tolerance)
        if candidate is None:
            continue
        previous = next((r for r in arcs if r['hi'] - 1 == lo), None)
        following = next((r for r in arcs if r['lo'] == hi - 1), None)
        before = p[lo] - p[lo - 1]
        after = p[hi] - p[hi - 1]
        left = previous['end_heading'] if previous is not None else np.arctan2(before[1], before[0])
        right = following['start_heading'] if following is not None else np.arctan2(after[1], after[0])
        scale = min(np.linalg.norm(before), np.linalg.norm(after), candidate['length'])
        angular_error = 64 * tolerance / max(scale, tolerance)
        if abs(_wrap(candidate['start_heading'] - left)) > angular_error or abs(_wrap(candidate['end_heading'] - right)) > angular_error:
            continue
        candidate.update(lo=lo, hi=hi, sparse_circle=True)
        candidate['conditions'].append('three-point circle independently constrained by both endpoint tangent directions')
        added.append(candidate)
        occupied[lo:hi - 1] = True
    return added

def _project_clothoid(points, start, heading, k0, rate, length, tolerance):
    """Validate every vertex against a physical Fresnel curve at fitted stations."""
    p = np.asarray(points, float)
    relative = p[:, 0] - start[0] + 1j * (p[:, 1] - start[1])
    target = relative * np.exp(-1j * heading)
    u = stations(p)
    u *= length / u[-1]
    for _ in range(12):
        z, h, k = curvature_geometry(u, k0, rate)
        error = (z - target) * np.exp(-1j * h)
        step = error.real / (1 + k * error.imag)
        u = np.clip(u - step, 0.0, length)
        u[0] = 0.0
        u[-1] = length
        if np.max(abs(step)) <= tolerance:
            break
    z, _, _ = curvature_geometry(u, k0, rate)
    residual = float(np.max(abs(z - target)))
    if residual > 8 * tolerance or np.any(np.diff(u) <= 0):
        return None
    return (u, residual)

def _transition_heading_excluded(lower, upper, k, entry, heading, tangent, angle_tolerance):
    """Necessary endpoint-heading condition for the bounded scalar length fit."""
    if not (0 < lower < upper < np.inf and np.isfinite(k) and (k != 0) and np.isfinite(heading) and np.isfinite(tangent) and (0 <= angle_tolerance < np.inf)):
        return False
    values = []
    for length in (lower, upper):
        predicted = heading - k * length / 2 if entry else heading + k * length / 2
        raw = predicted - tangent
        if not 0 <= raw + np.pi < 2 * np.pi:
            return False
        values.append(_wrap(raw))
    return min(values) > angle_tolerance or max(values) < -angle_tolerance

def _transition_endpoint(u, k, k_array, rate, direct):
    """Use the generic nonlinear branch's identical length-one Fresnel input."""
    if direct and rate != 0 and np.isfinite(rate) and np.isfinite(u):
        t = np.array([u], dtype=float)
        r = np.array([rate], dtype=float)
        return _nonlinear_displacement(t, k_array, r).reshape(())
    return curvature_geometry(u, k, rate)[0]

def _transition(p, arc, index, side, tolerance):
    k = arc['kappa0']
    entry = side == 'left'
    join = arc['lo'] if entry else arc['hi'] - 1
    if entry:
        if index < 1 or index >= join:
            return None
        chord = p[index] - p[index - 1]
        heading = arc['start_heading']
        q = p[index] - p[join]
    else:
        if index >= len(p) - 1 or index <= join:
            return None
        chord = p[index + 1] - p[index]
        heading = arc['end_heading']
        q = p[index] - p[join]
    tangent = float(np.arctan2(chord[1], chord[0]))
    turn = _wrap(heading - tangent if entry else tangent - heading)
    length0 = 2 * turn / k
    distance = float(np.linalg.norm(q))
    if length0 <= 0 or abs(turn) >= np.pi / 2 or distance <= tolerance:
        return None
    if length0 < distance * 0.5 or length0 > distance * 3:
        return None
    lower, upper = (distance * (1 - 1e-10), 3 * distance)
    direct = np.isfinite(k) and 0 < lower < upper < np.inf and all((mode in ('ignore', 'warn') for mode in np.geterr().values()))

    def angle_bound():
        span = max(float(np.linalg.norm(p[arc['hi'] - 1] - p[arc['lo']])), tolerance)
        return 32 * tolerance * (1 / max(np.linalg.norm(chord), tolerance) + 1 / span)
    angle_tolerance = angle_bound() if direct else None
    if direct and _transition_heading_excluded(lower, upper, k, entry, heading, tangent, angle_tolerance):
        return None
    k_array = np.array([k], dtype=float)
    target = (q[0] + 1j * q[1]) * np.exp(-1j * heading)

    def error(v):
        length = float(v[0])
        z = _transition_endpoint(-length if entry else length, k, k_array, (k if entry else -k) / length, direct)
        difference = (z - target) / distance
        return np.array([difference.real, difference.imag])
    length0 = float(np.clip(length0, lower, upper))
    result = least_squares(error, [length0], bounds=(lower, upper), xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=20)
    length = float(result.x[0])
    predicted = heading - k * length / 2 if entry else heading + k * length / 2
    if angle_tolerance is None:
        angle_tolerance = angle_bound()
    if np.linalg.norm(error([length])) * distance > 8 * tolerance or abs(_wrap(predicted - tangent)) > angle_tolerance:
        return None
    lo, hi = (index, join + 1) if entry else (join, index + 1)
    k0, k1 = (0.0, k) if entry else (k, 0.0)
    rate = (k1 - k0) / length
    start_heading = tangent if entry else heading
    checked = _project_clothoid(p[lo:hi], p[lo], start_heading, k0, rate, length, tolerance)
    if checked is None:
        return None
    vertex_stations, residual = checked
    return dict(lo=int(lo), hi=int(hi), kind='clothoid', kappa0=k0, kappa1=k1, rate=rate, length=length, vertex_stations=vertex_stations, start_heading=float(start_heading), end_heading=float(start_heading + (k0 + k1) * length / 2), radius=float(1 / abs(k)), signed_radius=float(1 / k), center=None, residual=residual, conditions=['exact physical Fresnel vertex validation', 'C2 attachment to witnessed circular core', 'zero-curvature end tangent agrees with adjacent observed chord', 'declared circle-clothoid family'])

def exact_curve_runs(xy, precision=None):
    """Return data-validated circular/clothoid primitives, with exclusive hi."""
    p = np.asarray(xy, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2:
        return []
    tolerance = coordinate_precision(p) if precision is None else float(precision)
    arcs = _circle_runs(p, tolerance)
    arcs += _supported_sparse_circles(p, arcs, tolerance)
    arcs = sorted(arcs, key=lambda run: run['lo'])
    runs = list(arcs)
    occupied = np.zeros(len(p) - 1, bool)
    for arc in arcs:
        occupied[arc['lo']:arc['hi'] - 1] = True
    for arc in arcs:
        left = arc['lo']
        right = arc['hi'] - 1
        for side, candidates in (('left', range(left - 1, 0, -1)), ('right', range(right + 1, len(p) - 1))):
            for index in candidates:
                lo, hi = (index, left) if side == 'left' else (right, index)
                if np.any(occupied[lo:hi]):
                    break
                transition = _transition(p, arc, index, side, tolerance)
                if transition is not None:
                    runs.append(transition)
                    occupied[transition['lo']:transition['hi'] - 1] = True
                    break
    return sorted(runs, key=lambda run: (run['lo'], run['hi']))

def cached_exact_curve_runs(xy, report):
    """Route-owned cache, invalidated by any coordinate change; no global state."""
    p = np.asarray(xy, float)
    cached = getattr(report, '_exact_geometry_cache', None)
    if cached is None or cached[0].shape != p.shape or (not np.array_equal(cached[0], p)):
        cached = (p.copy(), exact_curve_runs(p))
        report._exact_geometry_cache = cached
    return cached[1]

def exact_route_coverage(xy, runs=None, precision=None):
    """Full observed support in the declared exact circle/clothoid/line family."""
    p = np.asarray(xy, float)
    tol = coordinate_precision(p) if precision is None else float(precision)
    runs = exact_curve_runs(p, tol) if runs is None else runs
    if not runs:
        return dict(complete=False, reason='no independently validated curve')
    covered = np.zeros(len(p) - 1, bool)
    starts = {r['lo']: r for r in runs}
    ends = {r['hi'] - 1: r for r in runs}
    for r in runs:
        if np.any(covered[r['lo']:r['hi'] - 1]):
            return dict(complete=False, reason='overlapping curve interiors')
        covered[r['lo']:r['hi'] - 1] = True
    for index in starts.keys() & ends.keys():
        left, right = (ends[index], starts[index])
        bound = 64 * tol * (1 / max(left['length'], tol) + 1 / max(right['length'], tol))
        if abs(_wrap(left['end_heading'] - right['start_heading'])) > bound:
            return dict(complete=False, reason='non-C1 curved junction')
    i = 0
    straight_count = 0
    while i < len(covered):
        if covered[i]:
            i += 1
            continue
        lo = i
        direction = p[i + 1] - p[i]
        norm = float(np.linalg.norm(direction))
        if norm <= tol:
            return dict(complete=False, reason='degenerate edge')
        direction /= norm
        normal = np.array([-direction[1], direction[0]])
        hi = i + 1
        while hi < len(covered) and (not covered[hi]):
            q = p[hi + 1] - p[lo]
            if abs(q @ normal) > 8 * tol or q @ direction <= (p[hi] - p[lo]) @ direction:
                break
            hi += 1
        length = float((p[hi] - p[lo]) @ direction)
        heading = float(np.arctan2(direction[1], direction[0]))
        independent = hi - lo >= 2
        for endpoint, run, key in ((lo, ends.get(lo), 'end_heading'), (hi, starts.get(hi), 'start_heading')):
            if run is not None:
                bound = 64 * tol * (1 / max(length, tol) + 1 / max(run['length'], tol))
                if abs(_wrap(heading - run[key])) > bound:
                    return dict(complete=False, reason='line/curve tangent mismatch')
            elif endpoint not in (0, len(p) - 1) and (not independent):
                return dict(complete=False, reason='two-point corner-side line lacks independent support')
        straight_count += 1
        i = hi
    return dict(complete=True, curve_runs=len(runs), straight_runs=straight_count, conditions=['all observed edges covered by validated physical primitives', 'C1 curve joins and ordered exact collinear supports', 'finite circle/clothoid/tangent family conditional; exporter unidentified'])
