"""Tangent runs of an exactly sampled road."""
from scipy.spatial import ConvexHull
from scipy.spatial import QhullError
import numpy as np
from .exact_geometry import cached_exact_curve_runs
from .geometry import stations, turning_angles
from .lineage import coordinate_precision

def strip_width(p):
    """Minimum convex-hull strip width, O(n log n) hull plus O(h) calipers."""
    p = np.asarray(p, float)
    if len(p) < 3:
        return 0.0
    try:
        hull = p[ConvexHull(p).vertices]
    except QhullError:
        return 0.0
    j = 1
    best = np.inf
    for i in range(len(hull)):
        a = hull[i]
        e = hull[(i + 1) % len(hull)] - a
        n = np.array([-e[1], e[0]]) / np.linalg.norm(e)
        for _ in range(len(hull)):
            if np.dot(hull[(j + 1) % len(hull)] - a, n) <= np.dot(hull[j] - a, n) + 1e-12:
                break
            j = (j + 1) % len(hull)
        best = min(best, float(np.dot(hull[j] - a, n)))
    return max(0.0, best)

def feasible_lines(x, y, w):
    """Matched-abscissa line-feasible polygon; exact half-plane intersection."""
    x = np.asarray(x, float) - x[0]
    y = np.asarray(y, float)
    if len(x) < 2 or x[-1] <= 0 or np.any(np.diff(x) <= 0):
        return np.empty((0, 2))
    lower = (y[-1] - y[0] - 2 * w) / x[-1]
    upper = (y[-1] - y[0] + 2 * w) / x[-1]
    poly = np.array([[y[0] - w, lower], [y[0] + w, lower], [y[0] + w, upper], [y[0] - w, upper]])
    rows = np.arange(len(x))
    if len(x) > 8:
        try:
            rows = ConvexHull(np.c_[x, y]).vertices
        except QhullError:
            rows = np.array([0, len(x) - 1])
    for xx, yy in zip(x[rows], y[rows]):
        for sign in (-1, 1):
            if not len(poly):
                return poly.reshape(0, 2)
            a = sign * np.array([1.0, xx])
            b = sign * yy + w
            output = []
            for v, u in zip(poly, np.roll(poly, -1, axis=0)):
                fv = a @ v - b
                fu = a @ u - b
                if fv <= 1e-10:
                    output.append(v)
                if (fv > 0) != (fu > 0):
                    output.append(v + (u - v) * fv / (fv - fu))
            poly = np.array(output).reshape(-1, 2)
    return poly

def lineage_hidden_bounds(report, chord_length):
    """circular-chord bounds, not general hidden-path guarantees."""
    c = float(chord_length)
    if c <= 0:
        raise ValueError('positive chord length required')
    params = report.sampling_parameters
    intervals = report.parameter_intervals
    cls = report.lineage_class
    flags = ['hidden_bound_circular_chord_lineage_conditional']

    def upper(key):
        value = intervals.get(key, (params.get(key, np.inf), params.get(key, np.inf)))
        return float(value[1])
    if cls == 'E-CT' and np.isfinite(upper('t')):
        sag = upper('t')
        delta = 8 * sag / c
    elif cls == 'E-AS' and np.isfinite(upper('alpha0')):
        delta = upper('alpha0')
        sag = c / 2 * np.tan(min(delta, np.pi) / 4)
    elif cls == 'E-DS' and c > upper('c0') * (1 + 1e-10):
        delta = sag = 0.0
        flags.append('DS_long_chord_excludes_curved_primitive')
    elif cls == 'E-NC' and params.get('N', 0) >= 1:
        count = float(intervals.get('N', (params['N'], params['N']))[0])
        delta = np.pi / count
        sag = c / 2 * np.tan(delta / 4)
        flags.append('NC_minor_circular_primitive_angle_bound_pi')
    elif cls == 'B-DP' and report.observation_model.get('corridor_half_width') is not None:
        sag = float(report.observation_model['corridor_half_width'])
        delta = 8 * sag / c
        flags.append('DP_exact_corridor_conditional')
    else:
        delta = sag = np.inf
        flags.append('lineage_hidden_deflection_unavailable')
    return dict(minimum_detectable_deflection=float(delta), curvature_detection_limit=float(delta / c), sagitta_bound=float(sag), flags=flags)

def _circle_evidence(p):
    """Signed triple curvature and four-vertex concyclicity, to precision."""
    n = len(p)
    d = np.diff(p, axis=0)
    c = np.linalg.norm(d, axis=1)
    if n < 3:
        return (np.empty(0), np.zeros(n - 1, bool))
    cross = d[:-1, 0] * d[1:, 1] - d[:-1, 1] * d[1:, 0]
    denom = c[:-1] * c[1:] * np.linalg.norm(d[:-1] + d[1:], axis=1)
    k = np.divide(2 * cross, denom, out=np.zeros_like(cross), where=denom > 0)
    circular = np.zeros(n - 1, bool)
    if n < 4:
        return (k, circular)
    u = p[1:-2] - p[:-3]
    v = p[2:-1] - p[:-3]
    w = p[3:] - p[:-3]
    det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    tol = coordinate_precision(p)
    good = abs(det) > tol * np.maximum(np.linalg.norm(u, axis=1) + np.linalg.norm(v, axis=1), 1.0)
    centres = np.zeros_like(u)
    uu = np.sum(u * u, axis=1)
    vv = np.sum(v * v, axis=1)
    centres[good, 0] = (uu[good] * v[good, 1] - vv[good] * u[good, 1]) / (2 * det[good])
    centres[good, 1] = (vv[good] * u[good, 0] - uu[good] * v[good, 0]) / (2 * det[good])
    radius = np.linalg.norm(centres, axis=1)
    residual = abs(np.sum(w * w, axis=1) - 2 * np.sum(centres * w, axis=1)) / np.maximum(np.linalg.norm(w - centres, axis=1) + radius, 1e-30)
    angles = abs(turning_angles(p)[:-1])
    good &= residual <= 16 * tol / np.maximum(angles, 1e-06)
    for offset in range(3):
        circular[offset:offset + len(good)] |= good
    return (k, circular)

def _endpoint_tangent_witness(p, chord_index, side, precision):
    """endpoint-circle tangent and a coordinate-roundoff bound."""
    i = chord_index
    if side == 'left':
        if i < 2:
            return None
        q = p[i - 2:i + 1]
    else:
        if i + 3 >= len(p):
            return None
        q = p[i + 1:i + 4]
    u = q[1] - q[0]
    v = q[2] - q[1]
    diagonal = q[2] - q[0]
    lengths = np.array([np.linalg.norm(u), np.linalg.norm(v), np.linalg.norm(diagonal)])
    pos_error = 2 * np.sqrt(2) * precision
    if np.min(lengths) <= pos_error:
        return None
    if abs(u[0] * v[1] - u[1] * v[0]) <= precision * sum(lengths):
        return None
    h01 = np.arctan2(u[1], u[0])
    h12 = np.arctan2(v[1], v[0])
    h02 = np.arctan2(diagonal[1], diagonal[0])
    tangent = h12 + h02 - h01 if side == 'left' else h01 + h02 - h12
    candidate = p[i + 1] - p[i]
    c = np.linalg.norm(candidate)
    if c <= pos_error:
        return None
    heading = np.arctan2(candidate[1], candidate[0])
    gap = abs((tangent - heading + np.pi) % (2 * np.pi) - np.pi)
    angular_error = float(np.sum(np.arcsin(pos_error / lengths)) + np.arcsin(pos_error / c))
    if gap > angular_error:
        return None
    limit = 2 * np.sin(min(np.pi / 2, gap + angular_error)) / (c - pos_error)
    return float(limit)

def _run_endpoint_witness(p, chord_index, run, side, precision):
    """Endpoint direction from a physically validated circular/clothoid run."""
    chord = p[chord_index + 1] - p[chord_index]
    length = float(np.linalg.norm(chord))
    heading = float(np.arctan2(chord[1], chord[0]))
    tangent = run['end_heading'] if side == 'left' else run['start_heading']
    gap = abs((tangent - heading + np.pi) % (2 * np.pi) - np.pi)
    angular_error = 64 * precision * (1 / max(length, precision) + 1 / max(run['length'], precision))
    if gap > angular_error or length <= 2 * np.sqrt(2) * precision:
        return None
    return float(2 * np.sin(min(np.pi / 2, gap + angular_error)) / (length - 2 * np.sqrt(2) * precision))

def _exact_runs(p, report, kappa_floor):
    """tangent-chord test uses adjacent central angles, not turns."""
    n = len(p)
    c = np.linalg.norm(np.diff(p, axis=0), axis=1)
    turn = turning_angles(p)
    tol = coordinate_precision(p)
    _, circular = _circle_evidence(p)
    curves = cached_exact_curve_runs(p, report) if report.observation_model['kind'] == 'exact' else []
    left_ends = {run['hi'] - 1: run for run in curves}
    right_starts = {run['lo']: run for run in curves}
    physical_curve = np.zeros(n - 1, bool)
    for run in curves:
        physical_curve[run['lo']:run['hi'] - 1] = True
    circular |= physical_curve
    accepted = np.zeros(n - 1, bool)
    reasons = [[] for _ in accepted]
    precision_limits = np.full(n - 1, np.inf)
    forced_tier = np.zeros(n - 1, int)
    allowances = np.zeros(n - 1)
    for i in range(n - 1):
        if report.lineage_class == 'E-DS':
            bound = lineage_hidden_bounds(report, c[i])
            if 'DS_long_chord_excludes_curved_primitive' in bound['flags']:
                accepted[i] = True
                reasons[i].append('DS_long_chord_excludes_curved_primitive')
                continue
        if physical_curve[i]:
            continue
        left_run = left_ends.get(i)
        right_run = right_starts.get(i + 1)
        left_limit = _run_endpoint_witness(p, i, left_run, 'left', tol) if left_run is not None else _endpoint_tangent_witness(p, i, 'left', tol)
        right_limit = _run_endpoint_witness(p, i, right_run, 'right', tol) if right_run is not None else _endpoint_tangent_witness(p, i, 'right', tol)
        left = i == 0 or left_limit is not None
        right = i == len(c) - 1 or right_limit is not None
        available = [v for v in (left_limit, right_limit) if v is not None]
        physical_witness = left and right and available and (left_run is not None or right_run is not None)
        if circular[i] and (not physical_witness):
            continue
        angle_tol = 8 * tol / max(min(c[max(i - 1, 0):min(i + 2, len(c))]), 1e-12)
        straight_left = i > 0 and abs(turn[i - 1]) <= angle_tol
        straight_right = i < len(c) - 1 and abs(turn[i]) <= angle_tol
        if straight_left or straight_right:
            accepted[i] = True
            reasons[i].append('exact_collinear_support')
            continue
        if left and right and available:
            accepted[i] = True
            precision_limits[i] = max(available)
            reasons[i] += ['tangent_chord_identity', 'C1_circle_endpoint_curvature_precision_limit']
            if any((run is not None and run['kind'] == 'clothoid' for run in (left_run, right_run))):
                reasons[i] += ['exact_Fresnel_curve_endpoint_tangent_witness', 'declared_circle_clothoid_family_conditional']
            if i == 0 or i == len(c) - 1:
                reasons[i].append('one_sided_route_endpoint_witness')
            continue
        bound = lineage_hidden_bounds(report, c[i])
        hidden = bound['minimum_detectable_deflection']
        if not np.isfinite(hidden):
            continue
        if report.lineage_class == 'E-CT':
            accepted[i] = True
            allowances[i] = hidden
            forced_tier[i] = 1 if hidden <= kappa_floor * c[i] else 2
            reasons[i].append('CT_lineage_hidden_deflection_boundary')
        elif report.lineage_class in {'E-AS', 'E-NC'}:
            accepted[i] = True
            allowances[i] = hidden
            forced_tier[i] = 2
            reasons[i].append('unwitnessed_exact_lineage_tier2')
            if report.lineage_class == 'E-NC':
                reasons[i].append('NC_allowance_not_uniform_clothoid_guarantee')
    edges = np.r_[0, np.flatnonzero(np.diff(accepted.astype(int))) + 1, len(accepted)]
    runs = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if lo == hi or not accepted[lo]:
            continue
        cuts = np.r_[lo, np.flatnonzero(abs(turn[lo:hi - 1]) > 8 * tol / np.minimum(c[lo:hi - 1], c[lo + 1:hi])) + lo + 1, hi]
        for start, end in zip(cuts[:-1], cuts[1:]):
            bounds = [lineage_hidden_bounds(report, v) for v in c[start:end]]
            md = sum((v['minimum_detectable_deflection'] for v in bounds))
            kd = max((v['curvature_detection_limit'] for v in bounds))
            if end - start == 1 and np.isfinite(precision_limits[start]):
                kd = precision_limits[start]
            flags = list(dict.fromkeys(sum(reasons[start:end], []) + sum([v['flags'] for v in bounds], [])))
            if end - start >= 2:
                T = np.linalg.norm(p[end] - p[start])
                kd = 16 * tol / max(T * T, 1e-30)
                flags.append('constant_curvature_precision_limit_separate_from_hidden_MDD')
            tier = 2 if np.any(forced_tier[start:end] == 2) or kd > kappa_floor else 1
            hidden = float(np.sum(allowances[start:end]))
            if tier == 2 and hidden == 0:
                hidden = float(md)
            status = 'certified' if tier == 1 else 'straight_uncertified'
            runs.append(dict(lo=int(start), hi=int(end + 1), minimum_detectable_deflection=md, curvature_detection_limit=kd, status=status, flags=flags, boundary_tier=tier, hidden_deflection_allowance=hidden))
    return runs

def _frame_xy(p):
    d = p[-1] - p[0]
    norm = np.linalg.norm(d)
    if norm <= 0:
        return (None, None)
    d /= norm
    n = np.array([-d[1], d[0]])
    return ((p - p[0]) @ d, (p - p[0]) @ n)

def _bounded_runs(p, report, kappa_floor):
    """corridor feasibility plus a deterministic curvature-resolution floor."""
    width = report.observation_model.get('corridor_half_width')
    if width is None or not np.isfinite(width) or width < 0:
        return []
    s = stations(p)
    n = len(p)
    guard = np.sqrt(8 * width / kappa_floor)
    runs = []

    def accepts(lo, hi):
        q = p[lo:hi]
        if strip_width(q) > 2 * width + coordinate_precision(q):
            return False
        x, y = _frame_xy(q)
        return x is not None and len(feasible_lines(x, y, width)) > 0
    lo = 0
    while lo + 3 <= n:
        hi = lo + 3
        if not accepts(lo, hi):
            lo += 1
            continue
        step = 8
        while hi < n:
            trial = min(n, hi + step)
            if accepts(lo, trial):
                hi = trial
                step *= 2
                continue
            while trial - hi > 1:
                middle = (hi + trial) // 2
                if accepts(lo, middle):
                    hi = middle
                else:
                    trial = middle
            break
        start = lo if lo == 0 else int(np.searchsorted(s, s[lo] + guard, side='left'))
        end = hi if hi == n else int(np.searchsorted(s, s[hi - 1] - guard, side='right'))
        if end - start < 3:
            start, end = (lo, hi)
        T = np.linalg.norm(p[end - 1] - p[start])
        kd = 16 * width / max(T * T, 1e-30)
        md = kd * T
        x, y = _frame_xy(p[start:end])
        polygon = feasible_lines(x, y, width)
        status = 'certified' if kd <= kappa_floor and (start != lo or lo == 0) and (end != hi or hi == n) else 'straight_uncertified'
        runs.append(dict(lo=int(start), hi=int(end), minimum_detectable_deflection=float(md), curvature_detection_limit=float(kd), status=status, feasible_lines=polygon, boundary_tier=1 if status == 'certified' else 2, hidden_deflection_allowance=0.0 if status == 'certified' else float(md), flags=['deterministic_corridor_curvature_resolution', 'constant_curvature_small_turn_condition', 'corridor_endpoint_guard']))
        lo = hi
    return runs

def geometric_runs(p, report, kappa_floor=1 / 5000):
    """Return E/B tiered boundaries; tier 2 requires its finite allowance."""
    if not np.isfinite(kappa_floor) or kappa_floor <= 0:
        raise ValueError('positive finite kappa_floor required')
    p = np.asarray(p, float)
    if report.observation_model['kind'] == 'corridor':
        return _bounded_runs(p, report, kappa_floor)
    return _exact_runs(p, report, kappa_floor)
