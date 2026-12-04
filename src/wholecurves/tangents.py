"""Tangent runs of a digitised road."""
from dataclasses import dataclass
from dataclasses import field
from functools import lru_cache
from scipy.stats import norm
import numpy as np
from .exact_tangents import feasible_lines, geometric_runs
from .geometry import stations
from .lineage import clean_xy, coordinate_precision
from .prewhiten import Innovations, PrefixGLS, hinge_information_points
from .uncertainty import variance_bound

@dataclass
class Tangent:
    """Boundary record, retaining the historical Tangent API name."""
    route_id: str
    vertex_range: tuple
    stations: tuple
    origin: np.ndarray
    direction: np.ndarray
    normal: np.ndarray
    coefficients: np.ndarray
    fit_indices: np.ndarray
    weights: np.ndarray
    covariance: np.ndarray
    minimum_detectable_deflection: float
    feasible_lines: np.ndarray | None = None
    certificate_rule: str = 'exact'
    flags: list = field(default_factory=list)
    tag: str = 'measured'
    curvature_detection_limit: float = 0.0
    status: str = 'certified'
    boundary_tier: int = 1
    hidden_deflection_allowance: float = 0.0
    boundary_label: str = ''

    def __post_init__(self):
        self.boundary_label = 'certified straight (κ ≤ κ_floor)' if self.boundary_tier == 1 else 'straight within allowance H'

    @property
    def heading(self):
        return float(np.arctan2(self.direction[1], self.direction[0]) + np.arctan(self.coefficients[1]))

def frame(p):
    o = p[0].copy()
    d = p[-1] - p[0]
    if np.linalg.norm(d) < coordinate_precision(p):
        d = p[1] - p[0]
    d = d / np.linalg.norm(d)
    n = np.array([-d[1], d[0]])
    return (o, d, n, (p - o) @ d, (p - o) @ n)

def line_fit(p, s, noise=None):
    """Exact fixed-frame GLS using O(n) Kalman structured solves."""
    o, d, n, x, y = frame(np.asarray(p))
    X = np.c_[np.ones(len(x)), x]
    filt = Innovations(s, noise)
    A = filt.apply(X)
    inv = np.linalg.inv(A.T @ A)
    W = filt.transpose(A @ inv).T
    return (o, d, n, W @ y, W, None, x, y)

@lru_cache(maxsize=128)
def scan_critical(n, alpha=0.01):
    """Bonferroni Gaussian bound over every identifiable interior knot."""
    return float(norm.ppf(1 - alpha / (2 * max(1, n - 2))))

def _joint_scan_columns(filt, design, x, y):
    """Whiten four independent RHS on the same fixed stations and covariance."""
    errors = np.geterr()
    if y.ndim != 1 or y.shape != x.shape or (not y.flags.aligned) or (not np.isfinite(y).all()) or (not np.all(np.abs(x) <= np.sqrt(np.finfo(float).max) / 4)) or (errors['under'] != 'ignore') or any((v not in ('ignore', 'warn') for v in errors.values())) or (not np.all((filt.a >= 0) & (filt.a <= 1) & (filt.gain >= 0) & (filt.gain <= 1) & np.isfinite(filt.variance) & (filt.variance > 0))):
        return None
    q = 0.5 * x * x
    columns = np.column_stack((design, y, q))
    forward = filt.apply(columns)
    precision = filt.transpose(forward)
    if not np.isfinite(forward).all() or not np.isfinite(precision).all():
        return None
    return (q, forward[:, :2].copy(order='C'), precision[:, :2].copy(order='C'), precision[:, 2].copy(), precision[:, 3].copy())

def global_scan(s, y, noise, alpha=0.01):
    """All-knot GLS hinge scan and whole-window quadratic in O(n)."""
    s = np.asarray(s, float)
    x = s - s[0]
    y = np.asarray(y, float)
    n = len(s)
    X = np.c_[np.ones(n), x]
    filt = Innovations(s, noise)
    joint = _joint_scan_columns(filt, X, x, y)
    if joint is None:
        A = filt.apply(X)
        inv = np.linalg.inv(A.T @ A)
        QX = filt.transpose(A)
        Qy = filt.precision(y)
        q = Qq = None
    else:
        q, A, QX, Qy, Qq = joint
        inv = np.linalg.inv(A.T @ A)
    beta = inv @ (X.T @ Qy)
    res = Qy - QX @ beta
    suffix = np.vstack((np.cumsum(np.c_[QX, x[:, None] * QX, res, x * res][::-1], axis=0)[::-1], np.zeros(6)))
    knots = np.arange(1, n - 1)
    t = x[knots]
    tail = suffix[knots + 1]
    v = tail[:, 2:4] - t[:, None] * tail[:, :2]
    grams = filt.suffix_gram(X)[knots + 1]
    norms = grams[:, 1, 1] - 2 * t * grams[:, 0, 1] + t * t * grams[:, 0, 0]
    information = norms - np.einsum('ni,ij,nj->n', v, inv, v)
    numerator = tail[:, 5] - t * tail[:, 4]
    valid = information > np.maximum(1e-18, abs(norms) * 1e-10)
    z = np.divide(numerator, np.sqrt(np.maximum(information, 0)), out=np.zeros_like(numerator), where=valid)
    best = int(np.argmax(abs(z))) if len(z) else 0
    if Qq is None:
        q = 0.5 * x * x
        Qq = filt.precision(q)
    qres = Qq - QX @ (inv @ (X.T @ Qq))
    iq = float(q @ qres)
    w = qres / iq if iq > 1e-18 else np.zeros(n)
    kappa = float(w @ y)
    sd = 1 / np.sqrt(iq) if iq > 1e-18 else np.inf
    return dict(statistic=float(max(abs(z), default=0)), critical=scan_critical(n, alpha), split=int(knots[best]) if len(knots) else n // 2, knots=knots, z=z, information=information[valid], curvature=kappa, curvature_sd=sd, curvature_weights=w, curvature_statistic=abs(kappa) / sd if np.isfinite(sd) else 0.0)

def hinge_detection_limits(noise, s):
    """Sharp lambda=9 deflection limits for all identifiable interior knots."""
    if noise is None or not noise.confidence_points:
        return np.full(len(s) - 2, np.inf)
    information = hinge_information_points(s, noise.confidence_points)
    weakest = np.min(information, axis=0)
    return np.divide(3.0, np.sqrt(np.maximum(weakest, 0)), out=np.full(len(s) - 2, np.inf), where=weakest > 0)

def candidate_ranges(p, s, noise, kappa_floor, alpha=0.01):
    """Dyadic left/right heading contrasts with O(1) prefix fits."""
    n = len(p)
    prefix = PrefixGLS(s, np.asarray(p) - p[0], noise)
    h = float(np.median(np.diff(s)))
    scales = [2 ** k * h for k in range(2, int(np.log2(max(4, (s[-1] - s[0]) / (2 * h)))) + 1)]
    threshold = float(norm.ppf(1 - alpha / (2 * max(1, n * len(scales)))))
    assigned = np.zeros(n, bool)
    bad = np.zeros(n, bool)
    width = np.zeros(n, int)
    for span in scales:
        centers = np.flatnonzero((s - s[0] >= span) & (s[-1] - s >= span))
        if not len(centers):
            continue
        starts = np.searchsorted(s, s[centers] - span, side='left')
        ends = np.searchsorted(s, s[centers] + span, side='right')
        enough = (centers - starts >= 2) & (ends - centers >= 2)
        centers = centers[enough]
        starts = starts[enough]
        ends = ends[enough]
        if not len(centers):
            continue
        bl, cl = prefix.windows(starts, centers)
        br, cr = prefix.windows(centers, ends)
        dl = bl[:, 1, :]
        dr = br[:, 1, :]
        nl = np.linalg.norm(dl, axis=1)
        nr = np.linalg.norm(dr, axis=1)
        variance = cl[:, 1, 1] / np.maximum(nl * nl, 1e-20) + cr[:, 1, 1] / np.maximum(nr * nr, 1e-20)
        separation = (s[ends - 1] + s[centers] - s[centers - 1] - s[starts]) / 2
        resolved = threshold * np.sqrt(variance) / np.maximum(separation, 1e-20) <= kappa_floor
        choose = resolved & ~assigned[centers]
        angle = np.arctan2(dl[:, 0] * dr[:, 1] - dl[:, 1] * dr[:, 0], np.sum(dl * dr, axis=1))
        indices = centers[choose]
        assigned[indices] = True
        width[indices] = np.maximum(centers - starts, ends - centers)[choose]
        bad[indices] = abs(angle[choose]) > threshold * np.sqrt(variance[choose])
    edges = np.r_[0, np.flatnonzero(np.diff((~bad).astype(int))) + 1, n]
    ranges = []
    minimum_guard = int(min(width[width > 0])) if np.any(width > 0) else max(1, n // 8)
    for lo, hi in zip(edges[:-1], edges[1:]):
        if bad[lo]:
            continue
        left = 0 if lo == 0 else max(width[lo], width[lo - 1], minimum_guard)
        right = 0 if hi == n else max(width[hi - 1], width[hi], minimum_guard)
        left = (left + 1) // 2
        right = (right + 1) // 2
        budget = max(0, hi - lo - 6)
        if left + right > budget:
            total = left + right
            left = int(budget * left / total)
            right = budget - left
        if hi - right - (lo + left) >= 6:
            ranges.append((int(lo + left), int(hi - right)))
    return (ranges, minimum_guard)

def _stochastic_runs(p, s, noise, kappa_floor, alpha, *, _curvature_critical=None):
    candidates, guard = candidate_ranges(p, s, noise, kappa_floor, alpha)
    sparse = float(np.median(np.diff(s))) >= 15.0
    if sparse and len(p) >= 12:
        if not any((lo == 0 for lo, hi in candidates)):
            candidates.append((0, 6))
        if not any((hi == len(p) for lo, hi in candidates)):
            candidates.append((len(p) - 6, len(p)))
    stack = list(candidates)
    runs = []
    expanded_endpoints = set()
    curvature_critical = float(norm.ppf(1 - alpha / 2)) if _curvature_critical is None else _curvature_critical
    while stack:
        lo, hi = stack.pop()
        if hi - lo < 6:
            continue
        endpoint = 'left' if lo == 0 else 'right'
        if sparse and hi - lo <= 12 and (lo == 0 or hi == len(p)) and (endpoint not in expanded_endpoints):
            expanded_endpoints.add(endpoint)
            while hi - lo < len(p) // 2:
                aa, bb = (lo, hi + 1) if lo == 0 else (lo - 1, hi)
                _, _, _, _, yy = frame(p[aa:bb])
                trial = global_scan(s[aa:bb], yy, noise, alpha)
                if trial['statistic'] > trial['critical'] or trial['curvature_statistic'] > curvature_critical:
                    break
                lo, hi = (aa, bb)
        q = p[lo:hi]
        _, _, _, x, y = frame(q)
        scan = global_scan(s[lo:hi], y, noise, alpha)
        n = hi - lo
        if scan['statistic'] > scan['critical'] or scan['curvature_statistic'] > curvature_critical:
            cut = lo + (scan['split'] if scan['statistic'] > scan['critical'] else n // 2)
            local_guard = min(guard, max(0, cut - lo - 6), max(0, hi - cut - 6))
            stack.extend([(lo, max(lo, cut - local_guard)), (min(hi, cut + local_guard), hi)])
            continue
        edge = max(1, len(scan['z']) // 8)
        end = np.r_[np.arange(edge), np.arange(len(scan['z']) - edge, len(scan['z']))]
        strongest = int(end[np.argmax(abs(scan['z'][end]))])
        if abs(scan['z'][strongest]) > norm.ppf(1 - alpha / (2 * len(end))):
            cut = int(scan['knots'][strongest]) + lo
            if strongest < edge:
                stack.append((min(cut + min(guard, max(0, hi - cut - 6)), hi), hi))
            else:
                stack.append((lo, max(lo, cut - min(guard, max(0, cut - lo - 6)))))
            continue
        curvature_limit = 3 * np.sqrt(variance_bound(noise, scan['curvature_weights'], s[lo:hi])) if np.isfinite(scan['curvature_sd']) else np.inf
        status = 'certified' if curvature_limit <= kappa_floor else 'straight_uncertified'
        runs.append(dict(lo=lo, hi=hi, status=status, curvature_detection_limit=float(curvature_limit), minimum_detectable_deflection=float(np.max(hinge_detection_limits(noise, s[lo:hi]))), boundary_tier=1 if status == 'certified' else 2, hidden_deflection_allowance=0.0 if status == 'certified' else float(curvature_limit * (s[hi - 1] - s[lo])), flags=['global_every_knot_hinge', 'whole_run_curvature_test', 'MDD_actual_covariance_all_knots'] + (['noisy_projected_abscissa_reversal', 'conditional_published_station_tests'] if np.any(np.diff(x) <= 0) else [])))
    return sorted(runs, key=lambda r: r['lo'])

def find_tangents(xy, report, route_id=None, alpha_bend=0.01, kappa_floor=1 / 5000, *, _mapping=None, _curvature_critical=None):
    """Return certified and straight_uncertified maximal candidate records."""
    if not 0 < alpha_bend < 1 or kappa_floor <= 0:
        raise ValueError('invalid tangent thresholds')
    if _mapping is not None and xy is _mapping.xy and (not _mapping.removed):
        p = xy
        s = _mapping.solver_stations
    else:
        p = clean_xy(xy)
        s = stations(p)
    rid = str(route_id if route_id is not None else report.route_id or 'route')
    kind = report.observation_model['kind']
    dp = 'DP_suspected' in report.flags or kind == 'simulation_likelihood_preferred'
    geometric = kind in {'exact', 'exact_plus_corridor', 'corridor'} and (not dp)
    noise = report.noise
    if geometric:
        runs = geometric_runs(p, report, kappa_floor)
    elif noise is None or not noise.estimates:
        return []
    else:
        runs = _stochastic_runs(p, s, noise, kappa_floor, alpha_bend, _curvature_critical=_curvature_critical)
    records = []
    for r in runs:
        lo, hi = (r['lo'], r['hi'])
        ids = np.arange(lo, hi)
        o, d, n, b, W, _, x, y = line_fit(p[ids], s[ids], None if geometric else noise)
        feasible = r.get('feasible_lines')
        flags = list(r.get('flags', []))
        covariance = np.zeros((2, 2))
        if kind == 'corridor' and (not dp):
            if feasible is None:
                feasible = feasible_lines(x, y, report.observation_model['corridor_half_width'])
            if not len(feasible):
                continue
            b = np.mean(feasible, axis=0)
            covariance[:] = np.nan
            rule = 'deterministic_strip_curvature'
        elif geometric:
            rule = 'exact_tangency_with_lineage_bound'
        else:
            relative = W[0].copy()
            relative[0] -= 1
            covariance = 2 * np.diag([variance_bound(noise, relative, s[ids]), variance_bound(noise, W[1], s[ids])])
            rule = 'joint_set_GLS_conditional'
            flags += ['selected_membership_conditional', 'intercept_relative_to_first_vertex', 'finite_confidence_points_segmentation']
        if dp:
            rule = 'uncertified_DP_suspected'
            covariance[:] = np.nan
            flags.append(rule)
        status = r['status']
        flags.append(status)
        records.append(Tangent(rid, (lo, hi), (float(s[lo]), float(s[hi - 1])), o, d, n, b, ids, W, covariance, r['minimum_detectable_deflection'], feasible, rule, flags, curvature_detection_limit=r['curvature_detection_limit'], status=status, boundary_tier=r.get('boundary_tier', 1 if status == 'certified' else 2), hidden_deflection_allowance=r.get('hidden_deflection_allowance', 0.0 if status == 'certified' else r['curvature_detection_limit'] * (s[hi - 1] - s[lo]))))
    return records
