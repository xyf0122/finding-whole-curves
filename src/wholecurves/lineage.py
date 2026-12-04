"""Lineage fingerprint of a road and of a layer from its vertices alone (Section 3.1)."""
from dataclasses import dataclass
from dataclasses import field
import numpy as np
from .geometry import chords, circumradius, headings, sagitta, sagitta_proxy, turning_angles
from .map_check import material_step

@dataclass
class Fingerprint:
    lineage_class: str
    parameters: dict = field(default_factory=dict)
    parameter_intervals: dict = field(default_factory=dict)
    population_slope: float | None = None
    class_shares: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    arcs: list = field(default_factory=list)
    runs: list = field(default_factory=list)
    coordinate_tolerance: float = 0.0
    grid: float | None = None
    testable: bool = False

def clean_xy(xy):
    """Validate metre coordinates and remove only consecutive duplicate vertices."""
    p = np.asarray(xy, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or (not np.isfinite(p).all()):
        raise ValueError('xy must be a finite (n,2) array with n >= 2')
    p = p[np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)]]
    if len(p) < 2:
        raise ValueError('at least two distinct vertices required')
    return p

def coordinate_precision(xy):
    p = np.asarray(xy, float)
    return 128 * np.finfo(float).eps * max(1.0, float(np.max(abs(p)))) + 1e-12

def _grid_sample_survivors(sample, candidates, tol):
    """Same sample test in candidate order, with contiguous per-candidate sums."""
    flat = np.ravel(sample, order='K')
    q = np.asarray(candidates)
    integers = np.rint(flat[None, :] / q[:, None])
    den = np.sum(integers ** 2, axis=-1)
    numerator = np.sum(flat[None, :] * integers, axis=-1)
    trial = np.divide(numerator, den, out=np.full_like(den, np.nan), where=den != 0)
    residual = np.max(abs(flat[None, :] - integers * trial[:, None]), axis=-1)
    return (den != 0) & ~(residual > 8 * tol)

def lattice_step(xy):
    """Infer a common coordinate quantum by tolerant Euclidean GCD and verify it."""
    p = np.asarray(xy, float)
    tol = coordinate_precision(p)
    ds = np.concatenate([np.diff(np.unique(p[:, j])) for j in (0, 1)])
    ds = np.sort(ds[ds > 4 * tol])
    minimum = max(1e-06, 128 * tol)
    if len(ds) < 12:
        return None
    offsets = p - p[0]

    def verified(q):
        sample = offsets[::max(1, len(offsets) // 64)]
        integers0 = np.rint(sample / q)
        den0 = np.sum(integers0 ** 2)
        if den0 == 0:
            return None
        trial = np.sum(sample * integers0) / den0
        if np.max(abs(sample - integers0 * trial)) > 8 * tol:
            return None
        integers = np.rint(offsets / trial)
        den = np.sum(integers ** 2)
        if den == 0:
            return None
        q = float(np.sum(offsets * integers) / den)
        return q if q >= minimum and np.max(abs(offsets - integers * q)) <= 8 * tol else None
    first = verified(float(ds[0] / 1))
    if first is not None:
        return first
    candidates = [float(d / divisor) for d in ds[:8] for divisor in range(1, 17)][1:]
    sample = offsets[::max(1, len(offsets) // 64)]
    survivors = _grid_sample_survivors(sample, candidates, tol)
    for index in np.flatnonzero(survivors):
        q = verified(candidates[index])
        if q is not None:
            return q
    q = float(ds[0])
    for d in ds[1:65]:
        a, b = (float(d), q)
        for _ in range(64):
            remainder = abs(a - round(a / b) * b)
            if remainder <= 8 * tol:
                break
            a, b = (b, remainder)
            if b < minimum:
                return None
        q = b
        candidate = verified(q)
        if candidate is not None:
            return candidate
    return verified(q) if q >= minimum else None

def vertex_features(xy):
    """features; sagitta proxy needs equal circular chords."""
    p = clean_xy(xy)
    n = len(p)
    c = chords(p)
    tol = coordinate_precision(p)
    alpha = turning_angles(p)
    R = circumradius(p[:-2], p[1:-1], p[2:])
    residual = np.full(max(0, n - 3), np.nan)
    if n >= 4:
        u, v, w = (p[1:-2] - p[:-3], p[2:-1] - p[:-3], p[3:] - p[:-3])
        cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        valid = abs(cross) > tol * np.maximum(c[:-2], c[1:-1])
        centre = np.zeros_like(u)
        uu, vv = (np.sum(u * u, axis=1), np.sum(v * v, axis=1))
        centre[valid, 0] = (uu[valid] * v[valid, 1] - vv[valid] * u[valid, 1]) / (2 * cross[valid])
        centre[valid, 1] = (vv[valid] * u[valid, 0] - uu[valid] * v[valid, 0]) / (2 * cross[valid])
        radius = np.linalg.norm(centre, axis=1)
        numerator = np.sum(w * w, axis=1) - 2 * np.sum(centre * w, axis=1)
        residual[valid] = abs(numerator[valid]) / (np.linalg.norm(w[valid] - centre[valid], axis=1) + radius[valid])
    grid = material_step(p)
    pos_tol = tol if grid is None else max(tol, grid / np.sqrt(2))
    turn_tol = 4 * pos_tol / np.minimum(c[:-1], c[1:])
    resid_tol = 16 * pos_tol / np.maximum(abs(alpha[:-1]), 1e-06)
    return dict(xy=p, chord=c, turning=alpha, radius=R, sagitta=sagitta_proxy(c[:-1], alpha), circle_residual=residual, turning_tolerance=turn_tol, residual_tolerance=resid_tol, coordinate_tolerance=tol, grid=grid)

def _spans(labels):
    if not len(labels):
        return []
    edges = np.r_[0, np.flatnonzero(np.diff(labels) != 0) + 1, len(labels)]
    return [(int(a), int(b), int(labels[a])) for a, b in zip(edges[:-1], edges[1:])]

def _circular_runs(f):
    """Exact-lineage evidence must be curved, radius cap20km."""
    res = f['circle_residual']
    good = np.isfinite(res) & (res <= f['residual_tolerance'])
    curved = np.isfinite(f['radius']) & (f['radius'] <= 20000.0) & (abs(f['turning']) > 4 * f['coordinate_tolerance'] / np.minimum(f['chord'][:-1], f['chord'][1:]))
    good &= curved[:-1] & curved[1:]
    arcs = []
    for lo, hi, yes in _spans(good.astype(int)):
        if not yes:
            continue
        R = float(np.median(f['radius'][lo:hi + 1]))
        c = f['chord'][lo:hi + 2]
        theta = 2 * np.arcsin(np.clip(c / (2 * R), 0, 1))
        s = sagitta(c, R)
        chord_tol = max(1e-06 * np.mean(c), 32 * f['coordinate_tolerance'])
        greedy = len(c) > 2 and np.ptp(c[:-1]) <= chord_tol and (c[-1] < c[0] - chord_tol)
        equal = np.ptp(c) <= max(1e-06 * np.mean(c), 32 * f['coordinate_tolerance'])
        arcs.append(dict(start=lo, end=hi + 2, radius=R, theta=float(sum(theta)), n=len(c), sagitta=float(np.max(s)), chord=float(np.max(c)), angle=float(np.max(theta)), greedy=bool(greedy), equal=bool(equal), min_sagitta=float(np.min(s[1:-1] if len(s) > 3 else s))))
    return arcs

def _rule_intervals(arcs, rule):
    low, high = ([], [])
    for a in arcs:
        if a['greedy']:
            val = a[dict(CT='sagitta', AS='angle', DS='chord')[rule]]
            low.append(val * (1 - 1e-06))
            high.append(val * (1 + 1e-06))
        else:
            R, D, N = (a['radius'], a['theta'], a['n'])

            def value(angle):
                return 2 * R * np.sin(angle / 4) ** 2 if rule == 'CT' else 2 * R * np.sin(angle / 2) if rule == 'DS' else angle
            low.append(value(D / N) * (1 - 1e-06))
            high.append(value(min(D / (N - 1), np.pi)) * (1 + 1e-06))
    return (max(low), min(high))

def _classify_arc_population(arcs, out):
    """Exact rule needs a population, not a lone arc."""
    eligible = [v for v in arcs if v['equal'] or v['greedy']]
    if len(eligible) >= 3 and max((v['radius'] for v in eligible)) / min((v['radius'] for v in eligible)) > 1.5:
        slope = float(np.polyfit(np.log([v['radius'] for v in eligible]), np.log([v['sagitta'] for v in eligible]), 1)[0])
        out.population_slope = slope
        candidates = []
        counts = [v['n'] for v in eligible]
        angles = [v['theta'] for v in eligible]
        if len(set(counts)) == 1 and np.std(angles) / np.mean(angles) > 0.08:
            candidates.append(('NC', float(counts[0]), float(counts[0])))
        for rule, target in (('CT', 0), ('AS', 1), ('DS', -1)):
            lo, hi = _rule_intervals(eligible, rule)
            if lo <= hi and abs(slope - target) < 0.35:
                candidates.append((rule, lo, hi))
        if len(candidates) == 1:
            rule, lo, hi = candidates[0]
            out.lineage_class = 'E-' + rule
            key = dict(CT='t', AS='alpha0', DS='c0', NC='N')[rule]
            out.parameters[key] = (lo + hi) / 2
            out.parameter_intervals[key] = (lo, hi)
            out.parameters['mode'] = 'greedy' if any((v['greedy'] for v in eligible)) else 'equal'
            if hi - lo > 1e-05 * max(lo, 1e-12):
                out.flags.append('equal_step_parameter_interval_not_point_identified')
        elif not candidates:
            sag = np.array([v['sagitta'] for v in eligible])
            dyadic = all((n & n - 1 == 0 for n in counts))
            if dyadic and max(sag) < 4 * min(sag) and (np.ptp(np.log(sag)) > 0.15):
                out.lineage_class = 'B-DP'
                out.parameters['epsilon'] = float(max(sag))
                out.parameter_intervals['epsilon'] = (float(max(sag)), float(4 * min(sag)))
                out.flags.append('continuous_arc_DP_band_conditional_on_lineage')
    if out.lineage_class == 'E-unknown' and len(arcs) >= 3 and any((not v['equal'] and (not v['greedy']) for v in arcs)):
        lo = max((v['sagitta'] for v in arcs))
        hi = 4 * min((v['min_sagitta'] for v in arcs))
        if lo < hi and np.ptp(np.log([v['sagitta'] for v in arcs])) > 0.15:
            out.lineage_class = 'B-DP'
            out.parameters['epsilon'] = lo
            out.parameter_intervals['epsilon'] = (lo, hi)
            out.flags.append('finite_sample_DP_band_heuristic')
    if out.lineage_class == 'E-unknown':
        out.flags.append('exact_runs_but_sampling_rule_not_identified')
    return out

def classify_lineage(xy, *, _mapping=None):
    """Population classifier of the lineage, with explicit non-identifiability."""
    from .thinning import _same_retained_map
    mapping = _same_retained_map(xy, _mapping)
    f = vertex_features(mapping.xy)
    a = f['turning']
    labels = np.where(abs(a) <= f['turning_tolerance'], 0, np.sign(a)).astype(int)
    runs = [dict(start=lo, end=hi + 1, turn=sign, tangent_candidate=sign == 0) for lo, hi, sign in _spans(labels)]
    out = Fingerprint('undetermined', runs=runs, coordinate_tolerance=f['coordinate_tolerance'], grid=f['grid'])
    if mapping.removed:
        out.flags.append('densified_after_digitising')
    if f['grid'] is not None:
        out.testable = True
        out.lineage_class = 'B-quantised'
        out.parameters['q'] = f['grid']
        out.class_shares = {out.lineage_class: 1.0}
        return out
    arcs = _circular_runs(f)
    out.arcs = arcs
    if arcs:
        out.lineage_class = 'E-unknown'
        out.testable = True
        _classify_arc_population(arcs, out)
        covered = np.zeros(len(a), bool)
        for v in arcs:
            covered[v['start']:v['end']] = True
        irregular = ~covered & (abs(a) > f['turning_tolerance'])
        flips = np.r_[False, np.sign(a[1:]) != np.sign(a[:-1])]
        noisy_share = float(np.mean(irregular & flips)) if len(a) else 0.0
        if noisy_share > 0.1:
            out.flags.append('mixed_lineage')
            out.class_shares = {out.lineage_class: 1 - noisy_share, 'S-noisy': noisy_share}
    elif _exact_spiral(f):
        out.lineage_class = 'E-unknown'
        out.testable = True
        out.flags += ['exact_clothoid_run', 'sampling_rule_not_identified']
    elif len(f['xy']) >= 16 and np.count_nonzero(abs(a) > f['turning_tolerance']) >= 3:
        curved = abs(a) > f['turning_tolerance']
        adjacent = any((hi - lo >= 3 for lo, hi, yes in _spans(curved.astype(int)) if yes))
        if adjacent:
            out.testable = True
            label, flags, parameters = stochastic_lineage([f['xy']])
            out.lineage_class = label
            out.flags.extend(flags)
            out.parameters.update(parameters)
        else:
            out.flags.append('angle_points_only_no_testable_run')
    else:
        out.flags.append('too_few_curved_vertices')
    if not out.class_shares:
        out.class_shares = {out.lineage_class: 1.0}
    return out

def _exact_spiral(f):
    """Exact clothoid evidence, without treating circle residual as noise."""
    from scipy.optimize import least_squares
    p, c, a = (f['xy'], f['chord'], f['turning'])
    if len(p) < 7:
        return False
    k = a / ((c[:-1] + c[1:]) / 2)
    st = np.cumsum(c)[:-1]
    candidates = []
    for lo in range(0, len(p) - 6, 3):
        kk = k[lo:lo + 5]
        if np.ptp(kk) < 1e-08 or np.any(kk[:-1] * kk[1:] < 0):
            continue
        coeff = np.polyfit(st[lo:lo + 5] - st[lo], kk, 1)
        error = np.std(kk - np.polyval(coeff, st[lo:lo + 5] - st[lo])) / np.ptp(kk)
        if error < 0.03:
            candidates.append((error, lo))
    if not candidates:
        return False
    nodes, weights = np.polynomial.legendre.leggauss(16)
    nodes = (nodes + 1) / 2
    weights = weights / 2
    for _, lo in sorted(candidates)[:6]:
        q = p[lo:lo + 7] - p[lo]
        scale = sum(c[lo:lo + 6])
        z = (q[:, 0] + 1j * q[:, 1]) / scale
        dz = np.diff(z)
        lengths = abs(dz)
        h = np.unwrap(np.angle(dz))
        mid = np.cumsum(lengths) - lengths / 2
        initial = np.polyfit(mid, h, 2)
        x0 = [initial[2], initial[1], 2 * initial[0]]

        def residual(v):
            ds = lengths.copy()
            for _ in range(8):
                starts = np.r_[0.0, np.cumsum(ds)[:-1]]
                t = starts[:, None] + ds[:, None] * nodes
                predicted = ds * np.sum(weights * np.exp(1j * (v[0] + v[1] * t + 0.5 * v[2] * t * t)), axis=1)
                ds *= lengths / abs(predicted)
            r = predicted - dz
            return np.r_[r.real, r.imag]
        fit = least_squares(residual, x0, xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=60)
        if np.max(abs(residual(fit.x))) <= max(32 * f['coordinate_tolerance'] / scale, 2e-11):
            return True
    return False

def density_curvature_evidence(xy):
    """section 7: DP density follows geometry; dense sampling is uniform."""
    from scipy.stats import spearmanr
    p = clean_xy(xy)
    c = chords(p)
    st = np.r_[0.0, np.cumsum(c)]
    out = dict(correlation=0.0, spacing_ratio=1.0, dp_candidate=False)
    if len(p) < 16 or st[-1] <= 0:
        return out
    bins = np.linspace(0, st[-1], 25)
    q = np.column_stack([np.interp(bins, st, p[:, j]) for j in (0, 1)])
    head = np.unwrap(headings(q))
    curvature = abs(np.diff(head))
    mids = (st[:-1] + st[1:]) / 2
    spacing = np.array([np.median(c[(mids >= bins[i]) & (mids < bins[i + 2])]) if np.any((mids >= bins[i]) & (mids < bins[i + 2])) else np.nan for i in range(23)])
    valid = np.isfinite(spacing)
    if sum(valid) < 8 or np.ptp(curvature[valid]) < 1e-10 or np.ptp(spacing[valid]) < 1e-10:
        return out
    k, h = (curvature[valid], spacing[valid])
    corr = float(spearmanr(k, h).statistic)
    ratio = float(np.median(h[k >= np.quantile(k, 0.7)]) / np.median(h[k <= np.quantile(k, 0.3)]))
    return dict(correlation=corr, spacing_ratio=ratio, dp_candidate=corr < -0.35 and ratio < 0.75)

def _dominant_rule(arcs):
    """Robust common-parameter interval on a population."""
    out = Fingerprint('E-unknown', arcs=arcs, testable=bool(arcs))
    eligible = [v for v in arcs if v['equal'] or v['greedy']]
    if not arcs:
        return out
    candidates = []
    for rule, target in (('CT', 0), ('AS', 1), ('DS', -1), ('NC', None)):
        if len(eligible) < 3:
            break
        intervals = np.array([_rule_intervals([a], rule) if rule != 'NC' else (a['n'], a['n']) for a in eligible])
        trials = np.unique(intervals.ravel())
        support = np.array([np.sum((intervals[:, 0] <= v) & (v <= intervals[:, 1])) for v in trials])
        v = trials[np.argmax(support)]
        mask = (intervals[:, 0] <= v) & (v <= intervals[:, 1])
        good = [a for a, m in zip(eligible, mask) if m]
        if sum(mask) < max(3, 0.8 * len(eligible)):
            continue
        radius = np.array([a['radius'] for a in good])
        sag = np.array([a['sagitta'] for a in good])
        if max(radius) / min(radius) < 1.5:
            continue
        slope = float(np.polyfit(np.log(radius), np.log(sag), 1)[0])
        if target is not None and abs(slope - target) < 0.35 or (rule == 'NC' and np.std([a['theta'] for a in good]) / np.mean([a['theta'] for a in good]) > 0.08):
            candidates.append((rule, float(max(intervals[mask, 0])), float(min(intervals[mask, 1])), slope, good))
    if len(candidates) == 1:
        rule, lo, hi, slope, good = candidates[0]
        key = dict(CT='t', AS='alpha0', DS='c0', NC='N')[rule]
        out.lineage_class = 'E-' + rule
        out.population_slope = slope
        out.parameters = {key: (lo + hi) / 2, 'mode': 'greedy' if any((a['greedy'] for a in good)) else 'equal'}
        out.parameter_intervals = {key: (lo, hi)}
        out.flags.append('robust_layer_parameter_overlap')
        return out
    out = _classify_arc_population(arcs, out)
    if out.lineage_class == 'E-unknown' and len(arcs) >= 3:
        band = np.array([(a['sagitta'], 4 * a['min_sagitta']) for a in arcs])
        best = None
        for value in np.unique(band.ravel()):
            mask = (band[:, 0] <= value) & (value <= band[:, 1])
            if sum(mask) >= max(3, 0.8 * len(arcs)) and (best is None or sum(mask) > sum(best)):
                best = mask
        if best is not None and any((not a['equal'] and (not a['greedy']) for a in arcs)):
            lo, hi = (float(max(band[best, 0])), float(min(band[best, 1])))
            out.lineage_class = 'B-DP'
            out.parameters['epsilon'] = lo
            out.parameter_intervals['epsilon'] = (lo, hi)
            out.flags.append('finite_sample_layer_DP_band_heuristic')
    return out

def classify_layer_fingerprints(xys, *, _mappings=None):
    """Pool xy-only evidence at source-layer level (section 7.5)."""
    from .thinning import _same_retained_map
    from .thinning import thin_interpolated
    mappings = [thin_interpolated(p) for p in xys] if _mappings is None else [_same_retained_map(p, m) for p, m in zip(xys, _mappings, strict=True)]
    xys = [m.xy for m in mappings]
    if not xys:
        raise ValueError('a layer needs at least one route')
    fps = [classify_lineage(m.xy, _mapping=m) for m in mappings]

    def family(f):
        label = f.lineage_class
        if label.startswith('E-') or label == 'B-DP':
            return 'geometric'
        if label.startswith('S-'):
            return 'stochastic'
        return label
    families = [family(f) for f in fps]
    observed = [v for v in families if v != 'undetermined']
    if not observed:
        return (Fingerprint('undetermined'), fps, [])
    dominant = max(sorted(set(observed)), key=observed.count)
    members = [f for f, v in zip(fps, families) if v == dominant]
    if dominant == 'geometric':
        out = _dominant_rule([a for f in members for a in f.arcs])
    elif dominant == 'B-quantised':
        grids = np.array([f.grid for f in members])
        q = float(np.median(grids))
        out = Fingerprint('B-quantised', parameters={'q': q}, parameter_intervals={'q': (q * (1 - 1e-06), q * (1 + 1e-06))}, grid=q, testable=True)
    else:
        label, flags, parameters = stochastic_lineage([p for p, v in zip(xys, families) if v == dominant])
        out = Fingerprint(label, testable=True, flags=flags, parameters=parameters)
    foreign = []
    for i, (f, fam) in enumerate(zip(fps, families)):
        incompatible = fam not in (dominant, 'undetermined')
        if fam == dominant and dominant == 'B-quantised':
            incompatible = not np.isclose(f.grid, out.grid, rtol=1e-05)
        if fam == dominant and out.lineage_class in {'E-CT', 'E-AS', 'E-DS', 'E-NC'}:
            rule = out.lineage_class[2:]
            key = dict(CT='t', AS='alpha0', DS='c0', NC='N')[rule]
            lo, hi = out.parameter_intervals[key]
            eligible = [a for a in f.arcs if a['equal'] or a['greedy']]
            checks = []
            for a in eligible:
                al, ah = _rule_intervals([a], rule) if rule != 'NC' else (a['n'], a['n'])
                checks.append(al <= hi and ah >= lo)
            if len(checks) >= 2 and np.mean(checks) < 0.5:
                incompatible = True
        if incompatible:
            p = clean_xy(xys[i])
            middle = len(p) // 2
            halves = [classify_lineage(v) for v in (p[:middle], p[middle:]) if len(v) >= 16]
            incompatible = len(halves) == 2 and all((v.testable and family(v) not in (dominant, 'undetermined') for v in halves))
        if incompatible:
            foreign.append(i)
            f.flags.append('foreign_to_layer')
    if foreign:
        out.flags.append('mixed_lineage')
    out.class_shares = {label: sum((f.lineage_class == label for f in fps)) / len(fps) for label in sorted({f.lineage_class for f in fps})}
    return (out, fps, foreign)

def small_sagitta_depletion(xy):
    """DP small-height depletion, a heuristic independent of curve density."""
    p = clean_xy(xy)
    if len(p) < 32:
        return False
    v = p[2:] - p[:-2]
    u = p[1:-1] - p[:-2]
    h = abs(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0]) / np.maximum(np.linalg.norm(v, axis=1), 1e-30)
    return bool(np.median(h) > 32 * coordinate_precision(p) and np.quantile(h, 0.1) > 0.35 * np.median(h))

def stochastic_lineage(routes):
    """D2: irregular noisy sampling defaults to S-digitised."""
    heights = []
    spacings = []
    for xy in routes:
        p = clean_xy(xy)
        c = chords(p)
        spacings.extend(c)
        v = p[2:] - p[:-2]
        u = p[1:-1] - p[:-2]
        h = abs(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0]) / np.maximum(np.linalg.norm(v, axis=1), 1e-30)
        heights.append(h[h > 32 * coordinate_precision(p)])
    c = np.asarray(spacings)
    h = np.concatenate(heights)
    irregular = len(c) > 2 and np.quantile(c, 0.9) > 1.25 * np.quantile(c, 0.1)
    sharp = False
    eps = 0.0
    if len(h) >= 60:
        q1, q5, q50, q99 = np.quantile(h, [0.01, 0.05, 0.5, 0.99])
        eps = q99
        sharp = q5 <= 1.25 * q1 and q99 <= 4.4 * q1 and (q1 >= 0.28 * q50)
        support = [np.mean((v >= q99 / 4) & (v <= q99 * 1.01)) >= 0.9 for v in heights if len(v) >= 6]
        sharp = sharp and np.mean((h >= q99 / 4) & (h <= q99 * 1.01)) >= 0.95 and (len(routes) < 3 or (len(support) >= 3 and np.mean(support) >= 0.8))
    if sharp:
        return ('S-DP', ['DP_established_sharp_common_height_edge', 'DP_suspected'], dict(epsilon=float(eps)))
    possible = irregular or any((density_curvature_evidence(p)['dp_candidate'] or small_sagitta_depletion(p) for p in routes))
    return ('S-digitised' if irregular else 'S-noisy', ['curvature_adaptive_sampling_possible', 'DP_possible'] if possible else [], {})
