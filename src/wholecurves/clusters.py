"""Curve clusters between bounding tangents, with interval bounds on deflection and area."""
from scipy.stats import norm
import numpy as np
from .geometry import stations
from .lineage import clean_xy, coordinate_precision
from .records import Record
from .uncertainty import coordinate_variance_bound, covariance_bilinear, point_parameters

def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

def exact_area_radius(area, delta):
    """exact single-arc equivalent; signed A/delta>0, 0<|delta|<pi."""
    if not 0 < abs(delta) < np.pi or area * delta <= 0:
        return None
    x = delta / 2
    factor = x ** 3 / 3 + 2 * x ** 5 / 15 + 17 * x ** 7 / 315 if abs(x) < 0.001 else np.tan(x) - x
    return float(np.sqrt(area / factor))

def line_geometry(t, beta):
    return (t.origin + beta[0] * t.normal, t.direction + beta[1] * t.normal)

def outer_geometry(a, b, betas, path, s_anchor):
    """Exact atan2 and outer-line intersection; signed polygon area."""
    pa, va = line_geometry(a, betas[:2])
    pb, vb = line_geometry(b, betas[2:])
    delta = float(np.arctan2(cross(va, vb), va @ vb))
    matrix = np.c_[va, -vb]
    if abs(np.linalg.det(matrix)) < 1e-12:
        return (delta, None, None, None)
    pi = pa + np.linalg.solve(matrix, pb - pa)[0] * va
    q = path.copy()
    q[0] = pa + va * ((q[0] - pa) @ va) / (va @ va)
    q[-1] = pb + vb * ((q[-1] - pb) @ vb) / (vb @ vb)
    poly = np.vstack((q, pi))
    poly -= poly[0]
    area = -0.5 * np.sum(cross(poly, np.roll(poly, -1, axis=0)))
    mu = s_anchor + (pi - a.origin) @ a.direction
    return (delta, float(mu), float(area), pi)

def sampling_total_turn_envelope(path, delta):
    e = np.diff(path, axis=0)
    angles = np.unwrap(np.arctan2(e[:, 1], e[:, 0]))
    return float(abs(delta) + 2 * np.sum(abs(np.diff(angles))))

def sampling_area_correction(path, delta, report):
    """circular segments / quadrature, not an inner curve fit."""
    d = np.diff(path, axis=0)
    c = np.linalg.norm(d, axis=1)
    if not len(c):
        return (0.0, 0.0, 'no_sampling_area')
    exact = report.observation_model['kind'] in {'exact', 'exact_plus_corridor'}
    if not exact:
        effective = float(np.sum(c ** 3) / np.sum(c))
        correction = -delta * effective / 12
        remainder = sampling_total_turn_envelope(path, delta) * max(c) ** 2 / 8 + abs(correction)
        return (float(correction), float(remainder), 'grid_bias_bound_conditional_on_resolved_total_turn')
    correction = 0.0
    remainder = 0.0
    recognized = 0
    ktol = 64 * coordinate_precision(path) / max(float(min(c)) ** 2, 1e-30)
    if len(c) >= 2:
        k = 2 * cross(d[:-1], d[1:]) / (c[:-1] * c[1:] * np.linalg.norm(path[2:] - path[:-2], axis=1))
    else:
        k = np.array([])
    from .exact_tangents import lineage_hidden_bounds
    for i, chord in enumerate(c):
        candidates = []
        for j in (i - 1, i):
            if 0 <= j < len(k):
                for neighbor in (j - 1, j + 1):
                    if 0 <= neighbor < len(k) and abs(k[j] - k[neighbor]) <= ktol + 16 * np.finfo(float).eps * abs(k[j]):
                        candidates.append(k[j])
        kap = float(np.median(candidates)) if candidates else None
        if kap is not None and abs(kap) * chord / 2 < 1:
            alpha = 2 * np.arcsin(kap * chord / 2)
            segment = chord ** 2 * (alpha / 12 + alpha ** 3 / 360 + alpha ** 5 / 10080) if abs(alpha) < 0.001 else chord ** 2 * (alpha - np.sin(alpha)) / (8 * np.sin(alpha / 2) ** 2)
            correction -= segment
            recognized += 1
            remainder += ktol * chord ** 3 / (2 * max(1 - (kap * chord / 2) ** 2, 1e-12) ** 1.5) + 128 * np.finfo(float).eps * max(1.0, chord ** 2)
        else:
            envelope = lineage_hidden_bounds(report, float(chord))
            sag = envelope.get('sagitta_bound', np.inf)
            if report.lineage_class == 'E-AS':
                alpha = report.parameter_intervals.get('alpha0', (0.0, report.sampling_parameters.get('alpha0', np.inf)))[1]
                sag = chord / 2 * np.tan(alpha / 2) if 0 <= alpha < np.pi else np.inf
            elif report.lineage_class not in {'E-CT', 'B-DP'}:
                sag = np.inf
            remainder += chord * sag
    rule = 'exact_local_circular_segments' if recognized == len(c) else 'circular_segments_plus_supported_lineage_bound'
    return (float(correction), float(remainder), rule)

def _interval(value, sd, bias=0.0, z=1.96):
    radius = z * sd + bias
    return (-np.inf, np.inf) if not np.isfinite(radius) else (float(value - radius), float(value + radius))

def _normals(p, tangents):
    e = np.diff(p, axis=0)
    unit = e / np.linalg.norm(e, axis=1)[:, None]
    direction = np.vstack((unit[0], unit[:-1] + unit[1:], unit[-1]))
    for k in range(2):
        direction[:, k] = np.convolve(np.pad(direction[:, k], (2, 2), mode='edge'), np.ones(5) / 5, mode='valid')
    direction /= np.maximum(np.linalg.norm(direction, axis=1)[:, None], 1e-20)
    normal = np.c_[-direction[:, 1], direction[:, 0]]
    for t in tangents:
        v = t.normal - t.coefficients[1] * t.direction
        normal[t.fit_indices] = v / np.linalg.norm(v)
    return normal

def _line_jacobian(a, b, beta, path):
    derivative = np.zeros((4, 4))
    for k in range(4):
        step = 1e-05 if k % 2 == 0 else 1e-07
        up = beta.copy()
        down = beta.copy()
        up[k] += step
        down[k] -= step
        u = outer_geometry(a, b, up, path, a.stations[0])
        v = outer_geometry(a, b, down, path, a.stations[0])
        if u[1] is None or v[1] is None:
            derivative[:, k] = np.inf
        else:
            derivative[:, k] = (np.r_[u[1:3], u[3]] - np.r_[v[1:3], v[3]]) / (2 * step)
    return derivative

def _bounded_area(path, pi_lower, pi_upper, width, bias):
    """Rectangle interval arithmetic for every perturbed path vertex and PI."""
    if not np.isfinite(np.r_[pi_lower, pi_upper, width, bias]).all():
        return (-np.inf, np.inf)
    center = (pi_lower + pi_upper) / 2
    half = (pi_upper - pi_lower) / 2
    poly = np.vstack((path, center))
    poly -= path[0]
    area = -0.5 * np.sum(cross(poly, np.roll(poly, -1, axis=0)))
    gradient = 0.5 * (np.roll(poly, -1, axis=0) - np.roll(poly, 1, axis=0))
    radius = width * np.sum(abs(gradient[:-1])) + np.dot(abs(gradient[-1][::-1]), half)
    radius += width * np.sum(half) + max(0, len(path) - 1) * width ** 2 + bias
    return (float(area - radius), float(area + radius))

def boundary_allowance(t, p):
    """Full-TV direction and anchor bounds from the GLS hinge Green kernels."""
    H = float(getattr(t, 'hidden_deflection_allowance', 0.0))
    x = (p[t.fit_indices] - t.origin) @ t.direction
    xm = float((x[0] + x[-1]) / 2)
    if H == 0:
        return dict(H=0.0, heading=0.0, anchor=0.0, xmid=xm, heading_gain=0.0, anchor_gain=0.0)
    w = np.vstack((t.weights[1], t.weights[0] + xm * t.weights[1]))
    if len(x) < 2 or np.any(np.diff(x) <= 0) or (not np.isfinite(H)) or (H >= np.pi / 2):
        return dict(H=H, heading=np.inf, anchor=np.inf, xmid=xm, heading_gain=np.inf, anchor_gain=np.inf)
    suffix = np.cumsum(w[:, ::-1], axis=1)[:, ::-1]
    suffix_x = np.cumsum((w * x)[:, ::-1], axis=1)[:, ::-1]
    kb, ka = suffix_x - x * suffix
    heading_gain = float(max(np.max(abs(kb)), np.max(abs(1 - kb))))
    anchor_gain = float(max(np.max(abs(ka)), np.max(abs(xm - x - ka))))
    return dict(H=H, heading=H * heading_gain, anchor=H * anchor_gain, xmid=xm, heading_gain=heading_gain, anchor_gain=anchor_gain)

def _trig_interval(lo, hi, cosine=False):
    if not np.isfinite([lo, hi]).all() or hi - lo >= 2 * np.pi:
        return np.array([-1.0, 1.0])
    shift = np.pi / 2 if cosine else 0.0
    lo += shift
    hi += shift
    points = [lo, hi]
    k0 = int(np.ceil((lo - np.pi / 2) / np.pi))
    k1 = int(np.floor((hi - np.pi / 2) / np.pi))
    points.extend(np.pi / 2 + np.arange(k0, k1 + 1) * np.pi)
    vals = np.sin(points)
    return np.array([min(vals), max(vals)])

def _product(a, b):
    v = np.multiply.outer(a, b)
    return np.array([v.min(), v.max()])

def _neg(a):
    return -np.asarray(a)[::-1]

def _quotient(a, b):
    if b[0] <= 0 <= b[1]:
        return np.array([-np.inf, np.inf])
    return _product(a, 1 / np.asarray(b)[::-1])

def _line_family(t, allowance, p, s, normal, report, exact, bounded):
    """Two line parameters: angle and normal offset at a fixed fitted anchor."""
    xm = allowance['xmid']
    b = t.coefficients[1]
    q = t.origin + xm * t.direction + (t.coefficients[0] + xm * b) * t.normal
    angle = allowance['heading']
    offset = allowance['anchor']
    theta = t.heading
    if bounded:
        variants = t.feasible_lines
        angle += float(np.max(abs(np.arctan(variants[:, 1]) - np.arctan(b))))
        offset += float(np.max(abs(variants[:, 0] + xm * variants[:, 1] - t.coefficients[0] - xm * b)))
    elif not exact:
        ids = t.fit_indices
        v = t.normal - b * t.direction
        gangle = t.weights[1, :, None] * v / (1 + b * b)
        goffset = (t.weights[0] + xm * t.weights[1])[:, None] * v / np.sqrt(1 + b * b)
        z = norm.ppf(1 - 0.025 / 8)
        angle += z * np.sqrt(coordinate_variance_bound(report.noise, gangle, s[ids], normal[ids], refine=False)[0])
        offset += z * np.sqrt(coordinate_variance_bound(report.noise, goffset, s[ids], normal[ids], refine=False)[0])
    return dict(q=q, theta=(theta - angle, theta + angle), offset=float(offset))

def _intersection_box(a, b):
    """Enclose every line-pair intersection; open if determinant can vanish."""
    ta = a['theta']
    tb = b['theta']
    den = _trig_interval(tb[0] - ta[1], tb[1] - ta[0])
    if den[0] <= 0 <= den[1] or not np.isfinite([a['offset'], b['offset']]).all():
        return np.full((2, 2), [-np.inf, np.inf])
    sa = _trig_interval(*ta)
    ca = _trig_interval(*ta, cosine=True)
    sb = _trig_interval(*tb)
    cb = _trig_interval(*tb, cosine=True)
    q = b['q'] - a['q']
    ra = np.array([-a['offset'], a['offset']])
    rb = np.array([-b['offset'], b['offset']])
    rb += _product(_neg(sb), [q[0], q[0]]) + _product(cb, [q[1], q[1]])
    xx = _quotient(_product(ra, cb) + _neg(_product(ca, rb)), den)
    yy = _quotient(_product(ra, sb) + _neg(_product(sa, rb)), den)
    return np.vstack((xx, yy)) + a['q'][:, None]

def _projection_box(point, width, family):
    if not np.isfinite(np.r_[family['theta'], family['offset'], width]).all():
        return np.full((2, 2), [-np.inf, np.inf])
    n = np.vstack((_neg(_trig_interval(*family['theta'])), _trig_interval(*family['theta'], cosine=True)))
    box = np.c_[point - width, point + width]
    relative = box - family['q'][:, None]
    distance = _product(n[0], relative[0]) + _product(n[1], relative[1]) + [-family['offset'], family['offset']]
    return np.vstack((box[0] + _neg(_product(n[0], distance)), box[1] + _neg(_product(n[1], distance))))

def _path_noise_width(report, s, count, exact, bounded):
    if exact:
        return 0.0
    if bounded:
        return report.observation_model.get('corridor_half_width', np.inf)
    noise = report.noise
    if noise is None or not noise.confidence_points:
        return np.inf
    variance = 0.0
    for pt in noise.confidence_points:
        v = pt.get('sigma_w2', 0.0)
        if pt['kind'] == 'ou':
            v += pt['kappa'] * pt['ell']
        elif pt['kind'] == 'brownian':
            v += 2 * pt['kappa'] * max(0.0, float(max(s)))
        variance = max(variance, v)
    return float(norm.ppf(1 - 0.025 / (4 * max(1, count))) * np.sqrt(variance))

def _area_box(path, width, fa, fb, pi_box, correction, bias):
    """Signed polygon enclosure including uncertain endpoint projections."""
    boxes = [np.c_[point - width, point + width] for point in path]
    boxes.extend((_projection_box(path[-1], width, fb), pi_box, _projection_box(path[0], width, fa)))
    boxes = np.asarray(boxes)
    if not np.isfinite(boxes).all() or not np.isfinite(bias):
        return (-np.inf, np.inf)
    poly = boxes.mean(2)
    rad = (boxes[:, :, 1] - boxes[:, :, 0]) / 2
    poly -= poly[0]
    area = -0.5 * np.sum(cross(poly, np.roll(poly, -1, axis=0))) + correction
    difference = np.roll(poly, -1, axis=0) - np.roll(poly, 1, axis=0)
    gradient = 0.5 * np.c_[-difference[:, 1], difference[:, 0]]
    radius = np.sum(abs(gradient) * rad) + 0.5 * np.sum(rad[:, 0] * np.roll(rad[:, 1], -1) + rad[:, 1] * np.roll(rad[:, 0], -1)) + bias
    return (float(area - radius), float(area + radius))

def _union_interval(a, b):
    return (float(min(a[0], b[0])), float(max(a[1], b[1])))

def _jog_box(fa, fb, a):
    heights = []
    heading = float(np.arctan2(a.direction[1], a.direction[0]))
    for f in (fa, fb):
        angle = np.asarray(f['theta']) - heading
        sn = _trig_interval(*angle)
        cs = _trig_interval(*angle, cosine=True)
        q = f['q'] - a.origin
        qx = q @ a.direction
        qy = q @ a.normal
        numerator = np.array([-f['offset'], f['offset']]) + _product(_neg(sn), [qx, qx]) + _product(cs, [qy, qy])
        heights.append(_quotient(numerator, cs))
    return heights[1] + _neg(heights[0])

def report_clusters(xy, tangents, report, *, diagnostic_omit_sampling_bound=False):
    """outer-line measurement conditional on the supplied segmentation."""
    p = clean_xy(xy)
    s = stations(p)
    records = []
    contrasts = []
    normal = _normals(p, tangents)
    kind = report.observation_model['kind']
    exact = kind in {'exact', 'exact_plus_corridor'}
    bounded = kind == 'corridor'
    dp = kind == 'simulation_likelihood_preferred' or 'DP_suspected' in report.flags
    if dp:
        exact = bounded = False
    noise = report.noise
    allowance_cache = [boundary_allowance(t, p) for t in tangents]
    family_cache = {}
    for j, (a, b) in enumerate(zip(tangents[:-1], tangents[1:])):
        lo = a.vertex_range[1] - 1
        hi = b.vertex_range[0]
        if hi < lo:
            continue
        path = p[lo:hi + 1]
        beta = np.r_[a.coefficients, b.coefficients]
        delta, mu, area, pi = outer_geometry(a, b, beta, path, a.stations[0])
        ids = np.unique(np.r_[a.fit_indices, np.arange(lo, hi + 1), b.fit_indices])
        G = np.zeros((4, len(ids), 2))
        for offset, t in ((0, a), (2, b)):
            cols = np.searchsorted(ids, t.fit_indices)
            G[offset:offset + 2, cols, :] = t.weights[:, :, None] * (t.normal - t.coefficients[1] * t.direction)
        gd = np.einsum('k,kij->ij', [0.0, -1 / (1 + beta[1] ** 2), 0.0, 1 / (1 + beta[3] ** 2)], G)
        diagnostics = {}

        def sd_for(name, g):
            value, info = coordinate_variance_bound(noise, g, s[ids], normal[ids], refine=not dp)
            diagnostics[name] = info
            return float(np.sqrt(max(0.0, value)))
        sd = 0.0 if exact else np.nan if bounded else sd_for('delta', gd)
        rule = 'exact' if exact else 'deterministic_feasible_lines' if bounded else 'joint_set_GLS_delta_method_conditional'
        intervals = {}
        flags = []
        variants = []
        if bounded:
            variants = [outer_geometry(a, b, np.r_[aa, bb], path, a.stations[0]) for aa in a.feasible_lines for bb in b.feasible_lines]
            ds = [v[0] for v in variants]
            intervals['delta'] = (min(ds), max(ds))
            ah = [a.heading - np.arctan(a.coefficients[1]) + np.arctan(v[1]) for v in a.feasible_lines]
            bh = [b.heading - np.arctan(b.coefficients[1]) + np.arctan(v[1]) for v in b.feasible_lines]
            difference = (min(bh) - max(ah), max(bh) - min(ah))
            overlap = any((difference[0] <= k * np.pi <= difference[1] for k in range(-3, 4)))
            if max(ds) - min(ds) > np.pi:
                intervals['delta'] = (-np.pi, np.pi)
            mus = [v[1] for v in variants if v[1] is not None]
            pis = np.array([v[3] for v in variants if v[3] is not None])
            intervals['pi_abscissa'] = (-np.inf, np.inf) if overlap or not mus else (min(mus), max(mus))
            pi_low = np.full(2, -np.inf) if overlap or not len(pis) else pis.min(0)
            pi_high = np.full(2, np.inf) if overlap or not len(pis) else pis.max(0)
            intervals['pi_xy'] = (tuple(pi_low), tuple(pi_high))
            if np.isfinite(np.r_[pi_low, pi_high]).all():
                width = report.observation_model.get('corridor_half_width', np.inf)
                reach = np.linalg.norm(np.maximum(abs(pi_low - a.origin), abs(pi_high - a.origin)))
                frame_angle = max(abs(np.arctan(a.feasible_lines[:, 1])))
                margin = np.sqrt(2) * width + 2 * reach * np.sin(frame_angle / 2)
                ml, mh = intervals['pi_abscissa']
                intervals['pi_abscissa'] = (ml - margin, mh + margin)
            clear = intervals['delta'][0] * intervals['delta'][1] > 0
            z = np.inf if clear else 0.0
        else:
            intervals['delta'] = _interval(delta, sd)
            z = abs(delta) / sd if sd > 0 else np.inf if abs(delta) > 1e-10 else 0.0
            clear = z >= 3 and abs(delta) > 1e-10
        allowances = allowance_cache[j:j + 2]
        hidden = any((q['H'] > 0 for q in allowances))
        families = None
        if hidden:
            width = sum((q['heading'] for q in allowances))
            dl, dh = intervals['delta']
            dl -= width
            dh += width
            intervals['delta'] = (-np.pi, np.pi) if dl <= -np.pi or dh >= np.pi else (dl, dh)
            clear = clear and intervals['delta'][0] * intervals['delta'][1] > 0
            rule += '_with_hidden_boundary_allowance'
            flags += ['hidden_turn_total_variation_envelope_is_conditional', 'boundary_allowance_local_graph_model']
            for k, t, q in zip((j, j + 1), (a, b), allowances):
                if k not in family_cache:
                    family_cache[k] = _line_family(t, q, p, s, normal, report, exact, bounded)
            families = [family_cache[j], family_cache[j + 1]]
        if dp:
            rule = 'uncertified_DP_suspected'
            flags.append(rule)
        rec = Record(a.route_id, f'c{j}', f'c{j}', 'cluster', float(s[lo]), float(s[hi]), scope='cluster', pc_xy=tuple(p[lo]), pt_xy=tuple(p[hi]), delta=delta, turn=int(np.sign(delta)), length=float(s[hi] - s[lo]), tag='measured', certificate_rule=rule, standard_errors={'delta': sd}, intervals=intervals, lineage_class=report.lineage_class, tangent_indices=(j, j + 1), z_delta=float(z), area_scope='continuous_road', boundary_tier=max((getattr(t, 'boundary_tier', 1) for t in (a, b))), hidden_deflection_allowance=tuple((q['H'] for q in allowances)))
        rec.flags = flags + ['conditional_on_supplied_tangents', 'estimated_local_noise_normals', 'Brownian_absolute_PI_conditioned_on_route_origin', 'pi_station_reserved_for_inner_model']
        if clear and mu is not None:
            correction, bias, area_rule = sampling_area_correction(path, delta, report)
            if diagnostic_omit_sampling_bound:
                bias = 0.0
                rec.flags.append('diagnostic_only_sampling_bound_removed')
            rec.pi_abscissa = mu
            rec.pi_xy = tuple(pi)
            rec.area_observed = area
            rec.area_bias_correction = correction
            rec.area_bias_bound = bias
            rec.area_exact = area + correction
            if not exact and (not bounded):
                derivative = _line_jacobian(a, b, beta, path)
                gradient = np.einsum('ab,bij->aij', derivative, G)
                gm, ga, gpx, gpy = gradient
                first = np.searchsorted(ids, a.fit_indices[0])
                last = np.searchsorted(ids, a.fit_indices[-1])
                span = np.linalg.norm(p[a.fit_indices[-1]] - p[a.fit_indices[0]])
                rotate = float((pi - a.origin) @ a.normal) / span
                gm[first] -= a.direction + rotate * a.normal
                gm[last] += rotate * a.normal
                for k in range(1, len(path) - 1):
                    v = path[k + 1] - path[k - 1]
                    ga[np.searchsorted(ids, lo + k)] += 0.5 * np.array([-v[1], v[0]])
                for k in {0, len(path) - 1}:
                    for axis in range(2):
                        up = path.copy()
                        down = path.copy()
                        up[k, axis] += 0.0001
                        down[k, axis] -= 0.0001
                        ga[np.searchsorted(ids, lo + k), axis] += (outer_geometry(a, b, beta, up, a.stations[0])[2] - outer_geometry(a, b, beta, down, a.stations[0])[2]) / 0.0002
                edges = np.diff(path, axis=0)
                chord = np.linalg.norm(edges, axis=1)
                if len(chord):
                    total = np.sum(chord)
                    cube = np.sum(chord ** 3)
                    effective = cube / total
                    ga -= effective * gd / 12
                    for k, (edge, length) in enumerate(zip(edges, chord)):
                        v = -delta / 12 * (3 * length ** 2 * total - cube) / total ** 2 * edge / length
                        ga[np.searchsorted(ids, lo + k)] -= v
                        ga[np.searchsorted(ids, lo + k + 1)] += v
                sm = sd_for('pi_abscissa', gm)
                sa = sd_for('area_exact', ga)
                sp = np.array([sd_for('pi_x', gpx), sd_for('pi_y', gpy)])
            else:
                sm = sa = 0.0 if exact else np.nan
                sp = np.zeros(2) if exact else np.full(2, np.nan)
            rec.standard_errors.update(pi_abscissa=sm, area_exact=sa, pi_xy=tuple(sp))
            if not bounded:
                rec.intervals.update(pi_abscissa=_interval(mu, sm), area_exact=_interval(rec.area_exact, sa, bias), pi_xy=(tuple(pi - 2.2414027276 * sp), tuple(pi + 2.2414027276 * sp)))
            else:
                width = report.observation_model.get('corridor_half_width', np.inf)
                raw_interval = _bounded_area(path, pi_low, pi_high, width, bias)
                rec.intervals['area_exact'] = (raw_interval[0] + correction, raw_interval[1] + correction)
            if hidden:
                box = _intersection_box(*families)
                old = np.asarray(rec.intervals['pi_xy']).T
                box[:, 0] = np.minimum(box[:, 0], old[:, 0])
                box[:, 1] = np.maximum(box[:, 1], old[:, 1])
                rec.intervals['pi_xy'] = (tuple(box[:, 0]), tuple(box[:, 1]))
                if not np.isfinite(box).all():
                    rec.intervals['pi_abscissa'] = (-np.inf, np.inf)
                    rec.intervals['area_exact'] = (-np.inf, np.inf)
                else:
                    projected = _product(box[0] - a.origin[0], [a.direction[0]] * 2) + _product(box[1] - a.origin[1], [a.direction[1]] * 2) + a.stations[0]
                    reach = max(np.linalg.norm(box[:, 0] - a.origin), np.linalg.norm(box[:, 1] - a.origin))
                    frame_margin = allowances[0]['anchor'] + 2 * reach * np.sin(min(np.pi, allowances[0]['heading']) / 2)
                    if np.isfinite(frame_margin):
                        projected += np.array([-frame_margin, frame_margin])
                    else:
                        projected = np.array([-np.inf, np.inf])
                    rec.intervals['pi_abscissa'] = _union_interval(rec.intervals['pi_abscissa'], projected)
                    path_width = _path_noise_width(report, s[lo:hi + 1], len(path), exact, bounded)
                    broad = _area_box(path, path_width, *families, box, correction, bias)
                    rec.intervals['area_exact'] = _union_interval(rec.intervals['area_exact'], broad)
            rec.m2 = 2 * rec.area_exact / delta
            rec.equivalent_length = float(np.sqrt(12 * rec.m2)) if rec.m2 > 0 else None
            rec.equivalent_radius = exact_area_radius(rec.area_exact, delta)
            rec.flags.append(area_rule)
            if abs(delta) > np.deg2rad(40):
                rec.flags.append('linear_bias_bound_requires_one_way_turning')
            if z < 10 and (not exact) and (not bounded):
                rec.flags.append('Wald_3_to_10_diagnostic_only')
        else:
            angles = np.r_[a.heading, np.unwrap(np.arctan2(np.diff(path, axis=0)[:, 1], np.diff(path, axis=0)[:, 0])), b.heading] if len(path) > 1 else np.array([a.heading, b.heading])
            turns = np.diff(np.unwrap(angles))
            locations = np.r_[s[lo], s[lo + 1:hi], s[hi]] if len(path) > 1 else np.array([s[lo]])
            rec.raw_moments = tuple((float(np.sum(turns * locations ** k)) for k in range(3)))

            def jog_at(betas):
                aa, da = line_geometry(a, betas[:2])
                bb, db = line_geometry(b, betas[2:])
                den = db @ a.direction
                return float((bb + db * ((aa - bb) @ a.direction) / den - aa) @ a.normal) if abs(den) > 1e-12 else np.nan
            rec.jog = jog_at(beta)
            rec.flags.append('raw_heading_moments_linear_model_only')
            sj = 0.0 if exact else np.inf
            smom = [sj] * 3
            if not exact and (not bounded) and (not dp):
                dj = np.zeros(4)
                for k in range(4):
                    step = 1e-05 if k % 2 == 0 else 1e-07
                    up = beta.copy()
                    down = beta.copy()
                    up[k] += step
                    down[k] -= step
                    dj[k] = (jog_at(up) - jog_at(down)) / (2 * step)
                sj = sd_for('jog', np.einsum('k,kij->ij', dj, G))
                smom = []
                for power in range(3):
                    g = -s[lo] ** power * G[1] / (1 + beta[1] ** 2) + s[hi] ** power * G[3] / (1 + beta[3] ** 2)
                    for k, e in enumerate(np.diff(path, axis=0)):
                        v = (s[lo + k] ** power - s[lo + k + 1] ** power) * np.array([-e[1], e[0]]) / (e @ e)
                        g[np.searchsorted(ids, lo + k)] -= v
                        g[np.searchsorted(ids, lo + k + 1)] += v
                    smom.append(sd_for(f'raw_moment_{power}', g))
            rec.standard_errors.update(jog=sj, raw_moments=tuple(smom))
            rec.intervals.update(jog=_interval(rec.jog, sj), raw_moments=(tuple(np.array(rec.raw_moments) - 1.96 * np.array(smom)), tuple(np.array(rec.raw_moments) + 1.96 * np.array(smom))))
        if hidden and rec.raw_moments is not None:
            lower, upper = np.asarray(rec.intervals['raw_moments'])
            margin = np.array([abs(s[lo]) ** k * allowances[0]['heading'] + abs(s[hi]) ** k * allowances[1]['heading'] for k in range(3)])
            rec.intervals['raw_moments'] = (tuple(lower - margin), tuple(upper + margin))
            rec.intervals['jog'] = _union_interval(rec.intervals['jog'], _jog_box(*families, a))
        rec.measurements['hidden_deflection_allowance'] = dict(value=rec.hidden_deflection_allowance, interval=(rec.hidden_deflection_allowance, rec.hidden_deflection_allowance), rule='conditional_total_absolute_turn_planning_envelope', tag='measured', sd=None, direction_allowance=tuple((q['heading'] for q in allowances)), anchor_allowance=tuple((q['anchor'] for q in allowances)), condition='total_absolute_hidden_turn<=H; fixed-abscissa local small-angle graph; lambda9 is not a confidence event')
        rec.refinement_diagnostics = diagnostics
        fields = ('boundary_tier', 'pc_station', 'pt_station', 'pc_xy', 'pt_xy', 'pi_xy', 'length', 'turn', 'z_delta', 'delta', 'pi_abscissa', 'area_exact', 'area_observed', 'area_bias_correction', 'area_bias_bound', 'jog', 'raw_moments', 'm2', 'equivalent_length', 'equivalent_radius')
        for key in fields:
            value = getattr(rec, key)
            if value is None:
                continue
            interval = rec.intervals.get(key, (value, value) if exact else (-np.inf, np.inf))
            rec.measurements[key] = dict(value=value, sd=rec.standard_errors.get(key), interval=interval, rule=rule, tag='measured')
            if key in {'equivalent_radius', 'equivalent_length', 'm2'}:
                rec.measurements[key].update(rule='single_arc_equivalent_initialiser', interpretation='single_arc_equivalent')
            if key in {'boundary_tier', 'pc_station', 'pt_station', 'pc_xy', 'pt_xy', 'length', 'turn', 'z_delta', 'area_observed', 'area_bias_correction', 'area_bias_bound'}:
                rec.measurements[key].update(rule='observed_partition_or_bias_descriptor', interval=(value, value), sd=0.0)
            if key == 'area_exact':
                rec.measurements[key].update(bias_bound=rec.area_bias_bound, sampling_rule=area_rule, sampling_total_turn_envelope=sampling_total_turn_envelope(path, delta), sampling_condition='resolved_turning_local_graph' if not exact else 'exact_export_supported_lineage_or_open_bound')
        if dp:
            rec.standard_errors = {k: None for k in rec.standard_errors}
            rec.intervals = {}
            for m in rec.measurements.values():
                m.update(sd=None, interval=None, rule=rule)
        records.append(rec)
        contrasts.append((ids, gd, sd))
    for i in range(len(records) - 1):
        if records[i].tangent_indices[1] != records[i + 1].tangent_indices[0]:
            continue
        ia, ga, sa = contrasts[i]
        ib, gb, sb = contrasts[i + 1]
        ids = np.union1d(ia, ib)
        u = np.zeros((len(ids), 2))
        v = u.copy()
        u[np.searchsorted(ids, ia)] = ga
        v[np.searchsorted(ids, ib)] = gb
        if exact:
            value = 0.0
            interval = (0.0, 0.0)
        elif bounded or noise is None:
            value = None
            interval = None
        else:
            value = sum((covariance_bilinear(noise, u[:, k], v[:, k], s[ids]) for k in range(2))) if point_parameters(noise)['kind'] == 'white' else covariance_bilinear(noise, np.sum(u * normal[ids], axis=1), np.sum(v * normal[ids], axis=1), s[ids])
            interval = None if dp else (-sa * sb, sa * sb)
        records[i].neighbor_delta_covariance = dict(value=value, interval=interval, tag='measured', rule='uncertified_DP_suspected' if dp else 'shared_tangent_covariance_and_Cauchy_joint_bound')
    return records
