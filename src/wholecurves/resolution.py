"""Resolution check: which structures inside a cluster the data can separate."""
from math import isfinite
from scipy.optimize import minimize
import numpy as np
from .energy import FiniteWindowEnergy, arc_mean, blocks_mean, contexts_for_points, hinge_mean, whiten_many
from .geometry import stations
_BINARY64_TINY = np.finfo(np.float64).tiny.item()
CANDIDATES = ('curve_vs_angle', 'one_vs_two', 'tangent_gap', 'compound', 'reverse', 'spiral_ends')

def _ramps_mean(s, left, right, k0, k1):
    """Integrated linear curvature on one finite interval, ."""
    L = right - left
    if L <= 0:
        return np.zeros_like(s)
    x = np.maximum(s - left, 0.0)
    y = np.maximum(s - right, 0.0)
    rate = (k1 - k0) / L
    inside = k0 * x * x / 2 + rate * x * x * x / 6
    mass = (k0 + k1) * L / 2
    end = k0 * L * L / 2 + rate * L ** 3 / 6
    return np.where(s >= right, end + mass * y, inside)

def candidate_mean(stations, candidate, parameters):
    """Full alternative mean in /'s LOCAL LATERAL model, not its offset."""
    s = np.asarray(stations, float)
    p = parameters
    if candidate not in CANDIDATES:
        raise ValueError('unknown gate candidate')
    if candidate == 'curve_vs_angle':
        return p['delta'] * arc_mean(s, p['center'], p['length'])
    if candidate == 'one_vs_two':
        widths = (0.0, 0.0) if p.get('pair_kind', 'angles') == 'angles' else (p.get('width1', 0.0), p.get('width2', 0.0))
        return p['delta1'] * arc_mean(s, p['center1'], widths[0]) + p['delta2'] * arc_mean(s, p['center2'], widths[1])
    if candidate in {'tangent_gap', 'compound', 'reverse'}:
        if min(p['L1'], p['L2']) <= 0 or p['T'] < 0:
            raise ValueError('positive arc lengths and nonnegative gap required')
        g = p['gap_start']
        T = p['T']
        return blocks_mean(s, [(g - p['L1'], g, p['kappa1']), (g + T, g + T + p['L2'], p['kappa2'])])
    length = p['length']
    fraction = p.get('ramp_fraction', 0.2)
    side = p.get('side', 'both')
    if length <= 0 or not 0 <= fraction < 0.5 or side not in {'left', 'right', 'both'}:
        raise ValueError('spiral support and ramp fraction invalid')
    li = length * fraction if side in {'left', 'both'} else 0.0
    lo = length * fraction if side in {'right', 'both'} else 0.0
    a = p['center'] - length / 2
    b = p['center'] + length / 2
    k = p['delta'] / (length - (li + lo) / 2)
    return _ramps_mean(s, a, a + li, 0.0, k) + blocks_mean(s, [(a + li, b - lo, k)]) + _ramps_mean(s, b - lo, b, k, 0.0)

def _signed_block_fit(context, mean, a, j, b, signs):
    """Exact two-coefficient sign-constrained GLS at fixed null junctions."""
    design = np.c_[arc_mean(context.stations, (a + j) / 2, j - a), arc_mean(context.stations, (j + b) / 2, b - j)]
    answers = [context.project(mean)]
    for columns in ((0,), (1,), (0, 1)):
        fit = context.project(mean, design[:, columns])
        coeff = fit['coefficients'][2:]
        if all((value * signs[col] >= -1e-12 for value, col in zip(coeff, columns))):
            answers.append(fit)
    return min(answers, key=lambda v: v['energy'])

def _best_compound(context, mean, p, profile=True):
    """Numerical finite-window no-gap null with signed amplitudes."""
    s = context.stations
    span = context.span
    g = p['gap_start']
    a = g - p['L1']
    b = g + p['T'] + p['L2']
    contrast = p['kappa1'] - p['kappa2']
    gamma = -p['kappa2'] * p['T'] / contrast if abs(contrast) > 1e-15 else p['T'] / 2
    j = np.clip(g + gamma, a + span * 1e-07, b - span * 1e-07)
    signs = (np.sign(p['kappa1']) or 1.0, np.sign(p['kappa2']) or 1.0)
    eps = span * 1e-07

    def fit(v):
        points = np.sort(np.clip(s[0] + span * np.asarray(v), s[0], s[-1]))
        if min(np.diff(points)) < eps:
            return None
        out = _signed_block_fit(context, mean, *points, signs)
        out['junctions'] = tuple((float(t) for t in points))
        return out
    initial = (np.array([a, j, b]) - s[0]) / span
    best = fit(initial)
    if best is None:
        best = fit([0.2, 0.5, 0.8])

    def objective(v):
        result = fit(v)
        return result['energy'] if result is not None else 1e+100
    if not context.zero_noise:
        opt = minimize(objective, initial, method='Nelder-Mead', bounds=[(0.0, 1.0)] * 3, options={'maxiter': 100 if profile else 12, 'xatol': 1e-07, 'fatol': 1e-09})
        trial = fit(opt.x)
        if trial is not None and trial['energy'] < best['energy']:
            best = trial
    best.update(global_optimum_certified=False, method='bounded signed no-gap numerical profile')
    return best

def _null_kind(candidate, p):
    if candidate == 'curve_vs_angle':
        return 'angle'
    if candidate == 'one_vs_two':
        return p.get('null_kind', 'arc')
    if candidate == 'tangent_gap':
        return 'arc' if np.isclose(p['kappa1'], p['kappa2'], rtol=1e-08, atol=0.0) else 'compound'
    if candidate == 'reverse' and p['T'] > 0:
        return 'compound'
    return 'arc'

def _null_bank(s, candidate, p):
    """Small deterministic bank of valid null members; no global-fit claim."""
    kind = _null_kind(candidate, p)
    span = s[-1] - s[0]
    if 'center' in p:
        center = p['center']
        length = p['length']
    elif 'center1' in p:
        center = (p['center1'] + p['center2']) / 2
        length = max(abs(p['center2'] - p['center1']) * 1.8, span * 0.02)
    else:
        center = p['gap_start'] + (p['T'] + p['L2'] - p['L1']) / 2
        length = p['L1'] + p['L2'] + p['T']
    if kind == 'angle':
        positions = [center, center - 0.2 * length, center + 0.2 * length]
        if 'center1' in p:
            positions.extend([p['center1'], p['center2']])
            c = abs(p['center2'] - p['center1']) / span
            if c > 0.5:
                positions.extend([center - span / 2 * np.sqrt(2 * c - 1), center + span / 2 * np.sqrt(2 * c - 1)])
        return [(hinge_mean(s, t)[:, None], None, {'location': float(t)}) for t in positions]
    if kind == 'arc':
        return [(arc_mean(s, center, L)[:, None], None, {'center': center, 'length': L}) for L in (length * 0.7, length, length * 1.3)]
    if kind != 'compound':
        raise ValueError('unknown null family')
    g = p['gap_start']
    a = g - p['L1']
    b = g + p['T'] + p['L2']
    contrast = p['kappa1'] - p['kappa2']
    gamma = -p['kappa2'] * p['T'] / contrast if abs(contrast) > 1e-15 else p['T'] / 2
    signs = (np.sign(p['kappa1']) or 1.0, np.sign(p['kappa2']) or 1.0)
    out = []
    for j in (np.clip(g + gamma, a + span * 1e-07, b - span * 1e-07), g + p['T'] / 2):
        d = np.c_[arc_mean(s, (a + j) / 2, j - a), arc_mean(s, (j + b) / 2, b - j)]
        out.extend([(d, signs, {'junctions': (a, j, b)}), (d[:, :1], signs[:1], {'junctions': (a, j, b), 'active_block': 0}), (d[:, 1:], signs[1:], {'junctions': (a, j, b), 'active_block': 1})])
    return out

def _production_design(s, proposals):
    columns = []
    plans = []
    for candidate, p in proposals:
        mean = candidate_mean(s, candidate, p)
        iy = len(columns)
        columns.append(mean)
        bank = []
        for design, signs, params in _null_bank(s, candidate, p):
            ix = len(columns)
            columns.extend(design.T)
            bank.append((slice(ix, len(columns)), signs, params))
        plans.append((candidate, p, iy, bank))
    return (np.column_stack(columns), plans)

def _scalar_gram_row(norm, variance, rhs):
    """Return the one-column score and coefficient, or defer to array arithmetic."""
    if variance <= 1e-28:
        return None
    amplitude = rhs / variance
    twice = 2.0 * amplitude
    cross = twice * rhs
    weighted = amplitude * variance
    quadratic = weighted * amplitude
    score = norm - cross + quadratic
    if isfinite(score) and isfinite(twice) and isfinite(cross) and isfinite(weighted) and isfinite(quadratic) and (min(abs(amplitude), abs(twice), abs(cross), abs(weighted), abs(quadratic)) >= _BINARY64_TINY):
        return (score, amplitude)
    return None

def _prepare_production(context, proposals, prepared=None, whitened=None):
    """Batch actual-station alternatives and valid null banks."""
    raw, plans = _production_design(context.stations, proposals) if prepared is None else prepared
    white = context.whiten(raw) if whitened is None else whitened
    z = white - context.Qa @ (context.Qa.T @ white)
    cache = getattr(context, '_gate_bank', {})
    affine_inverse = np.linalg.pinv(context.A)
    gram = z.T @ z
    errors = np.geterr()
    regular_gram = type(gram) is np.ndarray and gram.dtype == np.float64 and gram.flags.c_contiguous and gram.flags.aligned and np.isfinite(gram).all() and (errors['under'] == 'ignore') and all((v in ('ignore', 'warn') for v in errors.values()))
    for candidate, p, iy, bank in plans:
        response = z[:, iy]
        norm = float(gram[iy, iy])
        candidates = []
        for ix, signs, params in bank:
            contiguous = regular_gram and isinstance(ix, slice) and (ix.step in (None, 1)) and isinstance(ix.start, (int, np.integer)) and isinstance(ix.stop, (int, np.integer)) and (0 <= ix.start < ix.stop <= gram.shape[0])
            width = ix.stop - ix.start if contiguous else 0
            if width == 1 and (signs is None or (type(signs) is tuple and len(signs) == 1 and (type(signs[0]) in (float, int, np.float64, np.int64)) and (signs[0] in (-1.0, 1.0)))):
                row = _scalar_gram_row(norm, float(gram[ix.start, ix.start]), float(gram[ix.start, iy]))
                if row is not None:
                    value, amplitude = row
                    if signs is None or amplitude * signs[0] >= -1e-12:
                        candidates.append((value, ix, amplitude, params))
                    continue
            if width == 2:
                G = gram[ix, ix].copy(order='C')
                rhs = gram[ix, iy].copy(order='C')
                size = width
            else:
                ids = np.arange(ix.start, ix.stop)
                G = gram[np.ix_(ids, ids)]
                rhs = gram[ids, iy]
                size = len(ids)
            if size == 1:
                coef = np.array([rhs[0] / G[0, 0] if G[0, 0] > 1e-28 else 0.0])
            else:
                det = G[0, 0] * G[1, 1] - G[0, 1] ** 2
                if det > 1e-12 * G[0, 0] * G[1, 1]:
                    coef = np.array([G[1, 1] * rhs[0] - G[0, 1] * rhs[1], G[0, 0] * rhs[1] - G[0, 1] * rhs[0]]) / det
                else:
                    coef = np.linalg.lstsq(z[:, ix], response, rcond=None)[0]
            if signs is not None and np.any(coef * np.asarray(signs) < -1e-12):
                continue
            value = float(norm - 2 * coef @ rhs + coef @ G @ coef)
            candidates.append((value, ix, coef, params))
        smallest = min([v[0] for v in candidates] + [norm])
        best = None
        best_energy = float(response @ response)
        for value, ix, coef, params in candidates:
            if value > smallest + 1e-10 * max(1.0, norm):
                continue
            if type(coef) is float:
                coef = np.array([coef])
            residual = response - z[:, ix] @ coef
            value = float(residual @ residual)
            if value <= best_energy:
                best_energy = value
                best = (ix, coef, params, residual)
        if best is None:
            fitted = context.affine @ (affine_inverse @ white[:, iy])
            params = {'zero_curvature': True}
            residual = response
            coef = np.empty(0)
        else:
            ix, coef, params, residual = best
            remaining = white[:, iy] - white[:, ix] @ coef
            fitted = raw[:, ix] @ coef + context.affine @ (affine_inverse @ remaining)
        if context.zero_noise:
            best_energy = float(np.inf if best_energy > 1e-22 * max(1.0, white[:, iy] @ white[:, iy]) else 0.0)
        cache[candidate, tuple(sorted(p.items()))] = dict(energy=best_energy, null_parameters=params, null_mean=fitted, alternative_mean=raw[:, iy], residual=residual, null_kind=_null_kind(candidate, p), global_null=False, coefficients=coef, method='finite valid-null bank; exact affine/amplitude projection')
    context._gate_bank = cache

def _noise_frontier(points):
    """Loewner pruning preserves the least-noise maximum at all stations."""

    def dominates(p, q):
        if p.get('sigma_w2', 0.0) < q.get('sigma_w2', 0.0):
            return False
        if q['kind'] == 'white':
            return True
        if p['kind'] != q['kind']:
            return False
        if p.get('kappa', 0.0) < q.get('kappa', 0.0):
            return False
        return p['kind'] != 'ou' or p['kappa'] * p['ell'] ** 2 >= q['kappa'] * q['ell'] ** 2
    return [p for i, p in enumerate(points) if not any((i != j and dominates(p, q) and (not dominates(q, p) or j < i) for j, q in enumerate(points)))]

def candidate_energy(context, candidate, parameters, profile=True):
    """Finite-window alternative against its fitted null; oracle-safe API."""
    if not profile:
        key = (candidate, tuple(sorted(parameters.items())))
        if key not in getattr(context, '_gate_bank', {}):
            _prepare_production(context, [(candidate, parameters)])
        return context._gate_bank[key]
    mean = candidate_mean(context.stations, candidate, parameters)
    p = parameters
    kind = _null_kind(candidate, p)
    if kind == 'angle':
        fit = context.best_angle(mean)
        global_null = True
        params = {'location': fit['location']}
    elif kind == 'arc':
        if 'center' in p:
            center = p['center']
            length = p['length']
        elif 'center1' in p:
            center = (p['center1'] + p['center2']) / 2
            length = max(abs(p['center2'] - p['center1']) * 1.8, context.span * 0.02)
        else:
            center = p['gap_start'] + (p['T'] + p['L2'] - p['L1']) / 2
            length = p['L1'] + p['L2'] + p['T']
        fit = context.best_arc(mean, starts=[(center, length), (center, length * 0.7), (center, length * 1.3)], maxiter=180)
        global_null = False
        params = {'center': fit['center'], 'length': fit['length']}
    elif kind == 'compound':
        fit = _best_compound(context, mean, p, profile)
        global_null = False
        params = {'junctions': fit['junctions']}
    else:
        raise ValueError('null_kind must be angle or arc')
    return dict(energy=float(fit['energy']), null_parameters=params, null_mean=fit['fitted_mean'], alternative_mean=mean, residual=fit['residual'], null_kind=kind, global_null=global_null, coefficients=fit['coefficients'], method=fit['method'])

def _variation(candidate, p):
    if candidate == 'one_vs_two':
        return abs(p['delta1']) + abs(p['delta2'])
    if candidate in {'compound', 'tangent_gap', 'reverse'}:
        return abs(p['kappa1'] * p['L1']) + abs(p['kappa2'] * p['L2'])
    return abs(p['delta'])

def _continuous_upper(context, candidate, box):
    """Certified envelope over the declared continuous parameter domain."""
    V = box.get('total_variation_bound', np.inf)
    if not np.isfinite(V):
        return np.inf
    if V == 0:
        return 0.0
    if context.zero_noise:
        return np.inf
    info = context._gate_curvature_unit_bound if hasattr(context, '_gate_curvature_unit_bound') else context.projected_hinge_max()
    upper = V * V * info
    support = box.get('support_bounds')
    width = box.get('max_support_length')
    if box.get('one_way', False) and support is not None and (width is not None) and np.isfinite(width):
        divisor = 8.0 if candidate == 'curve_vs_angle' else 4.0
        envelope = np.where((context.stations >= support[0]) & (context.stations <= support[1]), V * width / divisor, 0.0)
        if getattr(context, '_gate_support_bounds', None) == tuple(support):
            bound = (V * width / divisor) ** 2 * context._gate_support_envelope
        else:
            bound = context.envelope_energy_bound(envelope)
        upper = min(upper, bound)
    return float(upper)

def physical_gate_factor(delta_interval):
    """squared sharp area factor from ."""
    interval = np.asarray(delta_interval, float)
    if interval.shape != (2,) or np.isnan(interval).any() or interval[0] > interval[1]:
        raise ValueError('ordered two-endpoint deflection interval required')
    requested = float(np.max(abs(interval)))
    maximum = min(requested, float(np.nextafter(np.pi, 0.0)))
    area = float(np.pi ** 2 / (np.pi ** 2 - maximum ** 2))
    return dict(delta_max=maximum, delta_max_requested=requested, delta_capped=requested >= np.pi, area_factor=area, energy_factor=area * area)

def _physical_planning_correction(result, delta_interval):
    correction = physical_gate_factor(delta_interval)
    factor = correction['energy_factor']
    for key in ('lambda_best', 'lambda_lower', 'lambda_upper', 'lambda_sample_range'):
        result['linear_' + key] = result[key] if key in result else None
    result['linear_verdict'] = result['verdict']
    if result['lambda_best'] is not None:
        result['lambda_best'] *= factor
    result['lambda_upper'] *= factor
    if 'lambda_sample_range' in result:
        result['lambda_sample_range'] = tuple((v * factor for v in result['lambda_sample_range']))
    result['lambda_lower'] = 0.0
    result['maximum_certified'] = False
    result['verdict'] = 'unresolvable' if result['lambda_upper'] < result['threshold'] else 'testable, boundary'
    result.update(physical_correction=correction, physical_energy_factor=factor, physical_upper_bound_certified=False, lambda_best_kind='area-factor-adjusted linear planning energy; physical LR not bounded by the linear model')
    result['assumptions'].append('sharp area factor squared is a planning assumption; not a universal physical-LR bound, especially for signed curvature')
    return result

def evaluate_gate(candidate, stations, noise_points, parameter_box, *, profile=True, contexts=None, physical_correction=False, delta_interval=None):
    """Maximise over explicit alternative samples and finite noise points."""
    if candidate not in CANDIDATES:
        raise ValueError('unknown gate candidate')
    samples = parameter_box.get('samples', [])
    mode = parameter_box.get('mode', 'discrete')
    if mode not in {'discrete', 'continuous'} or not samples:
        raise ValueError('nonempty declared parameter samples required')
    s = np.asarray(stations, float)
    result = dict(candidate=candidate, lambda_best=None, lambda_lower=0.0, lambda_upper=np.inf, argmax_parameters=None, noise_point=None, verdict='testable, boundary', threshold=9.0, parameter_box=parameter_box, station_range=(float(s[0]), float(s[-1])), station_count=len(s), assumptions=['local lateral Gaussian model', 'finite supplied noise confidence points', 'lambda<9 means not reliably resolvable, not undetectable; regular power is below about .85'])
    if delta_interval is None:
        delta_interval = parameter_box.get('bounds', {}).get('delta')
        if delta_interval is None:
            variations = [_variation(candidate, p) for p in samples]
            delta_interval = (-max(variations), max(variations))
    if not noise_points or len(s) < 3:
        result['assumptions'].append('Gaussian energy unavailable; no unresolvable claim')
        return _physical_planning_correction(result, delta_interval) if physical_correction else result
    contexts = [FiniteWindowEnergy(s, p) for p in noise_points] if contexts is None else contexts
    estimates = []
    lower = []
    upper = []
    details = []
    V = parameter_box.get('total_variation_bound', np.inf)
    if any((_variation(candidate, p) > V * (1 + 1e-10) for p in samples)):
        raise ValueError('sample violates declared curvature variation bound')
    for point, context in zip(noise_points, contexts):
        point_values = []
        for params in samples:
            fit = candidate_energy(context, candidate, params, profile=profile)
            value = fit['energy']
            point_values.append(value)
            estimates.append(value)
            lower.append(value if fit['global_null'] else 0.0)
            details.append((dict(params), dict(point), fit))
        upper.append(max(point_values) if mode == 'discrete' else _continuous_upper(context, candidate, parameter_box))
    best = int(np.argmax(estimates))
    params, point, fit = details[best]
    hi = float(max(upper))
    lo = float(max(lower))
    estimate = float(max(estimates))
    hi = max(hi, lo)
    if hi < 9:
        verdict = 'unresolvable'
    elif mode == 'discrete' and lo >= 9 and (min(lower) >= 9):
        verdict = 'testable'
    else:
        verdict = 'testable, boundary'
    result.update(lambda_best=estimate, lambda_lower=lo, lambda_upper=hi, lambda_sample_range=(float(min(estimates)), estimate), argmax_parameters=params, noise_point=point, verdict=verdict, null_kind=fit['null_kind'], null_parameters=fit['null_parameters'], null_global=fit['global_null'], evaluations=len(estimates), maximum_certified=mode == 'discrete' and all((v[2]['global_null'] for v in details)))
    result['assumptions'].append('continuous box bounded by curvature variation and support envelopes' if mode == 'continuous' else 'exhaustive discrete alternative box')
    if not all((v[2]['global_null'] for v in details)):
        result['assumptions'].append('valid null fits give upper distances; global null minima not certified')
    result['lambda_best_kind'] = 'sampled maximum of exact null distances' if all((v[2]['global_null'] for v in details)) else 'sampled maximum of fitted-null upper distances'
    if not profile:
        result['assumptions'].append('production finite valid-null bank; full nonlinear profiles reserved for oracle API')
    return _physical_planning_correction(result, delta_interval) if physical_correction else result

def parameter_boxes(cluster, s, moments=None):
    m = {} if moments is None else moments
    s = np.asarray(s, float)
    window = s[-1] - s[0]
    h = float(np.median(np.diff(s)))
    span = max(float(cluster.pt_station - cluster.pc_station), h)
    raw = m.get('length_equivalent') or cluster.equivalent_length or span
    raw = float(raw) if np.isfinite(raw) and raw > 0 else span
    Lmax = min(window, max(span, 2 * raw))
    Lmin = min(Lmax, max(h, raw / 2))
    Lmid = (Lmin + Lmax) / 2
    center = float(np.clip((cluster.pc_station + cluster.pt_station) / 2, s[0] + Lmax / 2, s[-1] - Lmax / 2))
    interval = (cluster.intervals or {}).get('delta', (cluster.delta, cluster.delta))
    delta = float(cluster.delta or 0.0)
    finite = np.isfinite(interval).all()
    high = max(abs(float(interval[0])), abs(float(interval[1]))) if finite else max(abs(delta), 0.1)
    low = 0.0 if interval[0] <= 0 <= interval[1] else min(abs(float(interval[0])), abs(float(interval[1])))
    if not np.isfinite(low):
        low = 0.0
    sign = np.sign(delta) or 1.0
    jog = m.get('jog') or cluster.jog or 0.0
    V = max(2 * high, 4 * abs(float(jog)) / max(Lmin, h))
    raw_moments = m.get('raw_curvature_moments')
    if raw_moments is not None:
        raw_moments = np.asarray(raw_moments, float)
        if raw_moments.shape == (4,) and np.isfinite(raw_moments).all():
            W = max(float(m.get('window_length', window)), h)
            c = W / 2
            M0, M1, M2, M3 = raw_moments
            central2 = M2 - 2 * c * M1 + c * c * M0
            central3 = M3 - 3 * c * M2 + 3 * c * c * M1 - c ** 3 * M0
            V = max(V, 8 * abs(central2) / (W * W), 16 * abs(central3) / W ** 3)
    if not finite:
        V = np.inf
    D = sign * high
    small = sign * low
    g = center
    boxes = {}

    def box(samples, variation, one_way, assumption):
        return dict(mode='continuous', samples=samples, total_variation_bound=variation, support_bounds=(center - Lmax / 2, center + Lmax / 2), max_support_length=Lmax, one_way=one_way, bounds={'center': (center, center), 'support_length': (Lmin, Lmax), 'delta': tuple((float(v) for v in interval))}, constraints=['curvature total variation <= total_variation_bound', 'support inside support_bounds'], assumption=assumption, open_measured_interval=not finite)
    boxes['curve_vs_angle'] = box([dict(center=center, length=Lmin, delta=small), dict(center=center, length=Lmax, delta=D)], high if finite else np.inf, True, 'measured delta interval and equivalent-length range')
    pair = []
    for fraction, width, null in ((0.5, 0.0, 'angle'), (0.25, 0.15, 'arc'), (0.5, 0.15, 'arc')):
        distance = Lmid * (1 - 2 * width)
        pair.append(dict(center1=center - distance / 2, center2=center + distance / 2, delta1=D * fraction, delta2=D * (1 - fraction), width1=Lmid * width, width2=Lmid * width, pair_kind='angles' if width == 0 else 'arcs', null_kind=null))
    boxes['one_vs_two'] = box(pair, high if finite else np.inf, True, 'same-sign splits 1/4..3/4; angle and arc pairs; separation up to support length')
    boxes['one_vs_two']['bounds'].update(split_share=(0.25, 0.75), separation=(0.0, Lmax), pair_kind=('angles', 'arcs'), null_kind=('angle', 'arc'))

    def two(T, ratio, total, length=Lmid):
        arc = (length - T) / 2
        k1 = total / (arc * (1 + ratio))
        k2 = k1 * ratio
        return dict(gap_start=center - T / 2, L1=arc, L2=arc, T=T, kappa1=k1, kappa2=k2)
    gaps = [two(0.1 * Lmid, 1.0, D), two(0.35 * Lmid, 0.5, D)]
    boxes['tangent_gap'] = box(gaps, high if finite else np.inf, True, 'gap 0..0.35 support, same-sign curvature ratio 0.5..2')
    boxes['tangent_gap']['bounds'].update(T=(0.0, 0.35 * Lmax), curvature_ratio=(0.5, 2.0))
    compounds = [two(0.0, 0.5, D), two(0.0, 2.0, D)]
    boxes['compound'] = box(compounds, high if finite else np.inf, True, 'zero gap; same-sign curvature ratio 0.5..2')
    boxes['compound']['bounds'].update(T=(0.0, 0.0), curvature_ratio=(0.5, 2.0))
    vr = V if np.isfinite(V) else max(2 * high, 1.0)
    reverse = []
    for T in (0.0, 0.25 * Lmid):
        length = (Lmid - T) / 2
        d1 = (sign * vr + delta) / 2
        d2 = (delta - sign * vr) / 2
        reverse.append(dict(gap_start=center - T / 2, L1=length, L2=length, T=T, kappa1=d1 / length, kappa2=d2 / length))
    boxes['reverse'] = box(reverse, V, False, 'opposite signs with/without gap; TV box from delta, jog and twice centered raw-moment scales; two blocks do not span general zero-net zero-jog structures')
    boxes['reverse']['bounds'].update(T=(0.0, 0.25 * Lmax), total_variation=(0.0, V))
    spirals = [dict(center=center, length=Lmid, delta=D, ramp_fraction=f, side=side) for f, side in ((0.1, 'left'), (0.25, 'right'), (0.4, 'both'))]
    boxes['spiral_ends'] = box(spirals, high if finite else np.inf, True, 'each active end ramp occupies 0..0.4 of physical support; linear curvature')
    boxes['spiral_ends']['bounds'].update(ramp_fraction=(0.0, 0.4), side=('left', 'right', 'both'))
    return boxes

def _envelope_many(contexts, envelopes):
    """Exact absolute-innovations bounds, batched over points/envelopes."""
    e = np.asarray(envelopes, float)
    e = e[:, None] if e.ndim == 1 else e
    a = np.array([c.filter.a for c in contexts])
    gain = np.array([c.filter.gain for c in contexts])
    variance = np.array([c.filter.variance for c in contexts])
    state = np.zeros((len(contexts), e.shape[1]))
    value = state.copy()
    for i in range(len(e)):
        prior = abs(a[:, i, None]) * state
        value += (e[i] + prior) ** 2 / variance[:, i, None]
        state = (1 - gain[:, i, None]) * prior + gain[:, i, None] * e[i]
    for j, c in enumerate(contexts):
        if c.zero_noise:
            value[j, np.any(e > 0, axis=0)] = np.inf
    return value

def gate_cluster(xy, left, right, cluster, report, moments=None):
    """Production step 3 from observed xy and measured cluster quantities."""
    if report.observation_model['kind'] == 'exact':
        from .elements import exact_gate_evidence
        return exact_gate_evidence(xy, left, right, report, CANDIDATES)
    s = stations(xy)
    lo = left.vertex_range[0]
    hi = right.vertex_range[1]
    sites = s[lo:hi]
    boxes = parameter_boxes(cluster, sites, moments)
    if report.noise is not None:
        points = list(report.noise.confidence_points)
    else:
        points = []
    original_count = len(points)
    points = _noise_frontier(points)
    contexts = contexts_for_points(sites, points) if len(sites) >= 3 else None
    proposals = [(c, p) for c in CANDIDATES for p in boxes[c]['samples']]
    if contexts:
        support = boxes[CANDIDATES[0]]['support_bounds']
        unit = ((sites >= support[0]) & (sites <= support[1])).astype(float)
        chord = (sites - sites[0]) * (sites[-1] - sites) / (sites[-1] - sites[0])
        bound_values = _envelope_many(contexts, np.c_[chord, unit])
        prepared = _production_design(sites, proposals)
        whitened = whiten_many(contexts, prepared[0])
        for context, values, white in zip(contexts, bound_values, whitened):
            context._gate_curvature_unit_bound = values[0]
            context._gate_support_bounds = tuple(support)
            context._gate_support_envelope = values[1]
            _prepare_production(context, proposals, prepared=prepared, whitened=white)
    physical = report.observation_model['kind'] == 'likelihood' and 'DP_suspected' not in getattr(report, 'flags', [])
    delta_interval = (cluster.intervals or {}).get('delta', (cluster.delta or 0.0, cluster.delta or 0.0))
    results = [evaluate_gate(c, sites, points, boxes[c], profile=False, contexts=contexts, physical_correction=physical, delta_interval=delta_interval) for c in CANDIDATES]
    for result in results:
        result.update(noise_points_supplied=original_count, noise_points_nondominated=len(points))
        result['assumptions'].append('Loewner covariance dominance pruning preserves maximum')
        result['upper_bound_method'] = 'absolute-innovations chord-residual and centroid-support envelopes'
        result['assumptions'].append('chord-residual TV envelope is conservative; no exact hinge-maximum claim')
    return results
