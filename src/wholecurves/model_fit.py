"""Least-squares fits of circular and transition elements."""
from scipy.optimize import brentq
from scipy.optimize import minimize
from scipy.optimize import minimize_scalar
from scipy.special import fresnel
from scipy.stats import chi2
import numpy as np
from .energy import FiniteWindowEnergy, arc_mean, blocks_mean, contexts_for_points, hinge_mean, whiten_many
from .resolution import _ramps_mean
MODELS = ('angle_point', 'arc', 'spiral', 'compound', 'broken_back', 'reverse', 'reverse_gap')
_GEOMETRY = {'angle_point': ('center',), 'arc': ('center', 'length'), 'spiral': ('center', 'length', 'fraction_in', 'fraction_out'), 'compound': ('pc', 'junction', 'pt'), 'reverse': ('pc', 'junction', 'pt'), 'broken_back': ('pc', 'junction', 'gap', 'pt'), 'reverse_gap': ('pc', 'junction', 'gap', 'pt')}

def _validate_model_geometry(model, g):
    """The sampled-basis domain checks, without constructing unused columns."""
    if model not in MODELS:
        raise ValueError('unknown inner model')
    if model == 'arc':
        if g['length'] < 0:
            raise ValueError('arc length must be nonnegative')
    elif model == 'spiral':
        L = g['length']
        fi = g.get('fraction_in', 0.0)
        fo = g.get('fraction_out', 0.0)
        if L <= 0 or min(fi, fo) < 0 or fi + fo > 1 + 1e-12:
            raise ValueError('invalid spiral support')
    elif model != 'angle_point':
        a, j, b = (g['pc'], g['junction'], g['pt'])
        gap = g.get('gap', 0.0)
        if not a < j <= j + gap < b:
            raise ValueError('ordered positive arc supports required')

def model_basis(stations, model, geometry):
    """Exact sampled local means, with affine nuisance excluded."""
    s = np.asarray(stations, float)
    g = geometry
    _validate_model_geometry(model, g)
    if model == 'angle_point':
        design = hinge_mean(s, g['center'])[:, None]
    elif model == 'arc':
        design = arc_mean(s, g['center'], g['length'])[:, None]
    elif model == 'spiral':
        L = g['length']
        fi = g.get('fraction_in', 0.0)
        fo = g.get('fraction_out', 0.0)
        a = g['center'] - L / 2
        b = a + L
        li = fi * L
        lo = fo * L
        k = 1 / (L - (li + lo) / 2)
        design = (_ramps_mean(s, a, a + li, 0.0, k) + blocks_mean(s, [(a + li, b - lo, k)]) + _ramps_mean(s, b - lo, b, k, 0.0))[:, None]
    else:
        a, j, b = (g['pc'], g['junction'], g['pt'])
        gap = g.get('gap', 0.0)
        design = np.column_stack((arc_mean(s, (a + j) / 2, j - a), arc_mean(s, (j + gap + b) / 2, b - j - gap)))
    pair = design.shape[1] == 2
    return dict(design=design, amplitude_names=('delta1', 'delta2') if pair else ('delta',), sign_constraint='opposite' if model in {'reverse', 'reverse_gap'} else 'same' if pair else 'free')

def observed_support_feasible(stations, model, geometry):
    """Point-fit search domain: the complete fitted support is observed."""
    g = geometry
    s = np.asarray(stations, float)
    if model == 'line':
        return True
    if model in {'arc', 'spiral', 'angle_point'}:
        length = 0.0 if model == 'angle_point' else g['length']
        a, b = (g['center'] - length / 2, g['center'] + length / 2)
    else:
        a, b = (g['pc'], g['pt'])
    tol = 64 * np.finfo(float).eps * max(1.0, abs(s[0]), abs(s[-1]))
    return bool(np.isfinite([a, b]).all() and s[0] - tol <= a <= b <= s[-1] + tol)

def model_mean(stations, model, parameters):
    """Full lateral mean; slope is per physical station, offset at stations[0]."""
    s = np.asarray(stations, float)
    basis = model_basis(s, model, parameters)
    return parameters.get('offset', 0.0) + parameters.get('slope', 0.0) * (s - parameters.get('station_origin', s[0])) + basis['design'] @ np.array([parameters[n] for n in basis['amplitude_names']])

def _amplitude_fit(G, c, sign_constraint, design=None, response=None):
    """Exact one/two-column cone projection, after profiling the affine part."""
    candidates = [np.zeros(len(c))]
    unconstrained = np.linalg.lstsq(design, response, rcond=64 * np.finfo(float).eps)[0] if design is not None else np.linalg.pinv(G, rcond=1e-12) @ c
    if len(c) == 1 or sign_constraint == 'free' or (unconstrained[0] * unconstrained[1] >= 0 if sign_constraint == 'same' else unconstrained[0] * unconstrained[1] <= 0):
        candidates.append(unconstrained)
    if len(c) == 2:
        for i in range(2):
            v = np.zeros(2)
            if G[i, i] > 0:
                v[i] = c[i] / G[i, i]
            candidates.append(v)
    return min(candidates, key=lambda v: float(np.sum((response - design @ v) ** 2)) if design is not None else float(v @ G @ v - 2 * v @ c))

def _geometry_summary(model, p):
    origin = p.get('station_origin', 0.0)

    def incoming_y(x):
        return p.get('offset', 0.0) + p.get('slope', 0.0) * (x - origin)
    if model == 'angle_point':
        return dict(pc=p['center'], pt=p['center'], pi=p['center'], pi_y=incoming_y(p['center']), delta=p['delta'], radius=None, length=0.0, ls_in=0.0, ls_out=0.0, components=[])
    if model in {'arc', 'spiral'}:
        L = p['length']
        fi = p.get('fraction_in', 0.0)
        fo = p.get('fraction_out', 0.0)
        if not np.isfinite([L, fi, fo]).all() or L < 0 or (model == 'spiral' and (L <= 0 or min(fi, fo) < 0 or fi + fo > 1 + 1e-12)):
            raise ValueError('invalid arc or spiral parameter domain')
        li = L * fi
        lo = L * fo
        effective = L - (li + lo) / 2
        delta = p['delta']
        radius = effective / abs(delta) if delta else np.inf
        pc = p['center'] - L / 2
        pi = pc + (L * L / 2 - L * lo / 2 + (lo * lo - li * li) / 6) / effective if effective > 0 else p['center']
        c = dict(pc=pc, pt=p['center'] + L / 2, pi=pi, pi_y=incoming_y(pi), delta=delta, radius=radius, length=L, ls_in=li, ls_out=lo)
        return {**c, 'components': [dict(c)]}
    j = p['junction']
    gap = p.get('gap', 0.0)
    if not np.isfinite([p['pc'], j, gap, p['pt']]).all() or gap < 0 or (not p['pc'] < j < p['pt'] - gap):
        raise ValueError('invalid ordered pair support')
    components = []
    for a, b, d in ((p['pc'], j, p['delta1']), (j + gap, p['pt'], p['delta2'])):
        pi = (a + b) / 2
        pi_y = incoming_y(pi)
        if components:
            pi_y += p['delta1'] * (pi - components[0]['pi'])
        components.append(dict(pc=a, pt=b, pi=pi, pi_y=pi_y, delta=d, radius=(b - a) / abs(d) if d else np.inf, length=b - a, ls_in=0.0, ls_out=0.0))
    total = p['delta1'] + p['delta2']
    pi = sum((c['delta'] * c['pi'] for c in components)) / total if abs(total) > 1e-12 else None
    return dict(pc=p['pc'], pt=p['pt'], pi=pi, pi_y=incoming_y(pi) if pi is not None else None, delta=total, radius=None, length=p['pt'] - p['pc'], ls_in=0.0, ls_out=0.0, components=components)

class FitProblem:
    """Reusable actual-station GLS fits with joint outer-line nuisance."""

    def __init__(self, stations, ordinates, point, initial=None, support=None):
        self.stations = np.asarray(stations, float)
        self.ordinates = np.asarray(ordinates, float)
        self.point = dict(point)
        if self.ordinates.shape != self.stations.shape or not np.isfinite(self.ordinates).all():
            raise ValueError('finite matching ordinates required')
        self.metric = FiniteWindowEnergy(self.stations, self.point)
        self.span = self.metric.span
        self.initial = {} if initial is None else initial
        self.support = tuple(support) if support is not None else (float(self.stations[0]), float(self.stations[-1]))
        if not self.support[0] < self.support[1]:
            raise ValueError('positive fit support required')
        self._z = self.metric.residualize(self.ordinates)
        self._z2 = float(self._z @ self._z)
        py = self.metric.filter.transpose(self._z)
        x = self.metric.x
        self._moments = np.vstack([np.r_[np.cumsum((py * x ** k)[::-1])[::-1], 0.0] for k in range(3)]).T
        self._cache = {}
        self._profile_references = {}
        self._gram_cache = {}
        self.gram_cache_limit = 2048

    def with_data(self, ordinates, point=None):
        return FitProblem(self.stations, ordinates, self.point if point is None else point, self.initial, self.support)

    def _block_cross(self, a, b):
        values = []
        for t in (a, b):
            x = (t - self.stations[0]) / self.span
            j = np.searchsorted(self.metric.x, x, side='right')
            values.append(self.span ** 2 / 2 * (self._moments[j] @ np.array([x * x, -2 * x, 1.0])))
        return (values[0] - values[1]) / (b - a)

    def _gram(self, model, g):
        """Reuse identical geometry contractions; amplitudes do not enter G,c."""
        key = (model, tuple((g[k] for k in _GEOMETRY[model])))
        if key not in self._gram_cache:
            value = self._gram_uncached(model, g)
            if self.gram_cache_limit <= 0:
                return value
            if len(self._gram_cache) >= self.gram_cache_limit:
                self._gram_cache.pop(next(iter(self._gram_cache)))
            self._gram_cache[key] = value
        return self._gram_cache[key]

    def _gram_uncached(self, model, g):
        if model == 'angle_point':
            t = g['center']
            x = (t - self.stations[0]) / self.span
            j = np.searchsorted(self.metric.x, x, side='right')
            return (self.metric.kernel([t]), np.array([self.span * (self._moments[j, 1] - x * self._moments[j, 0])]))
        if model == 'arc':
            left = g['center'] - g['length'] / 2
            right = g['center'] + g['length'] / 2
            if np.searchsorted(self.stations, left, side='right') == np.searchsorted(self.stations, right, side='left'):
                return self._gram('angle_point', dict(center=g['center']))
        if model == 'arc' and g['length'] > 0:
            self.metric._prepare()
            m = self.metric
            j, c = m._feature(left, 2)
            k, d = m._feature(right, 2)
            cross = m._cross[j] @ c - m._cross[k] @ d
            terms = np.array([m._raw_kernel(j, c, j, c), m._raw_kernel(k, d, k, d), -2 * m._raw_kernel(j, c, k, d), -cross @ m._affine_inverse @ cross])
            difference = float(np.sum(terms))
            norm = difference / g['length'] ** 2
            if difference > 64 * np.finfo(float).eps * np.sum(abs(terms)) / 1e-08:
                return (np.array([[norm]]), np.array([self._block_cross(left, right)]))
            A = m.residualize(model_basis(self.stations, model, g)['design'])
            return (A.T @ A, A.T @ self._z)
        if model == 'spiral':
            A = self.metric.residualize(model_basis(self.stations, model, g)['design'])
            return (A.T @ A, A.T @ self._z)
        blocks = [(g['center'] - g['length'] / 2, g['center'] + g['length'] / 2)] if model == 'arc' else [(g['pc'], g['junction']), (g['junction'] + g.get('gap', 0.0), g['pt'])]
        if any((b - a <= self.span * 1e-10 for a, b in blocks)):
            A = self.metric.residualize(model_basis(self.stations, model, g)['design'])
            return (A.T @ A, A.T @ self._z)
        endpoints = [v for ab in blocks for v in ab]
        K = self.metric.kernel(endpoints, [2] * len(endpoints))
        B = np.zeros((len(endpoints), len(blocks)))
        for i, (a, b) in enumerate(blocks):
            B[2 * i, i] = 1 / (b - a)
            B[2 * i + 1, i] = -1 / (b - a)
        G = B.T @ K @ B
        c = np.array([self._block_cross(a, b) for a, b in blocks])
        if np.any(np.diag(G) <= 0):
            A = self.metric.residualize(model_basis(self.stations, model, g)['design'])
            return (A.T @ A, A.T @ self._z)
        return (G, c)

    def fit_at_geometry(self, model, geometry):
        """Profile affine/amplitudes at fixed geometry, respecting pair signs."""
        basis = model_basis(self.stations, model, geometry)
        A = self.metric.residualize(basis['design'])
        amplitudes = _amplitude_fit(A.T @ A, A.T @ self._z, basis['sign_constraint'], A, self._z)
        inner = basis['design'] @ amplitudes
        aff = self.metric.project(self.ordinates - inner)
        p = {k: float(geometry[k]) for k in _GEOMETRY[model]}
        p.update(zip(basis['amplitude_names'], map(float, amplitudes)))
        p.update(offset=float(aff['coefficients'][0]), slope=float(aff['coefficients'][1] / self.span), station_origin=float(self.stations[0]))
        fitted = inner + aff['fitted_mean']
        residual = self.metric.whiten(self.ordinates - fitted)
        result = dict(model=model, rss=float(residual @ residual), parameters=p, coefficients=np.r_[p['offset'], p['slope'], amplitudes], fitted_mean=fitted, residual=residual, success=True, global_optimum_certified=False, estimator='fixed geometry; exact constrained linear GLS', outer_tangent_rule='jointly refitted affine and inner parameters', conditions=['fixed abscissae and known scalar lateral covariance', 'local lateral model; numerical global optimum not certified'])
        result.update(_geometry_summary(model, p))
        return result

    def _initial_geometry(self, model, initial):
        raw = self.initial if initial is None else initial
        if isinstance(raw, dict) and 'parameters' in raw:
            raw = raw['parameters']
        a, b = self.support
        W = b - a
        center = (a + b) / 2
        length = W * 0.3
        if isinstance(raw, dict):
            center = float(raw.get('center', center))
            length = float(raw.get('length', length))
            if isinstance(raw.get('L0'), dict) and raw['L0'].get('value'):
                length = float(raw['L0']['value'])
        length = np.clip(length, W * 1e-05, 2 * W)
        defaults = dict(center=center, length=length, fraction_in=0.1, fraction_out=0.1, pc=center - length / 2, junction=center, pt=center + length / 2, gap=length * 0.1)
        if isinstance(raw, dict):
            for key in defaults:
                if key in raw and np.isscalar(raw[key]) and np.isfinite(raw[key]):
                    defaults[key] = float(raw[key])
            if isinstance(raw.get('spiral_share'), dict) and raw['spiral_share'].get('value') is not None:
                share = raw['spiral_share']['value']
                defaults['fraction_in'] = defaults['fraction_out'] = share / (1 + share)
        return {k: defaults[k] for k in _GEOMETRY[model]}

    def fit(self, model, initial=None, maxiter=80):
        """Bounded multistart profile fit; finite convergence is reported honestly."""
        g = self._initial_geometry(model, initial)
        if model == 'angle_point':
            fit = self.metric.best_angle(self.ordinates, bounds=self.support)
            answer = self.fit_at_geometry(model, dict(center=fit['location']))
            answer.update(global_optimum_certified=True, estimator='global interval-wise angle GLS')
            return answer
        if model == 'arc':
            a, b = self.support
            W = b - a
            scale = max(self._z2, 1.0)

            def objective(v):
                G, c = self._gram('arc', dict(center=a + W * v[0], length=W * v[1]))
                return max(0.0, self._z2 - c[0] * c[0] / G[0, 0]) / scale if G[0, 0] > 0 else self._z2 / scale
            center = np.clip(g['center'], a, b)
            length = min(g['length'], 2 * min(center - self.stations[0], self.stations[-1] - center))
            starts = [np.clip([(center - a) / W, length * factor / W], [0.0, 1e-08], [1.0, 2.0]) for factor in (0.7, 1.0, 1.3)]
            constraints = [{'type': 'ineq', 'fun': lambda v: np.array([a + W * v[0] - W * v[1] / 2 - self.stations[0], self.stations[-1] - a - W * v[0] - W * v[1] / 2]) / W}]
            opts = [minimize(objective, v, method='SLSQP', bounds=[(0.0, 1.0), (1e-08, 2.0)], constraints=constraints, options={'maxiter': maxiter, 'ftol': 1e-12}) for v in starts]
            best = min(opts, key=lambda result: result.fun)
            answer = self.fit_at_geometry(model, dict(center=a + W * best.x[0], length=W * best.x[1]))
            answer.update(success=bool(best.success) and observed_support_feasible(self.stations, model, answer['parameters']), estimator='bounded multistart numerical GLS profile')
            return answer
        names = _GEOMETRY[model]
        a, b = self.support
        W = b - a

        def encode(g):
            return np.array([g[k] if k.startswith('fraction') else g[k] / W if k in {'length', 'gap'} else (g[k] - a) / W for k in names])

        def decode(v):
            return {k: float(v[i] if k.startswith('fraction') else W * v[i] if k in {'length', 'gap'} else a + W * v[i]) for i, k in enumerate(names)}
        bounds = [(0.0, 0.999999) if k.startswith('fraction') else (1e-08, 2.0) if k == 'length' else (0.0, 1.0) for k in names]

        def valid(v):
            p = decode(v)
            shape = p['fraction_in'] + p['fraction_out'] <= 1 if model == 'spiral' else p['pc'] < p['junction'] and p['junction'] + p.get('gap', 0.0) < p['pt']
            return shape and observed_support_feasible(self.stations, model, p)
        scale = max(self._z2, 1.0)

        def objective(v):
            if not valid(v):
                return 1000000.0 + float(v @ v)
            p = decode(v)
            G, c = self._gram(model, p)
            constraint = 'free' if model == 'spiral' else 'opposite' if model.startswith('reverse') else 'same'
            amps = _amplitude_fit(G, c, constraint)
            return max(0.0, self._z2 + float(amps @ G @ amps - 2 * amps @ c)) / scale
        v0 = np.clip(encode(g), *[np.array([v[i] for v in bounds]) for i in (0, 1)])
        if not valid(v0):
            g.update(pc=a + 0.2 * W, junction=a + 0.5 * W, pt=a + 0.8 * W, gap=0.05 * W, center=(a + b) / 2, length=0.6 * W, fraction_in=0.1, fraction_out=0.1)
            v0 = encode(g)
        starts = [v0]
        if model == 'spiral':
            for fraction in (0.0, 0.3):
                v = v0.copy()
                v[-2:] = fraction
                starts.append(v)
        else:
            for shift in (-0.08, 0.08):
                v = v0.copy()
                v[names.index('junction')] = np.clip(v[names.index('junction')] + shift, 0.05, 0.95)
                starts.append(v)
        optimizations = [minimize(objective, start, method='Nelder-Mead', bounds=bounds, options={'maxiter': maxiter, 'xatol': 1e-07, 'fatol': 1e-11}) for start in starts]
        best = min(optimizations, key=lambda r: r.fun)
        answer = self.fit_at_geometry(model, decode(best.x))
        answer.update(success=bool(best.success) and observed_support_feasible(self.stations, model, answer['parameters']), estimator='bounded multistart numerical GLS profile')
        return answer

    def _linearization_geometry(self, fit):
        p = fit['parameters']
        model = fit['model']
        amps = model_basis(self.stations, model, p)['amplitude_names']
        names = ('offset', 'slope', *amps, *_GEOMETRY[model])
        key = (model, tuple((float(p[k]) for k in names)))
        if key in self._cache:
            return self._cache[key]
        values = np.array([p[k] for k in names])
        scales = np.array([max(np.std(self.ordinates), 1.0) if k == 'offset' else 1 / self.span if k == 'slope' else 0.1 if k.startswith('delta') or k.startswith('fraction') else self.span for k in names])
        J = np.zeros((len(self.stations), len(names)))
        for j, k in enumerate(names):
            step = 1e-05 * scales[j]
            up = p.copy()
            down = p.copy()
            up[k] += step
            down[k] -= step
            try:
                J[:, j] = (model_mean(self.stations, model, up) - model_mean(self.stations, model, down)) / (2 * step)
            except ValueError:
                try:
                    J[:, j] = (model_mean(self.stations, model, up) - model_mean(self.stations, model, p)) / step
                except ValueError:
                    J[:, j] = (model_mean(self.stations, model, p) - model_mean(self.stations, model, down)) / step
        gradients = {}
        summary = _geometry_summary(model, p)
        quantities = ['delta', 'pc', 'pt', 'pi', 'pi_y', 'length', 'radius', 'ls_in', 'ls_out'] + [f'{k}{i + 1}' for i in range(len(summary['components'])) for k in ('delta', 'pc', 'pt', 'pi', 'pi_y', 'length', 'radius')]
        for quantity in quantities:
            base = self._quantity(p, model, quantity)
            if base is None:
                continue
            grad = np.zeros(len(names))
            for j, k in enumerate(names):
                step = 1e-05 * scales[j]
                up = p.copy()
                down = p.copy()
                up[k] += step
                down[k] -= step
                try:
                    grad[j] = (self._quantity(up, model, quantity) - self._quantity(down, model, quantity)) / (2 * step)
                except (ValueError, TypeError):
                    try:
                        grad[j] = (self._quantity(up, model, quantity) - base) / step
                    except (ValueError, TypeError):
                        try:
                            grad[j] = (base - self._quantity(down, model, quantity)) / step
                        except (ValueError, TypeError):
                            grad[j] = np.nan
            gradients[quantity] = grad
        data = dict(parameter_names=names, values=values, jacobian=J, scales=scales, derived_gradients=gradients)
        self._cache[key] = data
        return data

    @staticmethod
    def _linearization_covariance(data, metric, whitened=None, include_influence=True):
        J = data['jacobian']
        scales = data['scales']
        names = data['parameter_names']
        gradients = data['derived_gradients']
        A = metric.whiten(J) * scales if whitened is None else whitened * scales
        U, sv, V = np.linalg.svd(A, full_matrices=False)
        tol = max(sv[0] * 1e-09, 1e-30)
        good = sv > tol
        inverse = V[good].T / sv[good] @ U[:, good].T
        influence = metric.filter.transpose(inverse.T).T * scales[:, None] if include_influence else None
        cov = inverse @ inverse.T * scales[:, None] * scales[None, :]
        if metric.zero_noise:
            cov[:] = 0.0
        nullspace = np.linalg.qr(V[good].T, mode='complete')[0][:, int(sum(good)):]
        variances = {}
        for quantity, grad in gradients.items():
            unresolved = np.any(abs(nullspace.T @ (grad * scales)) > 1e-07 * max(1.0, np.linalg.norm(grad * scales)))
            variances[quantity] = np.inf if unresolved or not np.isfinite(grad).all() else float(grad @ cov @ grad)
        return dict(parameter_names=names, values=data['values'], jacobian=J, covariance=cov, influence=influence, derived_gradients=gradients, derived_variances=variances, rank=int(sum(good)), dimension=len(names), null_space=nullspace, conditions='local identified fixed-membership Gaussian information, not a profile interval')

    def local_linearization(self, fit, point=None):
        """Joint affine/amplitude/geometry information; local delta method only."""
        metric = self.metric if point is None else FiniteWindowEnergy(self.stations, point)
        return self._linearization_covariance(self._linearization_geometry(fit), metric)

    def batch_linearizations(self, fit, points, include_influence=False):
        """Same fitted-model local information at all finite confidence points."""
        data = self._linearization_geometry(fit)
        metrics = contexts_for_points(self.stations, points)
        whitened = whiten_many(metrics, data['jacobian'])
        return [self._linearization_covariance(data, metric, A, include_influence) for metric, A in zip(metrics, whitened)]

    @staticmethod
    def _quantity(p, model, quantity):
        summary = _geometry_summary(model, p)
        if quantity[-1:] in ('1', '2'):
            index = int(quantity[-1]) - 1
            return summary['components'][index][quantity[:-1]] if index < len(summary['components']) else None
        return summary.get(quantity)

    def profile_statistic(self, fit, quantity, value, point=None, maxiter=70):
        """Constrained LR at one quantity value, using the interval's same core."""
        return self.profile_interval(fit, quantity, point, maxiter=maxiter, _profile_value=value)

    def profile_reference(self, fit, point=None, maxiter=70):
        """Cached joint fit/information at one profile covariance point."""
        noise_point = self.point if point is None else point
        model = fit['model']
        supplied = fit['parameters']
        a, b = self.support
        W = b - a
        try:
            model_basis(self.stations, model, supplied)
            if model in {'arc', 'spiral', 'angle_point'}:
                inside = a <= supplied['center'] <= b and (model == 'angle_point' or 0 <= supplied['length'] <= 2 * W)
            else:
                inside = a <= supplied['pc'] and supplied['pt'] <= b
            inside = inside and observed_support_feasible(self.stations, model, supplied)
        except ValueError:
            inside = False
        if not inside:
            return dict(valid=False, status='outside_profile_search_domain', problem=None, fit=None, linearization=None)
        key = (fit['model'], tuple(sorted(((k, float(v)) for k, v in fit['parameters'].items()))), tuple(sorted(noise_point.items())), maxiter)
        if key not in self._profile_references:
            problem = self if noise_point == self.point else self.with_data(self.ordinates, noise_point)
            ref = problem.fit(fit['model'], initial=fit, maxiter=maxiter)
            candidate = problem.fit_at_geometry(fit['model'], fit['parameters'])
            if candidate['rss'] < ref['rss']:
                candidate['success'] = bool(ref['success'])
                candidate['reference_note'] = 'retained lower-RSS valid supplied geometry'
                ref = candidate
            self._profile_references[key] = (problem, ref, problem.local_linearization(ref))
        problem, ref, linear = self._profile_references[key]
        if not ref['success']:
            return dict(valid=False, status='reference_fit_not_converged', problem=problem, fit=ref, linearization=None)
        return dict(valid=True, status='valid', problem=problem, fit=ref, linearization=linear)

    def profile_interval(self, fit, quantity='radius', point=None, critical=None, maxiter=70, _profile_value=None):
        """Reoptimize nuisance under a quantity equality, then invert LR<=critical."""
        critical = float(chi2.ppf(0.95, 1) if critical is None else critical)
        reference = self.profile_reference(fit, point, maxiter)
        if not reference['valid']:
            lower = 0.0 if quantity.startswith(('radius', 'length', 'ls_')) else -np.inf
            if reference['status'] == 'outside_profile_search_domain':
                return dict(interval=(lower, np.inf), statistic=np.nan, status=reference['status'], profile_points=[], critical=critical, conditions=['selected geometry lies outside the declared numerical profile domain; interval left open'])
            return dict(interval=(lower, np.inf), statistic=np.nan, status=reference['status'], profile_points=[], critical=critical, reference_rss=reference['fit']['rss'], reference_fit_converged=False, conditions=['nonconverged reference fit; profile left open'])
        problem, ref, linear = (reference[k] for k in ('problem', 'fit', 'linearization'))
        model = fit['model']
        p = ref['parameters']
        target = self._quantity(p, model, quantity)
        if target is None or not np.isfinite(target):
            return dict(interval=(0.0, np.inf), statistic=np.nan, status='unidentified', profile_points=[], critical=critical)
        baseline = ref['rss']
        variance = linear['derived_variances'].get(quantity, np.inf)
        sd = np.sqrt(variance) if np.isfinite(variance) else max(abs(target), self.span)
        records = []
        last = p.copy()
        profile_cache = {}
        amps = model_basis(self.stations, model, p)['amplitude_names']
        names = (*amps, *_GEOMETRY[model])
        W = problem.support[1] - problem.support[0]
        a, b = problem.support
        scales = np.array([max(abs(p[k]), 0.02) if k.startswith('delta') else 1.0 if k.startswith('fraction') else W for k in names])
        shift = np.array([0.0 if k.startswith('delta') or k.startswith('fraction') or k in {'length', 'gap'} else a for k in names])
        bounds = [(-100.0, 100.0) if k.startswith('delta') else (0.0, 1.0) if k.startswith('fraction') else (1e-10, 2.0) if k == 'length' else (0.0, 1.0) for k in names]

        def decode(v):
            return {**p, **dict(zip(names, map(float, shift + scales * v)))}

        def objective(v):
            try:
                pp = decode(v)
                _validate_model_geometry(model, pp)
                G, c = problem._gram(model, pp)
                weights = np.array([pp[k] for k in amps])
                if len(weights) == 2 and (weights.prod() < 0 if model in {'compound', 'broken_back'} else weights.prod() > 0):
                    return 1000000000000.0
                return max(0.0, problem._z2 + float(weights @ G @ weights - 2 * weights @ c)) / max(1.0, problem._z2)
            except ValueError:
                return 1000000000000.0

        def evaluate_profile(value):
            nonlocal last
            if quantity in {'radius', 'radius1'} and model == 'arc' and (value == 0):
                rss = problem.metric.best_angle(problem.ordinates)['energy']
                records.append((value, rss - baseline))
                return rss - baseline - critical
            if quantity.startswith('radius') and np.isinf(value):
                return problem._z2 - baseline - critical
            if quantity in {'radius', 'radius1'} and model == 'arc':
                delta_scale = max(abs(p['delta']), 0.01)
                v0 = np.array([(last['center'] - a) / W, abs(last['delta']) / delta_scale])

                def radius_objective(v):
                    L = value * delta_scale * v[1]
                    geometry = dict(center=a + W * v[0], length=L)
                    G, c = problem._gram('arc', geometry)
                    amplitude = delta_scale * v[1]
                    return max(0.0, problem._z2 - 2 * amplitude * abs(c[0]) + amplitude * amplitude * G[0, 0]) / max(1.0, problem._z2)
                upper_delta = 2 * W / (value * delta_scale)
                v0 = np.clip(v0, [0.0, 1e-10], [1.0, upper_delta])
                constraint = {'type': 'ineq', 'fun': lambda v: np.array([a + W * v[0] - value * delta_scale * v[1] / 2 - problem.stations[0], problem.stations[-1] - a - W * v[0] - value * delta_scale * v[1] / 2]) / W}
                opt = minimize(radius_objective, v0, method='SLSQP', bounds=[(0.0, 1.0), (1e-10, upper_delta)], constraints=[constraint], options={'maxiter': maxiter, 'ftol': 1e-12})
                if not opt.success:
                    records.append((float(value), np.nan))
                    return np.nan
                center = a + W * opt.x[0]
                L = value * delta_scale * opt.x[1]
                G, c = problem._gram('arc', dict(center=center, length=L))
                last = {**p, 'center': center, 'length': L, 'delta': np.sign(c[0]) * delta_scale * opt.x[1]}
                rss = radius_objective(opt.x) * max(1.0, problem._z2)
                records.append((float(value), float(rss - baseline)))
                return rss - baseline - critical
            arc_quantity = quantity[:-1] if quantity.endswith('1') else quantity
            if model == 'arc' and arc_quantity in {'pc', 'pt', 'pi', 'length'}:
                minimum_length = W * 1e-10
                if arc_quantity == 'pc':
                    if not problem.stations[0] <= value <= problem.stations[-1]:
                        records.append((float(value), np.nan))
                        return np.nan
                    low = max(minimum_length, 2 * (a - value))
                    high = min(2 * W, 2 * (b - value), problem.stations[-1] - value)
                    geometry = lambda t: dict(center=value + t / 2, length=t)
                    seed = last['length']
                elif arc_quantity == 'pt':
                    if not problem.stations[0] <= value <= problem.stations[-1]:
                        records.append((float(value), np.nan))
                        return np.nan
                    low = max(minimum_length, 2 * (value - b))
                    high = min(2 * W, 2 * (value - a), value - problem.stations[0])
                    geometry = lambda t: dict(center=value - t / 2, length=t)
                    seed = last['length']
                elif arc_quantity == 'pi':
                    if not a <= value <= b:
                        records.append((float(value), np.nan))
                        return np.nan
                    low, high = (minimum_length, min(2 * W, 2 * (value - problem.stations[0]), 2 * (problem.stations[-1] - value)))
                    geometry = lambda t: dict(center=value, length=t)
                    seed = last['length']
                else:
                    if not minimum_length <= value <= 2 * W:
                        records.append((float(value), np.nan))
                        return np.nan
                    low, high = (max(a, problem.stations[0] + value / 2), min(b, problem.stations[-1] - value / 2))
                    geometry = lambda t: dict(center=t, length=value)
                    seed = last['center']
                if not low < high:
                    records.append((float(value), np.nan))
                    return np.nan

                def scalar_objective(t):
                    G, c = problem._gram('arc', geometry(t))
                    return max(0.0, problem._z2 - c[0] * c[0] / G[0, 0]) / max(1.0, problem._z2) if G[0, 0] > 0 else problem._z2 / max(1.0, problem._z2)
                optimum = minimize_scalar(scalar_objective, bounds=(low, high), method='bounded', options={'maxiter': maxiter, 'xatol': max(W * 1e-07, 1e-09)})
                if not optimum.success:
                    records.append((float(value), np.nan))
                    return np.nan
                seed = float(np.clip(seed, low, high))
                coordinate = float(optimum.x)
                if scalar_objective(seed) < optimum.fun:
                    width = (high - low) / 5
                    local = minimize_scalar(scalar_objective, bounds=(max(low, seed - width), min(high, seed + width)), method='bounded', options={'maxiter': maxiter, 'xatol': max(W * 1e-07, 1e-09)})
                    coordinate = min((coordinate, seed, float(local.x)), key=scalar_objective)
                gg = geometry(coordinate)
                G, c = problem._gram('arc', gg)
                last = {**p, **gg, 'delta': float(c[0] / G[0, 0]) if G[0, 0] > 0 else 0.0}
                rss = scalar_objective(coordinate) * max(1.0, problem._z2)
                records.append((float(value), float(rss - baseline)))
                return rss - baseline - critical
            if model == 'arc' and arc_quantity == 'delta':
                if value == 0:
                    records.append((float(value), float(problem._z2 - baseline)))
                    return problem._z2 - baseline - critical

                def delta_objective(v):
                    gg = dict(center=a + W * v[0], length=W * v[1])
                    G, c = problem._gram('arc', gg)
                    return max(0.0, problem._z2 - 2 * value * c[0] + value * value * G[0, 0]) / max(1.0, problem._z2)
                v0 = np.clip([(last['center'] - a) / W, last['length'] / W], [0.0, 1e-10], [1.0, 2.0])
                constraint = {'type': 'ineq', 'fun': lambda v: np.array([a + W * v[0] - W * v[1] / 2 - problem.stations[0], problem.stations[-1] - a - W * v[0] - W * v[1] / 2]) / W}
                optimum = minimize(delta_objective, v0, method='SLSQP', bounds=[(0.0, 1.0), (1e-10, 2.0)], constraints=[constraint], options={'maxiter': maxiter, 'ftol': 1e-12})
                if not optimum.success:
                    records.append((float(value), np.nan))
                    return np.nan
                last = {**p, 'center': a + W * optimum.x[0], 'length': W * optimum.x[1], 'delta': float(value)}
                rss = delta_objective(optimum.x) * max(1.0, problem._z2)
                records.append((float(value), float(rss - baseline)))
                return rss - baseline - critical
            v0 = (np.array([last[k] for k in names]) - shift) / scales
            qscale = max(abs(target), sd, 1.0)

            def equality(v):
                try:
                    return (problem._quantity(decode(v), model, quantity) - value) / qscale
                except (ValueError, TypeError):
                    return 1000000.0

            def observed_margins(v):
                pp = decode(v)
                low, high = (pp['center'] - pp.get('length', 0.0) / 2, pp['center'] + pp.get('length', 0.0) / 2) if model in {'arc', 'spiral', 'angle_point'} else (pp['pc'], pp['pt'])
                return np.array([low - problem.stations[0], problem.stations[-1] - high]) / W
            constraints = [{'type': 'eq', 'fun': equality}, {'type': 'ineq', 'fun': observed_margins}]
            if model == 'spiral':
                constraints.append({'type': 'ineq', 'fun': lambda v: 1 - decode(v)['fraction_in'] - decode(v)['fraction_out']})
            elif model in {'compound', 'broken_back', 'reverse', 'reverse_gap'}:

                def ordered(v):
                    pp = decode(v)
                    return np.array([pp['junction'] - pp['pc'], pp['pt'] - pp['junction'] - pp.get('gap', 0.0)]) / W - 1e-10
                constraints.append({'type': 'ineq', 'fun': ordered})
            opt = minimize(objective, v0, method='SLSQP', bounds=bounds, constraints=constraints, options={'maxiter': maxiter, 'ftol': 1e-11})
            valid = bool(opt.success) and abs(equality(opt.x)) < 1e-05 and observed_support_feasible(problem.stations, model, decode(opt.x))
            if valid:
                try:
                    pp = decode(opt.x)
                    _validate_model_geometry(model, pp)
                    weights = np.array([pp[k] for k in amps])
                    valid = len(weights) != 2 or (weights.prod() >= 0 if model in {'compound', 'broken_back'} else weights.prod() <= 0)
                except ValueError:
                    valid = False
            if valid:
                last = decode(opt.x)
            rss = objective(opt.x) * max(1.0, problem._z2) if valid else np.nan
            records.append((float(value), float(rss - baseline)))
            return rss - baseline - critical

        def profile(value):
            nonlocal last
            value = float(value)
            if value in profile_cache:
                result, state = profile_cache[value]
                last = state.copy()
                return result
            if profile_cache:
                nearest = min(profile_cache, key=lambda x: abs(x - value))
                last = profile_cache[nearest][1].copy()
            result = evaluate_profile(value)
            if np.isfinite(result):
                profile_cache[value] = (result, last.copy())
            return result
        if _profile_value is not None:
            statistic = profile(float(_profile_value)) + critical
            return dict(statistic=float(max(0.0, statistic)) if np.isfinite(statistic) else np.nan, value=float(_profile_value), quantity=quantity, status='bounded_numerical_profile' if np.isfinite(statistic) else 'numerical_profile_failed', reference_rss=baseline, reference_fit_converged=ref['success'], profile_points=records, point=dict(problem.point), global_optimum_certified=False)
        lower = 0.0 if quantity.startswith('radius') or quantity.startswith('length') or quantity.startswith('ls_') else -np.inf
        upper = np.inf
        step = max(np.sqrt(critical) * sd, abs(target) * 0.05, self.span * 1e-08)
        for side in (-1, 1):
            previous = target
            previous_f = -critical
            found = False
            for k in range(10):
                trial = target + side * step * 2 ** k
                if side < 0 and np.isfinite(lower):
                    trial = max(lower, trial)
                value = profile(trial)
                if not np.isfinite(value):
                    break
                if value > 0:
                    try:
                        root = brentq(profile, min(previous, trial), max(previous, trial), xtol=max(1e-07, abs(target) * 1e-07), maxiter=35)
                    except (ValueError, RuntimeError):
                        break
                    if side < 0:
                        lower = root
                    else:
                        upper = root
                    found = True
                    break
                previous, previous_f = (trial, value)
                if side < 0 and trial == lower:
                    found = True
                    break
        return dict(interval=(float(lower), float(upper)), status='bounded_numerical_profile', profile_points=records, critical=critical, reference_rss=baseline, reference_fit_converged=ref['success'], point=dict(problem.point), global_optimum_certified=False, conditions=['reoptimized joint affine, amplitude and geometry nuisance', 'local chi-square profile calibration', 'unsearched or failed tails are open'])

def exact_radius_from_tangents(pi, pc, pt, delta, tolerance=1e-08):
    """labelled exact circular endpoints and fixed outer tangents."""
    d = abs(float(delta))
    pi = np.asarray(pi, float)
    pc = np.asarray(pc, float)
    pt = np.asarray(pt, float)
    if not 0 < d < np.pi:
        raise ValueError('0<abs(delta)<pi required')
    t1 = np.linalg.norm(pi - pc)
    t2 = np.linalg.norm(pi - pt)
    if abs(t1 - t2) > tolerance * max(t1, t2, 1.0):
        raise ValueError('circular tangent lengths disagree')
    radius = (t1 + t2) / (2 * np.tan(d / 2))
    if abs(np.linalg.norm(pt - pc) - 2 * radius * np.sin(d / 2)) > tolerance * max(t1, t2, 1.0):
        raise ValueError('endpoint chord and supplied deflection disagree')
    return dict(radius=float(radius), length=float(radius * d), delta=float(delta), status='exact_labelled_circle', conditions='known circular family, labelled exact endpoints, fixed tangent lines')

def spiral_tangent_length(radius, delta, ls):
    """Exact symmetric physical clothoid layout, monotone inversion."""
    R = float(radius)
    d = abs(float(delta))
    ls = float(ls)
    if R <= 0 or not 0 < d < np.pi or (not 0 <= ls <= R * d):
        raise ValueError('symmetric clothoid domain required')
    if ls == 0:
        return R * np.tan(d / 2)
    scale = np.sqrt(np.pi * R * ls)
    S, C = fresnel(ls / scale)
    x = scale * C
    y = scale * S
    theta = ls / (2 * R)
    return float((R * np.cos(theta) + y) * np.tan(d / 2) + x - R * np.sin(theta))

def circle_radius(core_vertices, tolerance=1e-07):
    """Radius of a labelled exact concyclic core, with a residual check."""
    p = np.asarray(core_vertices, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 3:
        raise ValueError('>=3 labelled core vertices required')
    origin = p[0]
    q = p - origin
    scale = max(float(np.max(np.linalg.norm(q, axis=1))), 1e-30)
    u = q / scale
    center, residuals, rank, _ = np.linalg.lstsq(2 * u, np.sum(u * u, axis=1), rcond=None)
    if rank < 2:
        raise ValueError('circular core is collinear')
    radii = np.linalg.norm(u - center, axis=1) * scale
    radius = float(np.mean(radii))
    if radius <= 0 or np.max(abs(radii - radius)) > tolerance * max(radius, 1.0):
        raise ValueError('core vertices are not concyclic')
    return radius

def exact_spiral_length(radius, delta, tangent_length, *, labelled=False, core_vertices=None, tolerance=1e-07):
    """symmetric SAS only; requires >=3 labelled exact core vertices."""
    if not labelled or core_vertices is None or len(core_vertices) < 3:
        raise ValueError('labelled components and >=3 circular-core vertices required')
    computed = circle_radius(core_vertices, tolerance)
    if abs(computed - radius) > tolerance * max(1.0, radius):
        raise ValueError('labelled core inconsistent with supplied circle radius')
    limit = radius * abs(delta)
    lo = spiral_tangent_length(radius, delta, 0.0)
    hi = spiral_tangent_length(radius, delta, limit)
    if not lo <= tangent_length <= hi:
        raise ValueError('tangent length outside symmetric spiral domain')
    ls = brentq(lambda length: spiral_tangent_length(radius, delta, length) - tangent_length, 0.0, limit, xtol=1e-11)
    return dict(ls_in=float(ls), ls_out=float(ls), radius=float(radius), status='exact_labelled_symmetric_spiral', conditions='known symmetric SAS family, fixed exact tangents, >=3 labelled concyclic core vertices')

def corridor_radius_interval(stations, ordinates, delta, center, width, incoming=(0.0, 0.0)):
    """exact set inversion in the matched-abscissa LINEAR corridor."""
    s = np.asarray(stations, float)
    y = np.asarray(ordinates, float)
    D = abs(float(delta))
    eps = float(width)
    if len(s) < 2 or np.any(np.diff(s) <= 0) or y.shape != s.shape or (D == 0) or (eps < 0):
        raise ValueError('fixed nonzero delta, ordered stations and nonnegative width required')
    sign = np.sign(delta)
    y = sign * (y - incoming[0] - incoming[1] * (s - s[0]))
    slopes = np.diff(y) / np.diff(s)

    def violations(L):
        residual = D * arc_mean(s, center, L) - y
        if L == 0 and s[0] < center < s[-1]:
            residual = np.r_[residual, -np.interp(center, s, y)]
        if L > 0:
            x = center - L / 2 + slopes * L / D
            valid = (x > s[:-1]) & (x < s[1:]) & (x > center - L / 2) & (x < center + L / 2)
            extra = D * arc_mean(x[valid], center, L) - (y[:-1][valid] + slopes[valid] * (x[valid] - s[:-1][valid]))
            residual = np.r_[residual, extra]
        return (float(np.max(-residual) - eps), float(np.max(residual) - eps))
    hi = max(s[-1] - s[0], 1.0)
    while violations(hi)[1] <= 0 and hi < 1000000000000.0:
        hi *= 2
    lower0, upper0 = violations(0.0)
    low = 0.0 if lower0 <= 0 else brentq(lambda L: violations(L)[0], 0.0, hi) if violations(hi)[0] <= 0 else np.inf
    high = brentq(lambda L: violations(L)[1], 0.0, hi) if upper0 <= 0 < violations(hi)[1] else np.inf if upper0 <= 0 else -np.inf
    feasible = low <= high
    return dict(interval=(float(low / D), float(high / D)) if feasible else None, length_interval=(float(low), float(high)) if feasible else None, status='matched_abscissa_set' if feasible else 'empty_corridor_set', conditions='fixed tangent polygon; pointwise lateral corridor; simple-arc linear model')
