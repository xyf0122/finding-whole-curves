"""Separation energy between candidate alignments under the fitted noise (Theorem 1)."""
from scipy.optimize import minimize
from types import SimpleNamespace
import numpy as np
from .prewhiten import Innovations

def hinge_mean(stations, location):
    """Unit angle-point mean F(delta_location), ."""
    return np.maximum(np.asarray(stations, float) - location, 0.0)

def arc_mean(stations, center, length):
    """Unit-deflection circular-arc mean, exact in 's linear model."""
    x = np.asarray(stations, float) - center
    if length < 0:
        raise ValueError('arc length must be nonnegative')
    if length == 0:
        return np.maximum(x, 0.0)
    return np.where(x <= -length / 2, 0.0, np.where(x >= length / 2, x, (x + length / 2) ** 2 / (2 * length)))

def blocks_mean(stations, blocks):
    """Integrated curvature blocks (left,right,curvature), signed allowed."""
    s = np.asarray(stations, float)
    result = np.zeros_like(s)
    for left, right, curvature in blocks:
        if right < left:
            raise ValueError('reversed curvature block')
        if right > left:
            result += curvature * (right - left) * arc_mean(s, (left + right) / 2, right - left)
    return result

class FiniteWindowEnergy:
    """Actual-station known-covariance metric with reusable O(n) preparation."""

    def __init__(self, stations, point, *, _defer_affine=False):
        self.stations = np.asarray(stations, float)
        self.point = dict(point)
        if len(self.stations) < 3 or np.any(np.diff(self.stations) <= 0):
            raise ValueError('at least three ordered distinct stations required')
        self.span = float(self.stations[-1] - self.stations[0])
        self.x = (self.stations - self.stations[0]) / self.span
        kind = point['kind']
        sw = float(point.get('sigma_w2', 0.0))
        k = float(point.get('kappa', 0.0))
        ell = point.get('ell')
        ell = 1.0 if ell is None else float(ell)
        if kind not in {'white', 'ou', 'brownian'} or sw < 0 or k < 0 or (ell <= 0):
            raise ValueError('invalid covariance point')
        self.zero_noise = sw == 0 and (kind == 'white' or k == 0)
        noise_scale = max(sw, k * ell if kind == 'ou' else k * np.median(np.diff(self.stations)) if kind == 'brownian' else 0.0)
        noise_scale = 1.0 if self.zero_noise else noise_scale
        estimates = {'fitted_family': kind, 'sigma_w': np.sqrt(sw / noise_scale), 'kappa': k / noise_scale, 'ell': ell, 'sigma_c': np.sqrt(k * ell / noise_scale)}
        if self.zero_noise:
            estimates.update(fitted_family='white', sigma_w=1.0)
        self.filter = Innovations(self.stations, SimpleNamespace(model=kind, estimates=estimates))
        self.filter.variance *= noise_scale
        if kind == 'brownian' and sw == 0 and (not self.zero_noise):
            self.filter.variance[0] = max(k * self.span, 1e-30)
        self.X = np.column_stack((np.ones(len(self.x)), self.x, 0.5 * self.x * self.x))
        self.affine = self.X[:, :2]
        if not _defer_affine:
            self.A = self.whiten(self.affine)
            self.Qa = np.linalg.qr(self.A, mode='reduced')[0]
        self._prepared = False
        self._raw_kernel_cache = {}
        self.raw_kernel_cache_limit = 4096
        self._atom_cache = {}
        self.atom_cache_limit = 2048
        self._kernel_axes = np.eye(3)[:2]

    def whiten(self, values):
        """Apply the exact innovations operator; supports many mean columns."""
        return self.filter.apply(values)

    def inversewhiten(self, values):
        """Invert innovations, e.g. to generate exact known-covariance draws."""
        values = np.asarray(values, float)
        vector = values.ndim == 1
        z = values[:, None] if vector else values
        out = np.empty_like(z)
        state = np.zeros(z.shape[1])
        for i in range(len(z)):
            innovation = np.sqrt(self.filter.variance[i]) * z[i]
            prediction = self.filter.a[i] * state
            out[i] = prediction + innovation
            state = prediction + self.filter.gain[i] * innovation
        return out[:, 0] if vector else out

    def project_whitened(self, values, design=None, include_affine=True):
        """Project already-whitened vector/matrix onto a sampled null design."""
        z = np.asarray(values, float)
        d = np.empty((len(self.x), 0)) if design is None else np.asarray(design, float)
        d = d[:, None] if d.ndim == 1 else d
        if include_affine:
            d = np.column_stack((self.affine, d))
        a = self.whiten(d)
        coef = np.linalg.lstsq(a, z, rcond=None)[0] if a.shape[1] else np.empty((0,) + z.shape[1:])
        residual = z - a @ coef
        energy = np.sum(residual * residual, axis=0)
        if self.zero_noise:
            energy = np.where(energy > 1e-22 * np.maximum(1.0, np.sum(z * z, axis=0)), np.inf, 0.0)
        return {'energy': float(energy) if np.ndim(energy) == 0 else energy, 'coefficients': coef, 'residual': residual, 'fitted_mean': d @ coef, 'rank': int(np.linalg.matrix_rank(a)) if a.size else 0}

    def envelope_energy_bound(self, envelope):
        """Rigorous bound on ||Lr||^2 for coordinatewise |r|<=envelope."""
        e = np.asarray(envelope, float)
        if e.shape != self.x.shape or np.any(e < 0):
            raise ValueError('nonnegative station envelope required')
        state = 0.0
        value = 0.0
        for i in range(len(e)):
            prior = abs(self.filter.a[i]) * state
            value += (e[i] + prior) ** 2 / self.filter.variance[i]
            state = (1 - self.filter.gain[i]) * prior + self.filter.gain[i] * e[i]
        return float(np.inf if self.zero_noise and np.any(e) else value)

    def projected_hinge_max(self):
        """Maximum affine-projected hinge energy over the entire window."""
        self._prepare()
        j = np.arange(len(self.x))
        M = self._suffix[j]
        values = M[:, 1, 1] - 2 * self.x * M[:, 0, 1] + self.x * self.x * M[:, 0, 0]
        return float(np.inf if self.zero_noise else max(0.0, np.max(values)) * self.span ** 2)

    def residualize(self, values, design=None, include_affine=True):
        """Whiten and project; output columns are suitable for oracle simulation."""
        z = self.whiten(values)
        if design is None:
            return z - self.Qa @ (self.Qa.T @ z) if include_affine else z
        d = np.asarray(design, float)
        d = d[:, None] if d.ndim == 1 else d
        if include_affine:
            d = np.column_stack((self.affine, d))
        a = self.whiten(d)
        return z - a @ np.linalg.lstsq(a, z, rcond=None)[0]

    def project(self, mean, design=None, include_affine=True):
        """Profile a fixed linear null; energy is exact in the Gaussian model."""
        return self.project_whitened(self.whiten(mean), design, include_affine)

    def _prepare(self):
        if self._prepared:
            return
        n = len(self.x)
        f = self.filter
        X = self.X
        G = np.zeros((n + 1, 3, 3))
        b = np.zeros((n + 1, 3))
        q = np.zeros(n + 1)
        state = np.zeros((n + 1, 3))
        transition = f.a * (1 - f.gain)
        if not np.any(f.a):
            G[:-1] = np.cumsum((np.einsum('ni,nj->nij', X, X) / f.variance[:, None, None])[::-1], axis=0)[::-1]
        else:
            for i in range(n):
                state[i + 1] = transition[i] * state[i] + f.gain[i] * X[i]
            for i in range(n - 1, -1, -1):
                row = X[i]
                a = f.a[i]
                gain = f.gain[i]
                p = transition[i]
                inv = 1 / f.variance[i]
                G[i] = G[i + 1] + (inv + q[i + 1] * gain * gain) * np.outer(row, row) + gain * (np.outer(row, b[i + 1]) + np.outer(b[i + 1], row))
                b[i] = p * b[i + 1] + (q[i + 1] * gain * p - a * inv) * row
                q[i] = a * a * inv + q[i + 1] * p * p
        self._G = G
        self._b = b
        self._state = state
        self._zeros = np.r_[0, np.cumsum(transition == 0)]
        self._logs = np.r_[0, np.cumsum(np.log(np.where(transition > 0, transition, 1.0)))]
        self._affine_inverse = np.linalg.inv(G[0, :2, :2])
        cross = G[:, :2, :] + state[:, :2, None] * b[:, None, :]
        self._cross = cross
        self._suffix = G - np.einsum('nai,ab,nbj->nij', cross, self._affine_inverse, cross)
        self._prepared = True

    def _raw_kernel(self, j, c, k, d):
        if j > k:
            return self._raw_kernel(k, d, j, c)
        key = (j, c.tobytes(), k, d.tobytes())
        if key not in self._raw_kernel_cache:
            value = self._raw_kernel_uncached(j, c, k, d)
            if self.raw_kernel_cache_limit <= 0:
                return value
            if len(self._raw_kernel_cache) >= self.raw_kernel_cache_limit:
                self._raw_kernel_cache.pop(next(iter(self._raw_kernel_cache)))
            self._raw_kernel_cache[key] = value
        return self._raw_kernel_cache[key]

    def _raw_kernel_uncached(self, j, c, k, d):
        if j > k:
            return self._raw_kernel_uncached(k, d, j, c)
        decay = 0.0 if self._zeros[k] > self._zeros[j] else np.exp(self._logs[k] - self._logs[j])
        state = (self._state[k] - decay * self._state[j]) @ c
        return c @ self._G[k] @ d + state * (self._b[k] @ d)

    def _feature(self, location, degree):
        t = (float(location) - self.stations[0]) / self.span
        j = int(np.searchsorted(self.x, t, side='right'))
        if degree == 1:
            c = self.span * np.array([-t, 1.0, 0.0])
        elif degree == 2:
            c = self.span ** 2 * np.array([0.5 * t * t, -t, 1.0])
        else:
            raise ValueError('degrees are 1 (hinge) or 2 (integrated hinge)')
        return (j, c)

    def _kernel_atom(self, location, degree):
        """Reuse exact feature and affine contractions when another atom moves."""
        key = (float(location), int(degree))
        if key not in self._atom_cache:
            j, c = self._feature(location, degree)
            value = (j, c, np.array([self._raw_kernel(0, axis, j, c) for axis in self._kernel_axes]))
            if self.atom_cache_limit <= 0:
                return value
            if len(self._atom_cache) >= self.atom_cache_limit:
                self._atom_cache.pop(next(iter(self._atom_cache)))
            self._atom_cache[key] = value
        return self._atom_cache[key]

    def kernel(self, atom_locations, degrees=None):
        """Affine-projected finite kernel for hinges or half-square hinges."""
        self._prepare()
        locations = np.asarray(atom_locations, float)
        deg = np.ones(len(locations), int) if degrees is None else np.asarray(degrees, int)
        if locations.ndim != 1 or deg.shape != locations.shape:
            raise ValueError('one degree per atom required')
        features = [self._kernel_atom(t, d) for t, d in zip(locations, deg)]
        B = np.empty((len(features), 2))
        K = np.empty((len(features), len(features)))
        for i, (j, c, affine) in enumerate(features):
            B[i] = affine
            for h, (k, d, _) in enumerate(features[:i + 1]):
                K[i, h] = K[h, i] = self._raw_kernel(j, c, k, d)
        answer = K - B @ self._affine_inverse @ B.T
        return (answer + answer.T) / 2

    def energy(self, atom_locations=(), weights=(), blocks=None, nuisance_atoms=None):
        """Energy of atoms plus exact (left,right,curvature) blocks."""
        locations = list(atom_locations)
        w = list(weights)
        degrees = [1] * len(locations)
        if len(locations) != len(w):
            raise ValueError('atom/weight mismatch')
        for left, right, curvature in () if blocks is None else blocks:
            if right < left:
                raise ValueError('reversed curvature block')
            locations.extend([left, right])
            w.extend([curvature, -curvature])
            degrees.extend([2, 2])
        count = len(w)
        nuisance = [] if nuisance_atoms is None else list(nuisance_atoms)
        locations.extend(nuisance)
        degrees.extend([1] * len(nuisance))
        if not count:
            return 0.0
        K = self.kernel(locations, degrees)
        w = np.asarray(w, float)
        value = w @ K[:count, :count] @ w
        if nuisance:
            cross = w @ K[:count, count:]
            value -= cross @ np.linalg.pinv(K[count:, count:]) @ cross
        scale = max(1.0, float(np.max(abs(K[:count, :count]))) * float(w @ w))
        if value < 1e-10 * scale:
            mean = sum((wi * hinge_mean(self.stations, t) for t, wi in zip(atom_locations, weights)), np.zeros(len(self.x)))
            if blocks is not None:
                mean += blocks_mean(self.stations, blocks)
            design = np.column_stack([hinge_mean(self.stations, t) for t in nuisance]) if nuisance else None
            return self.project(mean, design)['energy']
        return float(np.inf if self.zero_noise else max(value, 0.0))

    def best_angle(self, mean, bounds=None):
        """Global best angle point at any location on the finite window."""
        self._prepare()
        residual = self.residualize(mean)
        py = self.filter.transpose(residual)
        rhs = np.vstack((np.r_[np.cumsum(py[::-1])[::-1], 0.0], np.r_[np.cumsum((py * self.x)[::-1])[::-1], 0.0])).T
        lo, hi = (self.stations[0], self.stations[-1]) if bounds is None else bounds
        lo = max(0.0, (lo - self.stations[0]) / self.span)
        hi = min(1.0, (hi - self.stations[0]) / self.span)
        if not lo < hi:
            raise ValueError('angle location bounds must overlap window')
        left = np.maximum(lo, self.x[:-1])
        right = np.minimum(hi, self.x[1:])
        M = self._suffix[1:len(self.x)]
        B = rhs[1:len(self.x), 0]
        A = rhs[1:len(self.x), 1]
        E, D, C = (M[:, 0, 0], M[:, 0, 1], M[:, 1, 1])
        den = B * D - A * E
        roots = np.divide(B * C - A * D, den, out=np.full_like(den, np.nan), where=den != 0)
        roots = roots[(roots > left) & (roots < right)]
        candidates = np.unique(np.r_[lo, hi, self.x[(self.x >= lo) & (self.x <= hi)], roots])
        indices = np.searchsorted(self.x, candidates, side='right')
        M = self._suffix[indices]
        information = M[:, 1, 1] - 2 * candidates * M[:, 0, 1] + candidates * candidates * M[:, 0, 0]
        covariance = rhs[indices, 1] - candidates * rhs[indices, 0]
        rounding_scale = abs(M[:, 1, 1]) + 2 * abs(candidates * M[:, 0, 1]) + candidates * candidates * abs(M[:, 0, 0])
        identifiable = information > 64 * np.finfo(float).eps * rounding_scale
        explained = np.divide(covariance * covariance, information, out=np.zeros_like(covariance), where=identifiable)
        t = float(candidates[int(np.argmax(explained))] * self.span + self.stations[0])
        answer = self.project(mean, hinge_mean(self.stations, t))
        answer.update(location=t, method='global piecewise rational scan')
        return answer

    def best_arc(self, mean, center_bounds=None, length_bounds=None, starts=None, maxiter=180):
        """Profile a simple-arc null by bounded multi-start nonlinear search."""
        cb = (self.stations[0], self.stations[-1]) if center_bounds is None else tuple(center_bounds)
        lb = (max(self.span * 1e-06, 1e-12), 2 * self.span) if length_bounds is None else tuple(length_bounds)
        if cb[0] > cb[1] or not 0 < lb[0] <= lb[1]:
            raise ValueError('invalid arc bounds')
        self._prepare()
        z = self.residualize(mean)
        z2 = float(z @ z)
        py = self.filter.transpose(z)
        moments = np.vstack([np.r_[np.cumsum((py * self.x ** degree)[::-1])[::-1], 0.0] for degree in range(3)]).T

        def objective(v):
            center, length = v
            left = center - length / 2
            right = center + length / 2
            j, c = self._feature(left, 2)
            k, d = self._feature(right, 2)
            bc = self._cross[j] @ c
            bd = self._cross[k] @ d
            difference = bc - bd
            norm = (self._raw_kernel(j, c, j, c) + self._raw_kernel(k, d, k, d) - 2 * self._raw_kernel(j, c, k, d) - difference @ self._affine_inverse @ difference) / (length * length)
            t = (left - self.stations[0]) / self.span
            u = (right - self.stations[0]) / self.span
            cross = self.span ** 2 * (moments[j] @ np.array([t * t, -2 * t, 1.0]) - moments[k] @ np.array([u * u, -2 * u, 1.0])) / (2 * length)
            return max(0.0, z2 - cross * cross / norm) if norm > 0 else z2
        if starts is None:
            center = (cb[0] + cb[1]) / 2
            starts = [(center, np.clip(self.span * f, *lb)) for f in (0.15, 0.4, 0.8)]
        solutions = [minimize(objective, np.clip(start, [cb[0], lb[0]], [cb[1], lb[1]]), method='Nelder-Mead', bounds=[cb, lb], options={'maxiter': maxiter, 'xatol': self.span * 1e-08, 'fatol': 1e-10}) for start in starts]
        best = min(solutions, key=lambda v: v.fun)
        center, length = map(float, best.x)
        result = self.project(mean, arc_mean(self.stations, center, length))
        if self.zero_noise:
            for start in starts:
                candidate = np.clip(start, [cb[0], lb[0]], [cb[1], lb[1]])
                trial = self.project(mean, arc_mean(self.stations, *candidate))
                if trial['energy'] < result['energy']:
                    result = trial
                    center, length = map(float, candidate)
        result.update(center=center, length=length, success=bool(best.success), method='bounded multistart numerical profile', global_optimum_certified=False)
        return result

def whiten_many(contexts, values):
    """Apply same-station point metrics to a shared mean/design matrix."""
    values = np.asarray(values, float)
    vector = values.ndim == 1
    u = values[:, None] if vector else values
    if not contexts:
        return np.empty((0,) + values.shape)
    if any((len(c.stations) != len(u) or not np.array_equal(c.stations, contexts[0].stations) for c in contexts)):
        raise ValueError('batch metrics must share the supplied observation stations')
    a = np.array([c.filter.a for c in contexts])
    gain = np.array([c.filter.gain for c in contexts])
    scale = np.sqrt(np.array([c.filter.variance for c in contexts]))
    if not np.any(a):
        result = u[None, :, :] / scale[:, :, None]
    else:
        result = np.empty((len(contexts),) + u.shape)
        state = np.zeros((len(contexts), u.shape[1]))
        for i in range(len(u)):
            prediction = a[:, i, None] * state
            innovation = u[i] - prediction
            result[:, i, :] = innovation / scale[:, i, None]
            state = prediction + gain[:, i, None] * innovation
    return result[:, :, 0] if vector else result

def contexts_for_points(stations, points):
    """Construct metrics with batched affine whitening and QR preparation."""
    contexts = [FiniteWindowEnergy(stations, p, _defer_affine=True) for p in points]
    if contexts:
        A = whiten_many(contexts, contexts[0].affine)
        Q = np.linalg.qr(A, mode='reduced')[0]
        for context, a, q in zip(contexts, A, Q):
            context.A = a
            context.Qa = q
    return contexts
