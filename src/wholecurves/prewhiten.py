"""Banded whitening of vertex residuals under the fitted noise."""
from scipy.linalg import solve_banded
from scipy.linalg.lapack import dgbsv
from scipy.linalg.lapack import dpttrf
import numpy as np
from . import recurrences as _recurrences

def _innovation_arrays(s, kind, white_variance, correlated_variance, kappa, ell):
    """Shared exact scalar-state Kalman coefficients, batched over rows."""
    s = np.asarray(s, float)
    batch, n = s.shape
    sw = np.broadcast_to(np.asarray(white_variance, float), (batch,))
    level = np.broadcast_to(np.asarray(correlated_variance, float), (batch,))
    k = np.broadcast_to(np.asarray(kappa, float), (batch,))
    length = np.broadcast_to(np.asarray(ell, float), (batch,))
    a = np.zeros((batch, n))
    gain = np.zeros_like(a)
    variance = np.empty_like(a)
    if kind not in {'ou', 'brownian'}:
        variance[:] = np.maximum(sw[:, None], 1e-20)
        return (a, gain, variance)
    ds = np.diff(s, axis=1)
    if kind == 'ou':
        a[:, 1:] = np.exp(-ds / length[:, None])
        process = level[:, None] * -np.expm1(-2 * ds / length[:, None])
        pred = level.copy()
    else:
        a[:, 1:] = 1.0
        process = 2 * k[:, None] * ds
        pred = np.zeros(batch)
    if np.all(sw == 0) and np.all((pred == 0) | (pred >= 1e-20)) and np.all((process == 0) | (process >= 1e-20)):
        variance[:, 0] = np.maximum(pred, 1e-20)
        variance[:, 1:] = np.maximum(process, 1e-20)
        gain[:, 0] = pred > 0
        gain[:, 1:] = process > 0
        return (a, gain, variance)
    if np.all(pred == 0) and np.all(process == 0):
        variance[:] = np.maximum(sw[:, None], 1e-20)
        return (a, gain, variance)
    if batch <= max(32, 4 * n) and np.all(sw >= 1e-20):
        diagonal = np.empty_like(variance)
        diagonal[:, 0] = pred + sw
        diagonal[:, 1:] = sw[:, None] + process + a[:, 1:] ** 2 * sw[:, None]
        offdiagonal = a[:, 1:] * sw[:, None]
        valid = True
        for row in range(batch):
            pivots, _, info = dpttrf(diagonal[row].copy(), offdiagonal[row].copy(), overwrite_d=1, overwrite_e=1)
            if info or not np.isfinite(pivots).all():
                valid = False
                break
            variance[row] = pivots
        if valid:
            difference = variance[:, 1:] - sw[:, None]
            cancellation = difference <= 128 * np.finfo(float).eps * np.maximum(variance[:, 1:], sw[:, None])
            if not np.any(cancellation) and np.all(variance >= 1e-20):
                gain[:, 0] = pred / variance[:, 0]
                gain[:, 1:] = difference / variance[:, 1:]
                return (a, gain, variance)
    for i in range(n):
        if i:
            pred = a[:, i] ** 2 * post + process[:, i - 1]
        F = np.maximum(pred + sw, 1e-20)
        variance[:, i] = F
        gain[:, i] = pred / F
        post = (1 - gain[:, i]) * pred
    return (a, gain, variance)

def _solve_innovation_band(lu, band, rhs):
    """Use SciPy's real general-banded LAPACK path on valid bidiagonal input."""
    lower, upper = lu
    if lu not in ((1, 0), (0, 1)) or type(band) is not np.ndarray or type(rhs) is not np.ndarray or (band.dtype != np.float64) or (rhs.dtype != np.float64) or (band.ndim != 2) or (rhs.ndim != 2) or (band.shape != (2, len(rhs))) or (len(rhs) < 2) or (not rhs.shape[1]) or (not band.flags.aligned) or (not rhs.flags.aligned) or (not np.isfinite(band).all()) or (not np.isfinite(rhs).all()):
        return solve_banded(lu, band, rhs, check_finite=False)
    storage = np.zeros((2 * lower + upper + 1, band.shape[1]), dtype=np.float64)
    storage[lower:, :] = band
    _, _, result, info = dgbsv(lower, upper, storage, rhs, overwrite_ab=True, overwrite_b=False)
    if info:
        return solve_banded(lu, band, rhs, check_finite=False)
    return result

def _innovation_operator(a, gain, variance, u, transpose=False):
    """Exact banded Kalman operator/adjoint for matrix columns."""
    if not np.any(a):
        return u / np.sqrt(variance[:, None])
    band = np.zeros((2, len(u)))
    if not transpose:
        band[0] = 1.0
        band[1, :-1] = -a[1:] * (1 - gain[1:])
        state = _solve_innovation_band((1, 0), band, gain[:, None] * u)
        prior = np.vstack((np.zeros((1, u.shape[1])), state[:-1]))
        return (u - a[:, None] * prior) / np.sqrt(variance[:, None])
    z = u / np.sqrt(variance[:, None])
    band[1] = 1.0
    band[0, 1:] = -a[:-1] * (1 - gain[:-1])
    adjoint = _solve_innovation_band((0, 1), band, -a[:, None] * z)
    following = np.vstack((adjoint[1:], np.zeros((1, u.shape[1]))))
    return z + gain[:, None] * following

class Innovations:
    """Kalman innovations operator L with L C L.T=I, in O(n) storage."""

    def __init__(self, s, noise=None):
        s = np.asarray(s, float)
        self.s = s
        n = len(s)
        if n < 2 or np.any(np.diff(s) <= 0):
            raise ValueError('ordered distinct stations required')
        e = {} if noise is None else noise.estimates
        kind = 'white' if noise is None else e.get('fitted_family', noise.model)
        sw = 1.0 if noise is None else (e.get('sigma_w') or 0.0) ** 2
        level = (e.get('sigma_c') or 0.0) ** 2
        aa, gg, vv = _innovation_arrays(s[None, :], kind, sw, level, e.get('kappa') or 0.0, e.get('ell') or 1.0)
        self.a, self.gain, self.variance = (aa[0], gg[0], vv[0])

    def apply(self, values):
        """Apply L to one vector or a matrix of design/data columns."""
        values = np.asarray(values, float)
        vector = values.ndim == 1
        u = values[:, None] if vector else values
        if len(u) != len(self.s):
            raise ValueError('station/value mismatch')
        out = _innovation_operator(self.a, self.gain, self.variance, u)
        return out[:, 0] if vector else out

    def transpose(self, values):
        """Apply L.T, the reverse adjoint of the innovations recursion."""
        values = np.asarray(values, float)
        vector = values.ndim == 1
        v = values[:, None] if vector else values
        if len(v) != len(self.s):
            raise ValueError('station/value mismatch')
        out = _innovation_operator(self.a, self.gain, self.variance, v, True)
        return out[:, 0] if vector else out

    def precision(self, values):
        return self.transpose(self.apply(values))

    def suffix_gram(self, X):
        """All suffix X'QX for designs set to zero before the suffix, O(n)."""
        X = np.asarray(X, float)
        d = X.shape[1]
        n = len(X)
        if not np.any(self.a):
            answer = np.zeros((n + 1, d, d))
            answer[:-1] = np.cumsum((np.einsum('ni,nj->nij', X, X) / self.variance[:, None, None])[::-1], axis=0)[::-1]
            return answer
        if X.ndim == 2 and self.a.shape == self.gain.shape == self.variance.shape and (self.a.ndim == 1) and (n <= len(self.a)) and all((np.isfinite(arr).all() for arr in (X, self.a, self.gain, self.variance))) and np.all(self.variance > 0):
            kernels = _recurrences.compiled()
            if kernels is not None:
                gram = kernels.suffix_gram(np.ascontiguousarray(X), self.a, self.gain, self.variance)
                if np.isfinite(gram).all():
                    return gram
        answer = np.zeros((n + 1, d, d))
        b = np.zeros(d)
        c = 0.0
        for i in range(n - 1, -1, -1):
            x = X[i]
            a = self.a[i]
            K = self.gain[i]
            p = a * (1 - K)
            inv = 1 / self.variance[i]
            answer[i] = answer[i + 1] + (inv + c * K * K) * np.outer(x, x) + K * (np.outer(x, b) + np.outer(b, x))
            b = p * b + (c * K * p - a * inv) * x
            c = a * a * inv + c * p * p
        return answer

class PrefixGLS:
    """O(1) line-window fits after one O(n) innovations/prefix pass."""

    def __init__(self, s, values, noise=None):
        self.s = np.asarray(s, float)
        self.x = self.s - self.s[0]
        self.filter = Innovations(self.s, noise)
        y = np.asarray(values, float)
        self.vector = y.ndim == 1
        y = y[:, None] if self.vector else y
        self.X = np.c_[np.ones(len(s)), self.x]
        transformed = self.filter.apply(np.c_[self.X, y])
        self.A = transformed[:, :2]
        self.y = transformed[:, 2:]
        products = np.einsum('ni,nj->nij', transformed, transformed)
        self.prefix = np.concatenate((np.zeros((1, products.shape[1], products.shape[2])), np.cumsum(products, axis=0)))

    def windows(self, lo, hi):
        """Vectorized conditional GLS coefficients and covariance per window."""
        lo = np.asarray(lo)
        hi = np.asarray(hi)
        G = self.prefix[hi] - self.prefix[lo]
        I = G[..., :2, :2]
        rhs = G[..., :2, 2:]
        det = I[..., 0, 0] * I[..., 1, 1] - I[..., 0, 1] ** 2
        valid = det > np.maximum(1e-28, 1e-13 * abs(I[..., 0, 0] * I[..., 1, 1]))
        inv = np.zeros_like(I)
        safe = np.where(valid, det, 1.0)
        inv[..., 0, 0] = I[..., 1, 1] / safe
        inv[..., 1, 1] = I[..., 0, 0] / safe
        inv[..., 0, 1] = inv[..., 1, 0] = -I[..., 0, 1] / safe
        inv = np.where(valid[..., None, None], inv, np.inf)
        beta = np.einsum('...ij,...jk->...ik', np.where(np.isfinite(inv), inv, 0), rhs)
        slope_only = ~valid & (I[..., 1, 1] > 1e-20) & (abs(I[..., 0, 0]) < 1e-08 * np.maximum(I[..., 1, 1], 1.0))
        beta[..., 1, :] = np.where(slope_only[..., None], rhs[..., 1, :] / np.maximum(I[..., 1, 1, None], 1e-20), beta[..., 1, :])
        inv[..., 1, 1] = np.where(slope_only, 1 / np.maximum(I[..., 1, 1], 1e-20), inv[..., 1, 1])
        return (beta[..., 0] if self.vector else beta, inv)

    def window(self, lo, hi):
        return self.windows(int(lo), int(hi))

def hinge_information_points(stations, points):
    """Actual Gaussian hinge information at every knot and covariance point."""
    s = np.asarray(stations, float)
    n = len(s)
    count = len(points)
    if n < 3 or np.any(np.diff(s) <= 0):
        raise ValueError('hinges need >=3 ordered stations')
    if not count:
        return np.empty((0, n - 2))
    T = float(s[-1] - s[0])
    x = (s - s[0]) / T
    ds = np.diff(s)
    kinds = np.array([p['kind'] for p in points])
    white = kinds == 'white'
    brown = kinds == 'brownian'
    ou = kinds == 'ou'
    if not np.all(white | brown | ou):
        raise ValueError('unknown covariance family')
    sw = np.array([p['sigma_w2'] for p in points], float)
    kappa = np.array([p['kappa'] for p in points], float)
    ell = np.array([p['ell'] if p['ell'] is not None else 1.0 for p in points], float)
    level = np.where(ou, kappa * ell, 0.0)
    scale = np.maximum(sw, np.where(ou, level, kappa * np.median(ds)))
    zero = scale == 0
    scale = np.where(zero, 1.0, scale)
    sw = sw / scale
    kappa = kappa / scale
    level = level / scale
    aa = np.zeros((count, n))
    aa[~white, 1:] = 1.0
    aa[ou, 1:] = np.exp(-ds[None, :] / ell[ou, None])
    process = np.zeros((count, n))
    process[brown, 1:] = 2 * kappa[brown, None] * ds
    process[ou, 1:] = level[ou, None] * -np.expm1(-2 * ds[None, :] / ell[ou, None])
    kernels = None
    if np.isfinite(T) and all((np.isfinite(v).all() for v in (aa, process, level, sw, x, scale))):
        kernels = _recurrences.compiled()
    if kernels is None:
        result, uncertain = _hinge_information_numpy(aa, process, level, sw, x, T, scale, zero)
    else:
        result, mask = kernels.hinge_information(aa, process, level, sw, x, T, scale, zero)
        reversed_knots, point_indices = np.nonzero(mask[:, ::-1].T)
        uncertain = [(int(j), n - 2 - int(k)) for k, j in zip(reversed_knots, point_indices)]
    if uncertain:
        from types import SimpleNamespace
        cache = {}
        for j, knot in uncertain:
            if j not in cache:
                point = points[j]
                kind = point['kind']
                el = point['ell']
                e = dict(sigma_w=np.sqrt(point['sigma_w2']), kappa=point['kappa'], fitted_family=kind)
                if kind == 'ou':
                    e.update(ell=el, sigma_c=np.sqrt(point['kappa'] * el))
                filt = Innovations(s, SimpleNamespace(model=kind, estimates=e))
                design = filt.apply(np.c_[np.ones(n), x])
                cache[j] = (filt, design)
            filt, design = cache[j]
            hinge = filt.apply(np.maximum(s - s[knot], 0.0))
            residual = hinge - design @ np.linalg.lstsq(design, hinge, rcond=None)[0]
            result[j, knot - 1] = float(residual @ residual)
    result[zero] = np.inf
    return result

def _hinge_information_numpy(aa, process, level, sw, x, T, scale, zero):
    """Direct NumPy forward/backward recurrences and uncertain knot order."""
    count, n = aa.shape
    gain = np.zeros((count, n))
    inverse = np.empty((count, n))
    m0 = np.empty((count, n))
    m1 = np.empty((count, n))
    astate = np.zeros(count)
    bstate = np.zeros(count)
    post = np.zeros(count)
    I00 = np.zeros(count)
    I01 = np.zeros(count)
    I11 = np.zeros(count)
    for i in range(n):
        a = aa[:, i]
        pred = level if i == 0 else a * a * post + process[:, i]
        inv = 1 / np.maximum(pred + sw, 1e-20)
        K = pred * inv
        e0 = 1 - a * astate
        e1 = x[i] - a * bstate
        I00 += e0 * e0 * inv
        I01 += e0 * e1 * inv
        I11 += e1 * e1 * inv
        astate = a * astate + K * e0
        bstate = a * bstate + K * e1
        m0[:, i] = astate
        m1[:, i] = bstate
        gain[:, i] = K
        inverse[:, i] = inv
        post = (1 - K) * pred
    det = I00 * I11 - I01 * I01
    A00 = np.zeros(count)
    A01 = np.zeros(count)
    A11 = np.zeros(count)
    b0 = np.zeros(count)
    b1 = np.zeros(count)
    c = np.zeros(count)
    result = np.empty((count, n - 2))
    uncertain = []
    for i in range(n - 1, 0, -1):
        a = aa[:, i]
        K = gain[:, i]
        inv = inverse[:, i]
        p = a * (1 - K)
        u = x[i]
        factor = inv + c * K * K
        A00 += factor + 2 * K * b0
        A01 += factor * u + K * (b1 + u * b0)
        A11 += factor * u * u + 2 * K * u * b1
        term = c * K * p - a * inv
        b0 = p * b0 + term
        b1 = p * b1 + term * u
        c = a * a * inv + c * p * p
        knot = i - 1
        if knot == 0:
            continue
        t = x[knot]
        linear = b1 - t * b0
        norm = A11 - 2 * t * A01 + t * t * A00
        cross0 = A01 - t * A00 + m0[:, knot] * linear
        cross1 = A11 - t * A01 + m1[:, knot] * linear
        profile = norm - (I11 * cross0 * cross0 - 2 * I01 * cross0 * cross1 + I00 * cross1 * cross1) / det
        result[:, knot - 1] = profile * T * T / scale
        bad = ~np.isfinite(profile) | (profile <= np.maximum(abs(norm) * 1e-10, 1e-24))
        uncertain.extend(((int(j), knot) for j in np.flatnonzero(bad & ~zero)))
    return (result, uncertain)
