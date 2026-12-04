"""Noise calibration from straight stretches: white, Ornstein-Uhlenbeck and Brownian vertex error (Section 3.1)."""
from dataclasses import dataclass
from dataclasses import field
from scipy.linalg import cho_solve
from scipy.linalg.lapack import dpotrf
from scipy.linalg.lapack import dpotrs
from scipy.optimize import brentq
from scipy.optimize import minimize
from scipy.stats import chi2
from scipy.stats import norm
import numpy as np
from .geometry import stations
from .lineage import clean_xy, coordinate_precision
T_MIN, N_MIN, MAX_VERTICES, MAX_TANGENTS = (50.0, 6, 41, 4)

@dataclass
class NoiseReport:
    model: str = 'insufficient'
    estimates: dict = field(default_factory=dict)
    standard_errors: dict = field(default_factory=dict)
    upper_bounds: dict = field(default_factory=dict)
    bound_method: str = 'unavailable'
    alpha1: float = 0.05
    bonferroni: bool = True
    tangents_used: int = 0
    vertices_used: int = 0
    iterations: int = 0
    tangent_ranges: list = field(default_factory=list)
    variogram: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    restricted_nll: dict = field(default_factory=dict)
    certificate_model: str | None = None
    policy: str | None = None
    bootstrap_replicates: int = 0
    bootstrap_lr_cutoff: float | None = None
    confidence_points: list = field(default_factory=list)
    confidence_diagnostics: dict = field(default_factory=dict)

def _scale_upper(nu, alpha):
    """exact scale pivot for a fixed Gaussian covariance shape."""
    return nu / chi2.ppf(alpha, nu)

def _reml_factor(c):
    """Same lower, uncleaned POTRF used by SciPy for REML float64 blocks."""
    factor, info = dpotrf(c, lower=True, overwrite_a=False, clean=False)
    if info > 0:
        raise np.linalg.LinAlgError(f'{info}-th leading minor of the array is not positive definite')
    if info < 0:
        raise ValueError(f'LAPACK reported an illegal value in {-info}-th argument on entry to "POTRF".')
    return (factor, True)

def _reml_solve(cf, b):
    """Same POTRS solve without overwriting the factor or its right-hand side."""
    c, lower = cf
    if np.iscomplexobj(b):
        return cho_solve(cf, b, check_finite=False)
    result, info = dpotrs(c, b, lower=lower, overwrite_b=False)
    if info != 0:
        raise ValueError(f'illegal value in {-info}th argument of internal potrs')
    return result

@dataclass
class _CalibrationFitCache:
    """Work arrays for one physical calibration fit on a fixed design and draw."""
    grid_factors: dict = field(default_factory=dict)
    ou_shapes: dict = field(default_factory=dict)
    identities: dict = field(default_factory=dict)
    likelihoods: dict = field(default_factory=dict)

class REMLProblem:
    """Independent pooled (station, lateral ordinate) tangents, line removed."""

    def __init__(self, tangents, h=None, *, _fit_cache=None):
        self._fit_cache = _fit_cache
        self.blocks = []
        for s, y in tangents:
            s, y = (np.asarray(s, float), np.asarray(y, float))
            if len(s) < 4 or s.shape != y.shape or np.any(np.diff(s) <= 0) or (not np.isfinite(s).all()) or (not np.isfinite(y).all()):
                raise ValueError('tangents need >=4 ordered finite samples')
            s = s - s[0]
            X = np.column_stack((np.ones(len(s)), s / max(s[-1], 1e-12)))
            Q = np.linalg.qr(X, mode='complete')[0][:, 2:]
            D = abs(s[:, None] - s[None, :])
            self.blocks.append(dict(s=s, Q=Q, D=D, z=Q.T @ y, brown=Q.T @ -D @ Q))
        if not self.blocks:
            raise ValueError('no calibration tangents')
        self.nu = sum((len(b['z']) for b in self.blocks))
        self.h = float(h if h is not None else np.median(np.concatenate([np.diff(b['s']) for b in self.blocks])))
        self.T = max((b['s'][-1] for b in self.blocks))
        self.ell_bounds = (self.h / 10, self.T * 10000.0)
        self.bank = []
        ell_grid = np.geomspace(*self.ell_bounds, 11)
        for kind, ells in (('white', [None]), ('brownian', [None]), ('ou', ell_grid)):
            for ell in ells:
                for r in [0.0] if kind == 'white' else [0.0, 0.1, 1.0, 10.0, 100.0]:
                    factors, logdet = self._factor_covariances(kind, ell, r)
                    inverses = [_reml_solve(cf, np.eye(len(cf[0]))) for cf in factors]
                    self.bank.append((kind, ell, r, float(logdet), inverses))
                    if _fit_cache is not None:
                        _fit_cache.grid_factors[kind, ell, r] = (factors, logdet)

    def _factor_covariances(self, kind, ell, r):
        factors = [_reml_factor(c) for c in self._covariances(kind, ell, r)]
        logdet = sum((2 * np.log(np.diag(cf[0])).sum() for cf in factors))
        return (factors, logdet)

    def _ou_shapes(self, ell):
        cache = self._fit_cache
        if cache is not None and ell in cache.ou_shapes:
            return cache.ou_shapes[ell]
        shapes = [b['Q'].T @ (ell * np.expm1(-b['D'] / ell)) @ b['Q'] for b in self.blocks]
        if cache is not None:
            if len(cache.ou_shapes) >= 16:
                del cache.ou_shapes[next(iter(cache.ou_shapes))]
            cache.ou_shapes[ell] = shapes
        return shapes

    def _covariances(self, kind, ell, r):
        result = []
        shapes = self._ou_shapes(ell) if kind not in ('white', 'brownian') else None
        cache = self._fit_cache
        for i, b in enumerate(self.blocks):
            n = len(b['z'])
            if cache is None:
                identity = np.eye(n)
            else:
                if n not in cache.identities:
                    cache.identities[n] = np.eye(n)
                identity = cache.identities[n]
            if kind == 'white':
                c = identity
            elif kind == 'brownian':
                c = b['brown'].copy()
            else:
                c = shapes[i]
            if kind != 'white':
                c = c + self.h * r * identity
            result.append((c + c.T) / 2)
        return result

    def set_ordinates(self, ys):
        """Reuse fixed designs/grid factors across Monte Carlo draws."""
        if self._fit_cache is not None:
            self._fit_cache.likelihoods.clear()
        for b, y in zip(self.blocks, ys, strict=True):
            b['z'] = b['Q'].T @ np.asarray(y)

    def _likelihood(self, kind, ell, r):
        key = (kind, ell, r)
        cache = self._fit_cache
        if cache is not None and key in cache.likelihoods:
            return cache.likelihoods[key]
        try:
            if cache is not None and key in cache.grid_factors:
                factors, logdet = cache.grid_factors[key]
            else:
                factors, logdet = self._factor_covariances(kind, ell, r)
            q = sum((b['z'] @ _reml_solve(cf, b['z']) for b, cf in zip(self.blocks, factors)))
            scale = max(float(q / self.nu), 1e-30)
            value = (0.5 * (logdet + self.nu * (np.log(scale) + 1)), scale)
        except np.linalg.LinAlgError:
            value = (np.inf, np.nan)
        if cache is not None:
            cache.likelihoods[key] = value
        return value

    def _grid(self, model='auto'):
        result = []
        for kind, ell, r, logdet, inverses in self.bank:
            if model != 'auto' and kind != model.removesuffix('_no_nugget'):
                continue
            if model.endswith('no_nugget') and r != 0:
                continue
            q = sum((b['z'] @ inv @ b['z'] for b, inv in zip(self.blocks, inverses)))
            scale = max(float(q / self.nu), 1e-30)
            result.append(dict(kind=kind, ell=ell, r=r, nll=0.5 * (logdet + self.nu * (np.log(scale) + 1)), scale=scale))
        return result

    def _refine(self, row):
        kind = row['kind']
        if kind == 'white' or (kind == 'brownian' and row['r'] == 0):
            return dict(row)
        has_r = row['r'] > 0
        bounds = ([tuple(np.log(self.ell_bounds))] if kind == 'ou' else []) + ([(np.log(1e-07), np.log(10000.0))] if has_r else [])
        x0 = ([np.log(row['ell'])] if kind == 'ou' else []) + ([np.log(row['r'])] if has_r else [])

        def decode(x):
            return (np.exp(x[0]) if kind == 'ou' else None, np.exp(x[-1]) if has_r else 0.0)
        fit = minimize(lambda x: self._likelihood(kind, *decode(x))[0], x0, method='Nelder-Mead', bounds=bounds, options=dict(maxiter=55, xatol=0.015, fatol=1e-05))
        ell, r = decode(fit.x)
        nll, scale = self._likelihood(kind, ell, r)
        return dict(kind=kind, ell=ell, r=r, nll=nll, scale=scale)

    def _information(self, row):
        kind, ell, r, scale = (row[k] for k in ('kind', 'ell', 'r', 'scale'))
        dim = 1 + (kind == 'ou') + (r > 0)
        info = np.zeros((dim, dim))
        for b, c in zip(self.blocks, self._covariances(kind, ell, r)):
            ds = [c]
            if kind == 'ou':
                de = ell * np.expm1(-b['D'] / ell) + b['D'] * np.exp(-b['D'] / ell)
                ds.append(b['Q'].T @ de @ b['Q'])
            if r > 0:
                ds.append(self.h * r * np.eye(len(c)))
            cf = _reml_factor(c)
            products = [_reml_solve(cf, d) for d in ds]
            for i in range(dim):
                for j in range(dim):
                    info[i, j] += 0.5 * np.trace(products[i] @ products[j])
        try:
            covariance = np.linalg.inv(info)
            if np.min(np.linalg.eigvalsh(covariance)) <= 0:
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            return dict(kappa=np.inf, sigma_w=np.inf, log_S0=np.inf)

        def sd(g):
            return np.sqrt(max(0, float(np.asarray(g) @ covariance @ np.asarray(g))))
        ksd = 0.0 if kind == 'white' else scale * sd([1] + [0] * (dim - 1))
        sw = np.sqrt(scale if kind == 'white' else scale * self.h * r)
        gsw = [0.5] + [0] * (dim - 1)
        if r > 0:
            gsw[-1] = 0.5
        swsd = sw * sd(gsw)
        gs = [1.0] + [0] * (dim - 1)
        if kind == 'brownian':
            logs = np.inf
        else:
            if kind == 'ou':
                factor = lambda el, rr: self.h * (self.h * rr + el / np.tanh(self.h / (2 * el)))
                eps = 0.0001
                gs[1] = (np.log(factor(ell * np.exp(eps), r)) - np.log(factor(ell * np.exp(-eps), r))) / (2 * eps)
                if r > 0:
                    gs[-1] = self.h ** 2 * r / factor(ell, r)
            logs = sd(gs)
        return dict(kappa=float(ksd), sigma_w=float(swsd), log_S0=float(logs))

    def _profile_upper(self, row, grid, field, alpha, general=False, cutoff=None):
        """Profile-LR upper endpoint, nuisance-grid seeded and refined."""
        cutoff = norm.ppf(1 - alpha) ** 2 / 2 if cutoff is None else cutoff
        kind = row['kind']

        def bound(ell, r):
            nll, scale = self._likelihood(kind, ell, r)
            slack = cutoff - (nll - row['nll'])
            if slack < 0:
                return -1000000.0 - slack * -1000.0
            target = 2 * slack / self.nu
            x = brentq(lambda v: v + np.exp(-v) - 1 - target, 0, max(2.0, target + 2)) if target > 1e-14 else 0.0
            factor = 1.0 if field == 'kappa' else self.h * (self.h * r + ell / np.tanh(self.h / (2 * ell)))
            return np.log(scale) + x + np.log(factor)
        pool = [v for v in grid if v['kind'] == kind] + [row]
        best = max(pool, key=lambda v: bound(v['ell'], v['r']))
        value = bound(best['ell'], best['r'])
        nuisance_edge = False
        starts = [best, row]
        for initial in starts:
            free_r = general or row['r'] > 0
            x0 = ([np.log(initial['ell'])] if kind == 'ou' else []) + ([np.log(max(initial['r'], 1e-07))] if free_r else [])
            bs = ([tuple(np.log(self.ell_bounds))] if kind == 'ou' else []) + ([(np.log(1e-07), np.log(10000.0))] if free_r else [])
            if not x0:
                continue

            def decode(x):
                return (np.exp(x[0]) if kind == 'ou' else None, np.exp(x[-1]) if free_r else 0.0)
            opt = minimize(lambda x: -bound(*decode(x)), x0, method='Nelder-Mead', bounds=bs, options=dict(maxiter=45, xatol=0.02, fatol=0.0001))
            opt_ell, opt_r = decode(opt.x)
            opt_value = bound(opt_ell, opt_r)
            nuisance_edge |= opt_r >= 9990.0 and opt_value > -1000000.0
            value = max(value, opt_value)
        if kind == 'ou' and field == 'S0':
            edge = min((self._likelihood(kind, self.ell_bounds[1], v['r'])[0] for v in pool))
            if edge - row['nll'] <= cutoff:
                return np.inf
        if kind == 'ou' and field == 'kappa':
            edge = min((self._likelihood(kind, self.ell_bounds[0], v['r'])[0] for v in pool))
            if edge - row['nll'] <= cutoff:
                return np.inf
        if nuisance_edge or best['r'] >= 10000.0 or (not np.isfinite(value)):
            return np.inf
        return float(np.exp(value))

    def fit(self, model='auto', alpha1=0.05, bonferroni=True, bounds=True):
        """Fit white, Brownian+nugget and OU+nugget by pooled Gaussian REML."""
        if not 0 < alpha1 < 0.5:
            raise ValueError('alpha1 must lie in (0,.5)')
        if model == 'general':
            return self.fit_general(alpha1, bonferroni, bounds)
        if model not in {'auto', 'white', 'brownian', 'brownian_no_nugget', 'ou', 'ou_no_nugget'}:
            raise ValueError(model)
        grid = self._grid(model)
        candidates = {}
        for kind in ('white', 'brownian', 'ou') if model == 'auto' else (model.removesuffix('_no_nugget'),):
            rows = [v for v in grid if v['kind'] == kind]
            zero = self._refine(min((v for v in rows if v['r'] == 0), key=lambda v: v['nll']))
            if kind == 'white' or model.endswith('no_nugget'):
                candidates[kind] = zero
                continue
            nugget = self._refine(min((v for v in rows if v['r'] > 0), key=lambda v: v['nll']))
            candidates[kind] = nugget if 2 * (zero['nll'] - nugget['nll']) > chi2.ppf(0.95, 1) else zero
        if model == 'auto':
            row = candidates['brownian']
            if 2 * (row['nll'] - candidates['ou']['nll']) > chi2.ppf(0.95, 1):
                row = candidates['ou']
            if 2 * (candidates['white']['nll'] - row['nll']) <= chi2.ppf(0.99, 2):
                row = candidates['white']
        else:
            row = candidates[model.removesuffix('_no_nugget')]
        kind, ell, r, scale = (row[k] for k in ('kind', 'ell', 'r', 'scale'))
        sw2 = scale if kind == 'white' else scale * self.h * r
        S0 = self.h * sw2 if kind == 'white' else np.inf if kind == 'brownian' else self.h * (sw2 + scale * ell / np.tanh(self.h / (2 * ell)))
        report = NoiseReport(model=kind, alpha1=alpha1, bonferroni=bonferroni, tangents_used=len(self.blocks), vertices_used=self.nu + 2 * len(self.blocks), estimates=dict(kappa=0.0 if kind == 'white' else scale, sigma_w=float(np.sqrt(sw2)), sigma_c=None if kind != 'ou' else float(np.sqrt(scale * ell)), ell=ell, S0=float(S0), h=self.h), standard_errors=self._information(row), restricted_nll={k: float(v['nll']) for k, v in candidates.items()})
        report.flags = ['independent_tangent_pooling_assumed', 'information_sd_not_finite_sample_guarantee']
        if model == 'auto':
            report.flags += ['model_selection_LR_asymptotic_heuristic', 'bounds_conditional_on_selected_model']
        if ell is not None and (ell > 0.9 * self.ell_bounds[1] or ell < 1.01 * self.ell_bounds[0]):
            report.flags.append('ell_search_boundary_S0_weakly_identified')
        alpha = alpha1 / 2 if bonferroni else alpha1
        if kind == 'brownian':
            report.flags.append('Brownian_S0_nonstationary_infinite')
        if not bounds:
            return report
        if kind == 'white' or (kind == 'brownian' and r == 0):
            upper = scale * _scale_upper(self.nu, alpha)
            report.bound_method = 'chi_square_fixed_shape'
            report.upper_bounds = dict(kappa=np.inf if kind == 'white' else upper, S0=self.h * upper if kind == 'white' else np.inf, sigma_w=float(np.sqrt(upper)) if kind == 'white' else 0.0)
        else:
            report.bound_method = 'profile_LR_asymptotic'
            report.upper_bounds = dict(kappa=self._profile_upper(row, grid, 'kappa', alpha), S0=np.inf if kind == 'brownian' else self._profile_upper(row, grid, 'S0', alpha), sigma_w=None)
        if not np.isfinite(report.upper_bounds['S0']):
            report.flags.append('S0_unbounded')
        return report

    def fit_general(self, alpha1=0.05, bonferroni=True, bounds=True, critical_value=None):
        """profile the full OU+nugget family, including boundaries."""
        if not 0 < alpha1 < 0.5:
            raise ValueError('alpha1 must lie in (0,.5)')
        grid = self._grid()
        rows = []
        for kind in ('white', 'brownian', 'ou'):
            for nugget in (False,) if kind == 'white' else (False, True):
                pool = [v for v in grid if v['kind'] == kind and (v['r'] > 0) == nugget]
                rows.append(self._refine(min(pool, key=lambda v: v['nll'])))
        best = min(rows, key=lambda v: v['nll'])
        by_kind = {k: min((v for v in rows if v['kind'] == k), key=lambda v: v['nll']) for k in ('white', 'brownian', 'ou')}
        descriptive = 'ou' if 2 * (by_kind['brownian']['nll'] - by_kind['ou']['nll']) > chi2.ppf(0.95, 1) else 'brownian'
        if 2 * (by_kind['white']['nll'] - by_kind[descriptive]['nll']) <= chi2.ppf(0.99, 2):
            descriptive = 'white'
        kind, ell, r, scale = (best[k] for k in ('kind', 'ell', 'r', 'scale'))
        sw2 = scale if kind == 'white' else scale * self.h * r
        S0 = self.h * sw2 if kind == 'white' else np.inf if kind == 'brownian' else self.h * (sw2 + scale * ell / np.tanh(self.h / (2 * ell)))
        report = NoiseReport(model=descriptive, alpha1=alpha1, bonferroni=bonferroni, tangents_used=len(self.blocks), vertices_used=self.nu + 2 * len(self.blocks), estimates=dict(kappa=0.0 if kind == 'white' else scale, sigma_w=float(np.sqrt(sw2)), sigma_c=None if kind != 'ou' else float(np.sqrt(scale * ell)), ell=ell, S0=float(S0), h=self.h, fitted_family=kind), standard_errors=self._information(best), restricted_nll={k: float(v['nll']) for k, v in by_kind.items()}, certificate_model='general_OU_plus_nugget', bound_method='general_profile_LR_asymptotic')
        report.flags = ['descriptive_model_not_used_for_certificates', 'independent_route_pooling_assumed', 'information_sd_not_finite_sample_guarantee', 'profile_asymptotic_boundary_qualification']
        if not bounds:
            return report
        report._confidence_problem = (self, best)
        report.confidence_points = confidence_points(self, grid + rows, best, alpha1)
        report.confidence_diagnostics = dict(critical_value=float(chi2.ppf(1 - alpha1, 3)), grid_points=len(report.confidence_points))
        report.bonferroni = False
        report.flags.append('parameter_bounds_descriptive_only_joint_set_certificate')
        alpha = alpha1 / 2 if bonferroni else alpha1
        cutoff = (norm.ppf(1 - alpha) ** 2 if critical_value is None else critical_value) / 2
        ou = dict(by_kind['ou'])
        ou['nll'] = best['nll']
        white_allowed = by_kind['white']['nll'] - best['nll'] <= cutoff
        brown_allowed = by_kind['brownian']['nll'] - best['nll'] <= cutoff
        kupper = np.inf if white_allowed else self._profile_upper(ou, grid, 'kappa', alpha, general=True, cutoff=cutoff)
        supper = np.inf if brown_allowed else self._profile_upper(ou, grid, 'S0', alpha, general=True, cutoff=cutoff)
        if not np.isfinite(supper):
            report.flags.append('S0_unbounded')
        report.upper_bounds = dict(kappa=kupper, S0=supper, sigma_w=None)
        return report

def fit_reml(tangents, h=None, **kwargs):
    """Public fixed-tangent calibration API; accepts only (s,y) arrays."""
    return REMLProblem(tangents, h).fit(**kwargs)

def _line_coordinates(p):
    centre = np.mean(p, axis=0)
    _, _, vt = np.linalg.svd(p - centre, full_matrices=False)
    direction = vt[0]
    if direction @ (p[-1] - p[0]) < 0:
        direction = -direction
    s = (p - centre) @ direction
    y = (p - centre) @ np.array([-direction[1], direction[0]])
    return (s, y)

def physical_windows(xy, max_length=300.0, max_vertices=81, minimum_vertices=6):
    """D1: disjoint observed-station windows; never exceed the cap."""
    st = stations(xy)
    out = []
    lo = 0
    while lo < len(st):
        hi = min(len(st), lo + max_vertices, int(np.searchsorted(st, st[lo] + max_length, side='right')))
        if hi - lo >= minimum_vertices:
            out.append((lo, hi))
        lo = max(lo + 1, hi)
    return out

def calibration_tangents(xy, alpha=0.01, noise_scale=None, noise_report=None, window_size=81, first_only=False, window_ranges=None, minimum_vertices=N_MIN, max_length=300.0, *, _screen_critical=None):
    """Provisional no-bend windows, not certified tangents."""
    p = clean_xy(xy)
    d2 = np.diff(p, n=2, axis=0)
    initial = float(np.median(np.linalg.norm(d2, axis=1)) / np.sqrt(12 * np.log(2))) if len(d2) else 0.0
    scale = max(initial if noise_scale is None else noise_scale, coordinate_precision(p))
    candidates = []
    windows = physical_windows(p, max_length, window_size, minimum_vertices) if window_ranges is None and max_length is not None else [(i, min(i + window_size, len(p))) for i in range(0, len(p) - minimum_vertices + 1, window_size)] if window_ranges is None else window_ranges
    for lo, hi in windows:
        q = p[lo:hi]
        if len(q) < minimum_vertices:
            continue
        s, y = _line_coordinates(q)
        order = np.argsort(s, kind='stable')
        s, y = (s[order], y[order])
        if np.any(np.diff(s) <= 0) or s[-1] - s[0] < T_MIN:
            continue
        x = (s - s.mean()) / (s[-1] - s[0])
        X = np.column_stack((np.ones(len(x)), x))
        Q = np.linalg.qr(X)[0]
        residual = y - Q @ (Q.T @ y)
        bend = np.column_stack((x * x, abs(x)))
        bend -= Q @ (Q.T @ bend)
        variance = scale ** 2 * np.sum(bend * bend, axis=0)
        if noise_report is not None and noise_report.model != 'insufficient':
            est = noise_report.estimates
            covariance = est['sigma_w'] ** 2 * np.eye(len(s))
            family = est.get('fitted_family', noise_report.model)
            if family == 'brownian':
                covariance += 2 * est['kappa'] * np.minimum.outer(s - s[0], s - s[0])
            elif family == 'ou':
                covariance += est['sigma_c'] ** 2 * np.exp(-abs(s[:, None] - s[None, :]) / est['ell'])
            variance = np.maximum(np.sum(bend * (covariance @ bend), axis=0), coordinate_precision(p) ** 2)
        z = abs(bend.T @ residual) / np.sqrt(variance)
        if _screen_critical is None:
            _screen_critical = norm.ppf(1 - alpha / 4)
        if np.max(z) <= _screen_critical:
            idx = np.unique(np.linspace(0, len(s) - 1, min(MAX_VERTICES, len(s))).astype(int))
            candidates.append((lo, hi, s[idx] - s[idx][0], y[idx]))
            if first_only:
                break
    if len(candidates) > MAX_TANGENTS:
        candidates = [candidates[i] for i in np.linspace(0, len(candidates) - 1, MAX_TANGENTS).astype(int)]
    return (candidates, initial)

def calibrate_noise(xy, alpha1=0.05):
    """Iterative tangent screening -> pooled REML, at most five iterations."""
    p = clean_xy(xy)
    h = float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    previous = None
    scale = None
    result = NoiseReport(alpha1=alpha1, upper_bounds=dict(kappa=np.inf, S0=np.inf, sigma_w=None))
    for iteration in range(1, 6):
        candidates, initial = calibration_tangents(p, noise_scale=scale, noise_report=result if previous is not None else None)
        ranges = [(lo, hi) for lo, hi, _, _ in candidates]
        if not candidates:
            result.iterations = iteration
            result.flags.append('no_eligible_calibration_tangents')
            return result
        if ranges == previous:
            result.iterations = iteration
            break
        result = fit_reml([(s, y) for _, _, s, y in candidates], h, model='general', alpha1=alpha1)
        result.iterations = iteration
        result.tangent_ranges = ranges
        previous = ranges
        residual_sd = np.sqrt(np.mean([np.var(y - np.polyval(np.polyfit(s, y, 1), s)) for _, _, s, y in candidates]))
        scale = max(initial, float(residual_sd))
    else:
        result.flags.append('tangent_iteration_limit')
    small, large = ([], [])
    for _, _, s, y in candidates:
        y = y - np.polyval(np.polyfit(s, y, 1), s)
        for lag, dest in ((1, small), (max(2, len(y) // 3), large)):
            dest.extend((y[lag:] - y[:-lag]) ** 2)
    ratio = float(np.mean(large) / max(np.mean(small), 1e-30))
    result.variogram = dict(short=float(np.mean(small)), long=float(np.mean(large)), ratio=ratio, rising=ratio > 2)
    if ratio > 2:
        result.flags.append('variogram_rising_ell_may_exceed_tangent_length')
    result.flags += ['calibration_tangents_selected_from_same_data', 'route_tangents_may_share_error_process', 'observed_line_frame_lateral_noise_approximation', 'conditional_spatial_projected_abscissae']
    if any((np.any(np.diff(_line_coordinates(p[lo:hi])[0]) <= 0) for lo, hi, _, _ in candidates)):
        result.flags.append('calibration_projected_abscissae_permuted')
    return result

def calibrate_layer_noise(routes, alpha1=0.05, policy='physical'):
    """Pool one calibration window per independent route."""
    if policy not in {'physical', 'general', 'lenient'}:
        raise ValueError('policy must be physical, general or lenient')
    ps = [clean_xy(p) for p in routes]
    if not ps:
        raise ValueError('at least one route required')
    h = float(np.median(np.concatenate([np.linalg.norm(np.diff(p, axis=0), axis=1) for p in ps])))
    chosen = []
    permuted = False
    alpha = 1e-05 if policy == 'lenient' else 0.01
    critical = norm.ppf(1 - alpha / 4)
    for route_index, p in enumerate(ps):
        kwargs = dict(alpha=0.01, noise_report=_initial_layer_screen(p), max_length=300.0, minimum_vertices=6)
        if policy != 'physical':
            kwargs = dict(alpha=1e-05 if policy == 'lenient' else 0.01, noise_report=_initial_layer_screen(p) if policy == 'lenient' else None, max_length=None, minimum_vertices=12)
        candidates, _ = calibration_tangents(p, window_size=81 if policy == 'physical' else 21, first_only=True, _screen_critical=critical, **kwargs)
        if candidates:
            lo, hi, s, y = candidates[0]
            permuted |= bool(np.any(np.diff(_line_coordinates(p[lo:hi])[0]) <= 0))
            idx = np.unique(np.linspace(0, len(s) - 1, min(21, len(s))).astype(int))
            chosen.append((route_index, lo, hi, s[idx], y[idx]))
    if not chosen:
        return NoiseReport(alpha1=alpha1, upper_bounds=dict(kappa=np.inf, S0=np.inf, sigma_w=None), policy=policy, certificate_model='general_OU_plus_nugget', flags=['no_eligible_calibration_tangents'])
    problem = REMLProblem([(s, y) for _, _, _, s, y in chosen], h, _fit_cache=_CalibrationFitCache() if policy == 'physical' else None)
    try:
        result = problem.fit('general', alpha1=alpha1)
    finally:
        problem._fit_cache = None
    result.policy = policy
    result.iterations = 1
    result.tangent_ranges = [(i, lo, hi) for i, lo, hi, _, _ in chosen]
    result.flags += ['one_tangent_per_independent_route', 'calibration_tangents_selected_from_same_data', 'observed_line_frame_lateral_noise_approximation', 'conditional_spatial_projected_abscissae']
    if permuted:
        result.flags.append('calibration_projected_abscissae_permuted')
    small, large = ([], [])
    for _, _, _, s, y in chosen:
        y = y - np.polyval(np.polyfit(s, y, 1), s)
        for lag, dest in ((1, small), (max(2, len(y) // 3), large)):
            dest.extend((y[lag:] - y[:-lag]) ** 2)
    ratio = float(np.mean(large) / max(np.mean(small), 1e-30))
    result.variogram = dict(short=float(np.mean(small)), long=float(np.mean(large)), ratio=ratio, rising=ratio > 2)
    if ratio > 2:
        result.flags.append('variogram_rising_ell_may_exceed_tangent_length')
    return result

def confidence_points(problem, rows, best, alpha1=0.05):
    """Calibration with a supremum over the confidence set."""
    cutoff = chi2.ppf(1 - alpha1, 3) / 2
    points = []
    for row in rows:
        slack = cutoff - (row['nll'] - best['nll'])
        if slack < 0:
            continue
        target = 2 * slack / problem.nu
        x = brentq(lambda v: v + np.exp(-v) - 1 - target, 0, max(2.0, target + 2)) if target > 1e-14 else 0.0
        for scale in (row['scale'], row['scale'] * np.exp(x)):
            white = row['kind'] == 'white'
            points.append(dict(kind=row['kind'], kappa=0.0 if white else scale, sigma_w2=scale if white else scale * problem.h * row['r'], ell=row['ell']))
    return points

def _initial_layer_screen(p):
    """Brownian-start covariance for physical and historical lenient screening."""
    d2 = np.diff(p, n=2, axis=0)
    initial = float(np.median(np.linalg.norm(d2, axis=1)) / np.sqrt(12 * np.log(2))) if len(d2) else 0.0
    initial = max(initial, coordinate_precision(p))
    local_h = float(np.median(np.linalg.norm(np.diff(p, axis=0), axis=1)))
    return NoiseReport(model='brownian', estimates=dict(kappa=initial ** 2 / local_h, sigma_w=initial))
