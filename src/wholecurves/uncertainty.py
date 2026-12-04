"""Variance bounds of fitted quantities over the confidence set of the noise fit."""
from scipy.optimize import brentq
from scipy.optimize import minimize
from scipy.stats import chi2
import numpy as np

def _summaries(w, s):
    w = np.asarray(w, float)
    s = np.asarray(s, float)
    if len(s) < 2 or w.shape[-1] != len(s) or np.any(np.diff(s) <= 0):
        raise ValueError('weights require distinct increasing stations')
    suffix = np.cumsum(w[..., ::-1], axis=-1)[..., ::-1]
    return (np.sum(w * w, axis=-1), np.sum(suffix[..., 1:] ** 2 * np.diff(s), axis=-1), float(np.min(np.diff(s))))

def covariance_quadratic(point, w, s):
    """Exact covariance quadratic in O(n), including the Brownian origin."""
    w = np.asarray(w, float)
    s = np.asarray(s, float)
    value = point.get('sigma_w2', 0.0) * np.sum(w * w, axis=-1)
    kind = point['kind']
    if kind == 'white':
        return value
    if kind == 'brownian':
        suffix = np.cumsum(w[..., ::-1], axis=-1)[..., ::-1]
        return value + 2 * point['kappa'] * (np.sum(suffix[..., 1:] ** 2 * np.diff(s), axis=-1) + max(s[0], 0.0) * suffix[..., 0] ** 2)
    ell = point['ell']
    total = np.sum(w * w, axis=-1)
    past = np.zeros(w.shape[:-1])
    start = 0
    while start < len(s):
        end = min(start + 256, max(start + 1, int(np.searchsorted(s, s[start] + 100 * ell, side='right'))))
        if start:
            past *= np.exp(-(s[start] - s[start - 1]) / ell)
        t = (s[start:end] - s[start]) / ell
        chunk = w[..., start:end]
        cumulative = np.cumsum(chunk * np.exp(t), axis=-1)
        prior = np.concatenate((np.zeros(w.shape[:-1] + (1,)), cumulative[..., :-1]), axis=-1)
        total += 2 * np.sum(chunk * np.exp(-t) * (past[..., None] + prior), axis=-1)
        past = np.exp(-t[-1]) * (past + cumulative[..., -1])
        start = end
    return value + point['kappa'] * ell * total

def point_parameters(noise):
    e = noise.estimates
    kind = e.get('fitted_family', noise.model)
    if kind not in {'ou', 'brownian'}:
        kind = 'white'
    ell = e.get('ell')
    sigma_c = e.get('sigma_c') or 0.0
    sigma_w = e.get('sigma_w') or 0.0
    kappa = e.get('kappa')
    if kappa is None:
        kappa = sigma_c ** 2 / max(ell or 1.0, 1e-20)
    return dict(kind=kind, sigma_w2=sigma_w ** 2, kappa=kappa, ell=ell)

def covariance_bilinear(noise, u, v, s):
    point = point_parameters(noise)
    return float((covariance_quadratic(point, np.asarray(u) + v, s) - covariance_quadratic(point, np.asarray(u) - v, s)) / 4)

def _remember(cache, key, value, capacity):
    """Bound fit-local work storage. Eviction repeats the same calculation."""
    if len(cache) >= capacity:
        cache.pop(next(iter(cache)))
    cache[key] = value
    return value

def _pilot_plan(point, h, ell_bounds):
    kind = point['kind']
    bounds = ([tuple(np.log(ell_bounds))] if kind == 'ou' else []) + [(np.log(1e-09), np.log(10000.0))]
    ratio = point['sigma_w2'] / max(point['kappa'] * h, 1e-30)
    initial = np.array(([np.log(point['ell'])] if kind == 'ou' else []) + [np.log(max(ratio, 1e-09))])
    initial = np.clip(initial, np.array(bounds)[:, 0], np.array(bounds)[:, 1])
    trials = []
    for j in range(len(initial)):
        for shift in (-0.25, 0.25):
            trial = initial.copy()
            trial[j] = np.clip(trial[j] + shift, *bounds[j])
            trials.append(trial)
    return (tuple(bounds), initial, tuple(trials))

def _profile_scales(problem, likelihoods, key, cutoff, best_nll):
    """Same upper profile root, or None for a point outside the confidence set."""
    if key not in likelihoods:
        _remember(likelihoods, key, problem._likelihood(*key), 4096)
    nll, scale = likelihoods[key]
    slack = cutoff - (nll - best_nll)
    if slack < 0:
        return None
    target = 2 * slack / problem.nu
    z = brentq(lambda z: z + np.exp(-z) - 1 - target, 0, max(2.0, target + 2)) if target > 1e-14 else 0.0
    scale *= np.exp(z)
    return (scale, scale * problem.h * key[2])

def _refine(noise, evaluate, values, budget=24):
    info = dict(refinement_checked=False, refinement_triggered=False, refinement_changed=False, refinement_evaluations=0, finite_variance=float(max(values)), relative_change=0.0)
    base = info['finite_variance']
    if not hasattr(noise, '_confidence_problem') or not np.isfinite(base) or base <= 0:
        return (base, info)
    problem, best = noise._confidence_problem
    top = int(np.argmax(values))
    p = noise.confidence_points[top]
    if p['kind'] == 'white':
        return (base, info)
    ordinates = tuple((np.asarray(b['z']).tobytes() for b in getattr(problem, 'blocks', ())))
    design = (ordinates, problem.h, problem.nu)
    cached = getattr(noise, '_refinement_likelihood_cache', None)
    if cached is None or cached[0] is not problem or cached[1] != design:
        cached = (problem, design, {})
        noise._refinement_likelihood_cache = cached
    likelihoods = cached[2]
    ell_bounds = getattr(problem, 'ell_bounds', None)
    ell_bounds = tuple(ell_bounds) if ell_bounds is not None else None
    signature = (noise.alpha1, best['nll'], ell_bounds)
    profile = getattr(noise, '_refinement_profile_cache', None)
    if profile is None or profile['likelihood_bank'] is not cached or profile['signature'] != signature:
        profile = dict(likelihood_bank=cached, signature=signature, cutoff=chi2.ppf(1 - noise.alpha1, 3) / 2, plans={}, points={})
        noise._refinement_profile_cache = profile
    kind = p['kind']
    plan_key = (kind, p.get('ell'), p['sigma_w2'], p['kappa'])
    plans = profile['plans']
    if plan_key not in plans:
        _remember(plans, plan_key, _pilot_plan(p, problem.h, ell_bounds), 64)
    bounds, initial, trials = plans[plan_key]
    points = profile['points']
    calls = 0
    maximum = base

    def objective(x):
        nonlocal calls, maximum
        calls += 1
        el = np.exp(x[0]) if kind == 'ou' else None
        r = np.exp(x[-1])
        key = (kind, el, r)
        point_key = (key, best['nll'], problem.h, problem.nu)
        if point_key not in points:
            scales = _profile_scales(problem, likelihoods, key, profile['cutoff'], best['nll'])
            _remember(points, point_key, scales, 4096)
        scales = points[point_key]
        if scales is None:
            return 1000000.0
        q = dict(kind=kind, kappa=scales[0], sigma_w2=scales[1], ell=el)
        value = float(evaluate(q))
        maximum = max(maximum, value)
        return -np.log(max(value, 1e-300))
    info['refinement_checked'] = True
    seed = initial.copy()
    score = -np.log(base)
    for trial in trials:
        value = objective(trial)
        if value < score:
            seed = trial.copy()
            score = value
    if maximum > 1.05 * base:
        info['refinement_triggered'] = True
        minimize(objective, seed, method='Nelder-Mead', bounds=bounds, options=dict(maxfev=max(1, budget - calls), xatol=0.03, fatol=0.0001))
    info.update(refinement_evaluations=calls, refinement_changed=maximum > 1.05 * base, relative_change=maximum / base - 1)
    return (maximum, info)

def variance_bound(noise, w, s, refine=False, return_info=False):
    """Sup of finite-point white/RW envelopes for fixed zero-sum contrasts."""
    w = np.asarray(w, float)
    s = np.asarray(s, float)
    missing = noise is None or not noise.confidence_points
    bad = np.max(abs(np.sum(w, axis=-1))) > 1e-07 * max(np.linalg.norm(w), 1e-20)
    if missing or bad:
        info = dict(refinement_checked=False, refinement_triggered=False, refinement_changed=False, refinement_evaluations=0, finite_variance=np.inf, relative_change=0.0)
        return (np.inf, info) if return_info else np.inf
    ww, rw, h = _summaries(w, s)

    def evaluate(p):
        sw = p['sigma_w2']
        kind = p['kind']
        white = np.full_like(ww, np.inf) if kind == 'brownian' else (sw if kind == 'white' else sw + p['kappa'] * p['ell'] / np.tanh(h / (2 * p['ell']))) * ww
        brown = np.inf if kind == 'white' else 2 * p['kappa'] * rw + sw * ww
        return float(np.max(np.minimum(white, brown)))
    values = [evaluate(p) for p in noise.confidence_points]
    value, info = _refine(noise, evaluate, values) if refine else (max(values), dict(refinement_checked=False, refinement_triggered=False, refinement_changed=False, refinement_evaluations=0, finite_variance=max(values), relative_change=0.0))
    return (float(value), info) if return_info else float(value)

def coordinate_variance_bound(noise, gradient, s, normals=None, refine=True):
    """Joint-set sup of the actual structured covariance for 2-D gradients."""
    if noise is None or not noise.confidence_points:
        return (np.inf, dict(refinement_checked=False, refinement_triggered=False, refinement_changed=False, refinement_evaluations=0, finite_variance=np.inf, relative_change=0.0))
    g = np.asarray(gradient, float)
    s = np.asarray(s, float)
    if normals is None:
        if any((p['kind'] != 'white' for p in noise.confidence_points)):
            raise ValueError('correlated coordinates require local normals')
        normals = np.zeros_like(g)
    lateral = np.sum(g * np.asarray(normals), axis=1)
    isotropic_energy = float(np.sum(g * g))
    lateral_energy = float(lateral @ lateral)
    brown_energy = float(covariance_quadratic(dict(kind='brownian', sigma_w2=0.0, kappa=1.0), lateral, s))
    ou_energy = {}

    def evaluate(p):
        if p['kind'] == 'white':
            return p['sigma_w2'] * isotropic_energy
        if p['kind'] == 'brownian':
            return p['sigma_w2'] * lateral_energy + p['kappa'] * brown_energy
        ell = p['ell']
        if ell not in ou_energy:
            ou_energy[ell] = float(covariance_quadratic(dict(kind='ou', sigma_w2=0.0, kappa=1.0, ell=ell), lateral, s))
        return p['sigma_w2'] * lateral_energy + p['kappa'] * ou_energy[ell]
    values = [evaluate(p) for p in noise.confidence_points]
    if refine:
        return _refine(noise, evaluate, values)
    return (max(values), dict(refinement_checked=False, refinement_triggered=False, refinement_changed=False, refinement_evaluations=0, finite_variance=max(values), relative_change=0.0))
