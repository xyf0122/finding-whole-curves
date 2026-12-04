"""Nested model fits of a cluster on exactly sampled roads."""
from dataclasses import dataclass
from dataclasses import field
import hashlib
import json
import numpy as np
from .geometry import stations
from .model_fit import FitProblem, model_basis, observed_support_feasible
from .uncertainty import point_parameters
TEST_FAMILIES = ('angle_vs_arc', 'arc_vs_spiral', 'arc_vs_compound', 'arc_vs_broken_back', 'arc_vs_reverse')
_FAMILIES = {'angle_vs_arc': ('angle_point', ('arc',)), 'arc_vs_spiral': ('arc', ('spiral',)), 'arc_vs_compound': ('arc', ('compound',)), 'arc_vs_broken_back': ('arc', ('broken_back',)), 'arc_vs_reverse': ('arc', ('reverse', 'reverse_gap')), 'line_vs_reverse': ('line', ('reverse', 'reverse_gap'))}
_GATE = {'angle_vs_arc': 'curve_vs_angle', 'arc_vs_spiral': 'spiral_ends', 'arc_vs_compound': 'compound', 'arc_vs_broken_back': 'tangent_gap', 'arc_vs_reverse': 'reverse', 'line_vs_reverse': 'reverse'}

def _stable_seed(seed, key):
    digest = hashlib.blake2b(repr(key).encode(), digest_size=8).digest()
    return np.random.SeedSequence([int(seed), int.from_bytes(digest[:4], 'little'), int.from_bytes(digest[4:], 'little')])

def _anchor(problem, null_fit=None):
    s = problem.stations
    support = getattr(problem, 'support', None)
    support = (s[0] + 0.25 * (s[-1] - s[0]), s[-1] - 0.25 * (s[-1] - s[0])) if support is None else support
    initial = getattr(problem, 'initial', {}) or {}
    p = {} if null_fit is None else null_fit.get('parameters', {})
    center = float(p.get('center', initial.get('center', sum(support) / 2)))
    length = float(p.get('length', initial.get('length', support[1] - support[0])))
    if not np.isfinite(length) or length <= 0:
        length = max(np.median(np.diff(s)), support[1] - support[0])
    return (center, min(length, 1.8 * (s[-1] - s[0])))

def _geometries(problem, model, anchor, equivalent=True):
    s = problem.stations
    center, length = anchor
    span = s[-1] - s[0]
    h = np.median(np.diff(s))
    centers = np.clip(center + length * np.array([-0.1, 0.0, 0.1]), s[0], s[-1])
    lengths = np.maximum(h * 0.1, length * np.array([0.6, 1.0, 1.5]))
    if model == 'line':
        return [{}]
    if model == 'angle_point':
        low = max(s[0], center - length)
        high = min(s[-1], center + length)
        knots = np.unique(np.r_[centers, np.linspace(low, high, 13)])
        return [dict(center=float(t)) for t in knots]
    if model == 'arc':
        lengths = np.unique(np.r_[lengths, h * np.geomspace(0.1, 2.0, 5)])
    if model in {'spiral', 'broken_back'}:
        lengths = np.maximum(h * 0.1, length * np.array([0.8, 0.9, 1.0, 1.1, 1.25]))
    output = []
    for c in np.unique(centers):
        for L in np.unique(lengths):
            if model == 'arc':
                output.append(dict(center=float(c), length=float(L)))
                continue
            if model == 'spiral':
                for fi, fo in ((0.15, 0.0), (0.0, 0.15), (0.15, 0.15), (0.35, 0.0), (0.0, 0.35), (0.35, 0.35)):
                    mass = 1 - (fi + fo) / 2
                    mu = (0.5 - fo / 2 + (fo * fo - fi * fi) / 6) / mass
                    second = (1 / 3 - fo / 2 + fo * fo / 3 - (fi ** 3 + fo ** 3) / 12) / mass
                    support = L / np.sqrt(12 * (second - mu * mu))
                    output.append(dict(center=float(c + (0.5 - mu) * support), length=float(support), fraction_in=fi, fraction_out=fo))
                continue
            pc, pt = (float(c - L / 2), float(c + L / 2))
            gaps = (0.0,) if model in {'compound', 'reverse'} else (0.015, 0.15, 0.35)
            fractions = (0.005, 0.03, 0.3, 0.5, 0.7, 0.97, 0.995) if model.startswith('reverse') else (0.3, 0.5, 0.7)
            for fraction in fractions:
                for gap_fraction in gaps:
                    support = L
                    local_center = c
                    if model == 'broken_back' and equivalent:
                        f = gap_fraction
                        a = fraction * (1 - f)
                        mass = 1 - f
                        mu = (1 - 2 * a * f - f * f) / (2 * mass)
                        second = (1 - 3 * a * a * f - 3 * a * f * f - f ** 3) / (3 * mass)
                        support = L / np.sqrt(12 * (second - mu * mu))
                        local_center = c + (0.5 - mu) * support
                    local_pc = float(local_center - support / 2)
                    local_pt = float(local_center + support / 2)
                    gap = gap_fraction * support
                    junction = local_pc + fraction * (support - gap)
                    p = dict(pc=local_pc, junction=float(junction), pt=local_pt)
                    if model in {'broken_back', 'reverse_gap'}:
                        p['gap'] = float(gap)
                    output.append(p)
    return output

class LadderTest:
    """A finite-union Gaussian model likelihood ratio with batched refits."""

    def __init__(self, problem, family, null_fit=None, observed_neighbors=None):
        if family not in _FAMILIES:
            raise ValueError('unknown ladder family')
        self.problem = problem
        self.family = family
        self.metric = problem.metric
        self.null_model, self.alternative_models = _FAMILIES[family]
        self.anchor = _anchor(problem, null_fit)
        initial_anchor = _anchor(problem)
        partition = (sum(problem.support) / 2, problem.support[1] - problem.support[0])
        self.alternative_anchors = tuple(dict.fromkeys((self.anchor, initial_anchor, partition)))
        self.partition_anchor = partition
        self.supplied_geometries = (problem.initial or {}).get('model_geometries', {})
        self.entries = []
        columns = []
        for model in (self.null_model, *self.alternative_models):
            anchors = (self.anchor,) if model == self.null_model else self.alternative_anchors
            specs = [(a, True) for a in anchors]
            if model == 'broken_back':
                specs.append((partition, False))
            geometries = {json.dumps(g, sort_keys=True): g for a, eq in specs for g in _geometries(problem, model, a, eq)}
            if model in self.alternative_models:
                for g in self.supplied_geometries.get(model, ()):
                    geometries[json.dumps(g, sort_keys=True)] = g
            for geometry in geometries.values():
                if not observed_support_feasible(problem.stations, model, geometry):
                    continue
                if model == 'line':
                    basis = dict(design=np.empty((len(problem.stations), 0)), sign_constraint='free')
                else:
                    basis = model_basis(problem.stations, model, geometry)
                d = np.asarray(basis['design'], float)
                start = len(columns)
                columns.extend(d.T)
                self.entries.append(dict(model=model, geometry=geometry, columns=tuple(range(start, len(columns))), constraint=basis['sign_constraint'], is_null=model == self.null_model))
        self.raw = np.column_stack(columns) if columns else np.empty((len(problem.stations), 0))
        w = self.metric.whiten(self.raw)
        self.design = w - self.metric.Qa @ (self.metric.Qa.T @ w)
        self.norms = np.sqrt(np.maximum(np.sum(self.design * self.design, axis=0), 0.0))
        tolerance = 64 * np.finfo(float).eps * np.linalg.norm(w, axis=0)
        self.unit = np.divide(self.design, self.norms, out=np.zeros_like(self.design), where=self.norms > tolerance)
        self.pair_info = {}
        orthogonal = []
        for j, e in enumerate(self.entries):
            if len(e['columns']) != 2:
                continue
            u, v = self.unit[:, e['columns']].T
            rho = float(u @ v)
            remainder = v - rho * u
            remainder -= u * (u @ remainder)
            norm = float(np.linalg.norm(remainder))
            self.pair_info[j] = (rho, norm, len(orthogonal))
            orthogonal.append(remainder / norm if norm > 64 * np.finfo(float).eps else np.zeros_like(u))
        self.pair_units = np.column_stack(orthogonal) if orthogonal else np.empty((len(problem.stations), 0))
        self.null_indices = np.flatnonzero([e['is_null'] for e in self.entries])
        self.reference_null = self.best_fit(problem.ordinates, 'null')
        self.null_mean = self.reference_null['fitted_mean']
        self.null_white = self.metric.whiten(self.null_mean)
        self.design_class = self._class_key(null_parameters=self.reference_null['parameters'])
        self.anchor_class = self._class_key()
        encoded = json.dumps([(e['model'], e['geometry']) for e in self.entries], sort_keys=True).encode()
        self.signature = hashlib.blake2b(encoded + np.asarray(problem.stations, float).tobytes() + repr(problem.point).encode(), digest_size=12).hexdigest()

    def _scores(self, white):
        y = np.asarray(white, float)
        y = y[:, None] if y.ndim == 1 else y
        y = y - self.metric.Qa @ (self.metric.Qa.T @ y)
        return self._scores_from_cross(self.unit.T @ y, self.pair_units.T @ y)

    def _scores_from_cross(self, cross, second_cross):
        """Shared finite-bank/sign-cone algebra for scalar and layer batches."""
        explained = np.zeros((len(self.entries), cross.shape[1]))
        for j, e in enumerate(self.entries):
            ids = e['columns']
            if not ids:
                continue
            u = cross[ids[0]]
            if len(ids) == 1:
                explained[j] = u * u
                continue
            v = cross[ids[1]]
            rho, norm, index = self.pair_info[j]
            if norm <= 64 * np.finfo(float).eps:
                explained[j] = np.maximum(u * u, v * v)
                continue
            orthogonal = second_cross[index]
            b2 = orthogonal / norm
            b1 = u - rho * b2
            valid = np.ones(cross.shape[1], bool) if e['constraint'] == 'free' else b1 * b2 >= 0 if e['constraint'] == 'same' else b1 * b2 <= 0
            pair = u * u + orthogonal * orthogonal
            explained[j] = np.where(valid, pair, np.maximum(u * u, v * v))
        return np.maximum(explained, 0.0)

    def statistics_whitened(self, white):
        """Refit both banks for every simulated/observed whitened column."""
        scores = self._scores(white)
        answer = np.maximum(scores.max(0) - scores[self.null_indices].max(0), 0.0)
        return float(answer[0]) if np.asarray(white).ndim == 1 else answer

    def statistics(self, ordinates):
        return self.statistics_whitened(self.metric.whiten(ordinates))

    def best_fit(self, ordinates=None, which='alternative'):
        y = self.problem.ordinates if ordinates is None else np.asarray(ordinates, float)
        score = self._scores(self.metric.whiten(y))[:, 0]
        ids = self.null_indices if which == 'null' else np.arange(len(self.entries))
        index = int(ids[np.argmax(score[ids])])
        entry = self.entries[index]
        if entry['model'] == 'line':
            fit = self.metric.project(y)
            return dict(model='line', rss=fit['energy'], parameters={}, fitted_mean=fit['fitted_mean'], residual=fit['residual'], success=True, global_optimum_certified=True)
        return self.problem.with_data(y).fit_at_geometry(entry['model'], entry['geometry'])

    def null_for(self, ordinates=None):
        if ordinates is None:
            return self.reference_null
        return self.best_fit(ordinates, 'null')

    def _class_key(self, null_white=None, null_parameters=None):
        s = self.problem.stations
        W = s[-1] - s[0]
        center, L = self.anchor
        h = float(np.median(np.diff(s)))
        p = self.problem.point
        if null_parameters is not None:
            center = float(null_parameters.get('center', center))
            L = float(null_parameters.get('length', L))
        ratio = lambda x, step: int(np.rint(float(x) / step))
        logbin = lambda x: int(np.rint(np.log2(max(float(x), 1e-12))))
        asym = (center - s[0]) / W
        correlated = p.get('kappa', 0.0) * (p.get('ell') or W)
        fraction = p.get('sigma_w2', 0.0) / max(p.get('sigma_w2', 0.0) + correlated, 1e-30)
        signal = self.metric.residualize(self.null_mean) if null_white is None else np.asarray(null_white, float)
        strength = float(np.linalg.norm(signal))
        base = (self.family, ratio(L / W, 0.25), logbin(h / L), ratio(asym, 0.25), p['kind'], logbin((p.get('ell') or W) / L), ratio(fraction, 0.25), logbin(strength), tuple(((ratio((c - center) / W, 0.25), logbin(ell / L)) for c, ell in self.alternative_anchors)))
        supplied = tuple(((model, tuple(((key, ratio((value - center if key in {'pc', 'junction', 'pt'} else value) / W, 0.25)) for key, value in sorted(g.items())))) for model in self.alternative_models for g in self.supplied_geometries.get(model, ())))
        return base + ('broken_back_moment_support', supplied) if self.family == 'arc_vs_broken_back' else base

def _scores_across_clusters(tests, whitened, max_cells=1048576):
    """Batch one observation per heterogeneous bank; bounded padding storage."""
    scores = [None] * len(tests)
    begin = 0
    while begin < len(tests):
        end = begin
        rows = columns = 0
        while end < len(tests):
            t = tests[end]
            r = t.unit.shape[1] + t.pair_units.shape[1]
            c = len(t.problem.stations)
            nr, nc = (max(rows, r), max(columns, c))
            if (end - begin + 1) * nr * nc > max_cells:
                break
            rows, columns = (nr, nc)
            end += 1
        if end == begin:
            scores[begin] = tests[begin]._scores(whitened[begin])
            begin += 1
            continue
        banks = np.zeros((end - begin, rows, columns))
        values = np.zeros((end - begin, columns, 1))
        for j in range(begin, end):
            t = tests[j]
            n = len(t.problem.stations)
            k = t.unit.shape[1]
            m = t.pair_units.shape[1]
            banks[j - begin, :k, :n] = t.unit.T
            banks[j - begin, k:k + m, :n] = t.pair_units.T
            y = np.asarray(whitened[j], float)[:, None]
            values[j - begin, :n, 0] = (y - t.metric.Qa @ (t.metric.Qa.T @ y))[:, 0]
        products = np.matmul(banks, values)
        for j in range(begin, end):
            t = tests[j]
            k = t.unit.shape[1]
            m = t.pair_units.shape[1]
            result = t._scores_from_cross(products[j - begin, :k], products[j - begin, k:k + m])
            tolerance = 128 * np.finfo(float).eps * len(t.problem.stations) * max(1.0, float(result.max()))

            def tied(indices):
                v = result[indices, 0]
                if len(v) < 2:
                    return False
                top = np.partition(v, -2)[-2:]
                return top[1] - top[0] <= tolerance
            if tied(t.null_indices) or tied(np.arange(len(result))):
                result = t._scores(whitened[j])
            scores[j] = result
        begin = end
    return scores

def prepare_test(problem, family, null_fit=None):
    """Public benchmark/production API for matched finite-bank LR refits."""
    return LadderTest(problem, family, null_fit)

def _critical(values, alpha):
    rank = min(len(values) - 1, max(0, int(np.ceil((len(values) + 1) * (1 - alpha))) - 1))
    return float(np.sort(values)[rank])

@dataclass
class BootstrapCache:
    """Layer-owned null tables; no files, globals or hidden precomputation."""
    seed: int = 1
    replicates: int = 999
    direct_replicates: int = 499
    near_band: float = 0.25
    tables: dict = field(default_factory=dict)
    cluster_count: int = 0
    clusters_tested: int = 0
    per_cluster_direct: int = 0
    test_count: int = 0
    direct_test_count: int = 0
    table_reuses: int = 0
    approximate_reuses: int = 0
    table_draws: int = 0
    direct_draws: int = 0
    table_direct_disagreements: int = 0
    direct_critical_relative_differences: list = field(default_factory=list)

    def __post_init__(self):
        if min(self.replicates, self.direct_replicates) < 39:
            raise ValueError('at least 39 bootstrap draws required')
        if not 0 <= self.near_band < 1:
            raise ValueError('near-critical band must be in [0,1)')

    def summary(self):
        return dict(cluster_count=self.cluster_count, clusters_seen=self.cluster_count, clusters_tested=self.clusters_tested, clusters_direct=self.per_cluster_direct, per_cluster_direct=self.per_cluster_direct, direct_share_tested=self.per_cluster_direct / max(self.clusters_tested, 1), per_cluster_direct_share=self.per_cluster_direct / max(self.cluster_count, 1), table_count=len(self.tables), test_count=self.test_count, direct_test_count=self.direct_test_count, table_reuses=self.table_reuses, approximate_reuses=self.approximate_reuses, table_draws=self.table_draws, direct_draws=self.direct_draws, table_direct_disagreements=self.table_direct_disagreements, direct_critical_relative_difference_max=max(self.direct_critical_relative_differences, default=0.0))

def _calibration_information(test, white, scores=None):
    """Batched exact fitted-null means, modulo profiled affine nuisance."""
    y = np.asarray(white, float)
    y = y[:, None] if y.ndim == 1 else y
    residual = y - test.metric.Qa @ (test.metric.Qa.T @ y)
    scores = test._scores(y) if scores is None else scores
    selected = test.null_indices[np.argmax(scores[test.null_indices], axis=0)]
    null_scores = scores[selected, np.arange(y.shape[1])]
    statistics = np.maximum(scores.max(axis=0) - null_scores, 0.0)
    means = np.zeros_like(residual)
    parameters = []
    for column, index in enumerate(selected):
        entry = test.entries[int(index)]
        ids = entry['columns']
        if ids:
            unit = test.unit[:, ids[0]]
            means[:, column] = unit * float(unit @ residual[:, column])
        parameters.append(entry['geometry'])
    rss = np.maximum(np.sum(residual * residual, axis=0) - null_scores, 0.0)
    return (statistics, means, parameters, rss)

def _bootstrap_white(test, mean, replicates, rng):
    draws = np.asarray(mean)[:, None] + rng.standard_normal((len(mean), replicates))
    return np.asarray(test.statistics_whitened(draws), float)

def _calibrate_statistic(test, statistic, null_white, null_parameters, null_rss, cache, alpha, force_direct=False, near_levels=None):
    if not 0 < alpha < 1:
        raise ValueError('alpha must be in (0,1)')
    key = test._class_key(null_white, null_parameters)
    cache.test_count += 1
    null_signature = hashlib.blake2b(np.asarray(null_white).tobytes(), digest_size=12).hexdigest()
    reused = key in cache.tables
    if not reused:
        rng = np.random.default_rng(_stable_seed(cache.seed, ('table', key)))
        values = _bootstrap_white(test, null_white, cache.replicates, rng)
        cache.tables[key] = dict(values=values, signature=test.signature, null_signature=null_signature)
        cache.table_draws += len(values)
    table = cache.tables[key]
    values = table['values']
    table_critical = _critical(values, alpha)
    approximate = table['signature'] != test.signature or table['null_signature'] != null_signature
    cache.table_reuses += int(reused)
    cache.approximate_reuses += int(reused and approximate)
    near_levels = [alpha] if near_levels is None else near_levels
    near = any(((1 - cache.near_band) * _critical(values, level) <= statistic <= (1 + cache.near_band) * _critical(values, level) for level in near_levels))
    direct = bool(statistic > 0 and (force_direct or near))
    if direct:
        seedkey = ('direct', key, test.signature, cache.direct_test_count)
        rng = np.random.default_rng(_stable_seed(cache.seed, seedkey))
        values = _bootstrap_white(test, null_white, cache.direct_replicates, rng)
        cache.direct_test_count += 1
        cache.direct_draws += len(values)
        actual_critical = _critical(values, alpha)
        cache.table_direct_disagreements += int((statistic > table_critical) != (statistic > actual_critical))
        cache.direct_critical_relative_differences.append(abs(actual_critical - table_critical) / max(actual_critical, 1e-12))
    p = float((1 + np.count_nonzero(values >= statistic)) / (len(values) + 1))
    critical = _critical(values, alpha)
    record = dict(family=test.family, statistic=float(statistic), critical_value=critical, p=p, alpha=alpha, decision='reject' if p <= alpha and statistic > critical else 'not significant', bootstrap_direct=direct, table_critical_value=table_critical, bootstrap_replicates=len(values), calibration='parametric Gaussian bootstrap; both finite model banks refitted', table_design_class=key, table_reused=reused, table_transport_approximate=approximate, near_critical_levels=tuple(near_levels), null_model=test.null_model, alternative_models=test.alternative_models, null_bank_size=len(test.null_indices), alternative_bank_size=len(test.entries), nested_by_null_union=True, test_search='finite matched geometry banks', null_anchor=test.anchor, alternative_anchors=test.alternative_anchors, noise_point=dict(test.problem.point), fitted_null_geometry=dict(null_parameters), assumptions=['descriptive covariance held fixed', 'frame/stations/search grid held fixed; selection is not rerun or selectively calibrated', 'finite geometry search; not a continuous-model likelihood-ratio guarantee', 'actual observation fitted-null geometry and strength select calibration class', 'coarse class table transport is approximate; near-critical direct calibration'], null_rss=float(null_rss))
    return (record, values)

def _bootstrap_test(test, ordinates, cache, alpha, force_direct=False, near_levels=None, calibration=None):
    if calibration is None:
        y = test.problem.ordinates if ordinates is None else np.asarray(ordinates, float)
        values, means, parameters, rss = _calibration_information(test, test.metric.whiten(y))
        calibration = (float(values[0]), means[:, 0], parameters[0], rss[0])
    return _calibrate_statistic(test, *calibration, cache, alpha, force_direct, near_levels)

def _gate_allowed(cluster, family):
    name = _GATE[family]
    return any((g.get('candidate') == name and str(g.get('verdict', '')).startswith('testable') for g in cluster.gate_evidence))

class LocalFrameUnavailable(ValueError):
    """Observed endpoints cannot define a finite local lateral frame."""

def _make_problem(xy, left, right, cluster, report):
    """Observed local frame; no true stations, labels or geometry enter."""
    p = np.asarray(xy, float)
    indices = np.arange(left.vertex_range[0], right.vertex_range[1])
    q = p[indices]
    from .lineage import coordinate_precision
    origin = q[0].copy()
    direction = q[-1] - q[0]
    length = np.linalg.norm(direction)
    if length <= coordinate_precision(q):
        raise LocalFrameUnavailable('closed_or_precision_zero_endpoint_chord')
    direction /= length
    normal = np.array([-direction[1], direction[0]])
    x = (q - origin) @ direction
    y = (q - origin) @ normal
    rule = 'observed projected abscissa'
    if np.any(np.diff(x) <= 0):
        x = stations(q)
        rule = 'observed cumulative-chord measure fallback'
    lo = left.vertex_range[1] - 1 - indices[0]
    hi = right.vertex_range[0] - indices[0]
    support = (float(x[lo]), float(x[hi]))
    if support[1] <= support[0]:
        h = float(np.median(np.diff(x)))
        center = sum(support) / 2
        support = (max(float(x[0]), center - h / 2), min(float(x[-1]), center + h / 2))
    L = (cluster.initial_values.get('L0') or {}).get('value')
    if L is None or not np.isfinite(L) or L <= 0:
        L = max(support[1] - support[0], float(np.median(np.diff(x))))
    initial = dict(center=sum(support) / 2, length=float(L))
    native = stations(p)[indices]
    supplied = []
    for gate in cluster.gate_evidence:
        if gate.get('candidate') != 'tangent_gap' or not str(gate.get('verdict', '')).startswith('testable'):
            continue
        params = gate.get('argmax_parameters') or {}
        keys = ('gap_start', 'L1', 'L2', 'T')
        if not all((key in params and np.isfinite(params[key]) for key in keys)):
            continue
        g, L1, L2, T = (float(params[key]) for key in keys)
        if min(L1, L2) <= 0 or T < 0:
            continue
        points = np.array([g - L1, g, g + T, g + T + L2])
        if points[0] < native[0] or points[-1] > native[-1]:
            continue
        pc, junction, end, pt = np.interp(points, native, x)
        if pc < junction <= end < pt:
            supplied.append(dict(pc=float(pc), junction=float(junction), gap=float(end - junction), pt=float(pt)))
    if supplied:
        initial['model_geometries'] = {'broken_back': supplied}
    problem = FitProblem(x, y, point_parameters(report.noise), initial=initial, support=support)
    frame = dict(origin=origin, direction=direction, normal=normal, station_origin=float(left.stations[0]), station_rule=rule)
    return (problem, frame, indices)

def uses_moment_report(report):
    """non-DP S uses the certified floor, never a fitted likelihood."""
    return report.observation_model['kind'] == 'likelihood' and 'DP_suspected' not in report.flags

def prepare_ladder_batch(jobs):
    """Batch legacy likelihood only outside S; all S and E/B skip fits."""
    prepared = []
    active = []
    tests = []
    whitened = []
    for xy, left, right, cluster, report in jobs:
        kind = report.observation_model['kind']
        if getattr(report, 'lineage_class', '').startswith('S') or uses_moment_report(report) or kind in {'exact', 'exact_plus_corridor', 'corridor'} or (report.noise is None) or (not report.noise.estimates):
            prepared.append(None)
            continue
        try:
            problem, frame, indices = _make_problem(xy, left, right, cluster, report)
        except LocalFrameUnavailable as error:
            prepared.append(dict(unavailable=str(error)))
            continue
        record = dict(problem=problem, frame=frame, observation_indices=indices, first_test=None, calibration=None)
        family = 'line_vs_reverse' if cluster.pi_xy is None else 'angle_vs_arc'
        if _gate_allowed(cluster, family):
            test = prepare_test(problem, family)
            record['first_test'] = test
            active.append(len(prepared))
            tests.append(test)
            whitened.append(test.metric.whiten(problem.ordinates))
        prepared.append(record)
    scores = _scores_across_clusters(tests, whitened)
    for index, test, white, score in zip(active, tests, whitened, scores):
        values, means, parameters, rss = _calibration_information(test, white, score)
        prepared[index]['calibration'] = (float(values[0]), means[:, 0], parameters[0], rss[0])
    return prepared

def _fitted_separation(problem, result, zero_net=False):
    """Distance of the fitted mean to its declared ladder null at theta_hat."""
    fit = result['selected_fit']
    if fit is None:
        return None
    diagnostic = result['selected_model'] == 'angle_point_or_curve'
    if diagnostic:
        fit = result['fits']['arc']
    mean = fit['fitted_mean']
    if zero_net:
        null = problem.metric.project(mean)
        value = null['energy']
        null_model = 'line'
        method = 'exact affine projection'
        global_null = True
    elif fit['model'] == 'arc':
        null = problem.metric.best_angle(mean)
        value = null['energy']
        null_model = 'angle_point'
        method = null['method']
        global_null = True
    else:
        null = problem.with_data(mean).fit('arc', initial=result['fits'].get('arc'), maxiter=60)
        value = null['rss']
        null_model = 'arc'
        method = 'bounded numerical null fit; upper bound on global separation'
        global_null = False
    return dict(value=float(value), null_model=null_model, alternative_model=fit['model'], method=method, global_null=global_null, diagnostic_only=diagnostic, noise_point=dict(problem.point), conditions=['fitted local lateral mean at descriptive covariance', 'nearest declared ladder null, not nearest arbitrary geometric family', 'observed frame and stations held fixed'])

def ladder_cluster(xy, left, right, cluster, report, bootstrap_cache=None, seed=1, prepared=None):
    """Gate-controlled rung 2, then Holm-controlled inner-structure tests."""
    cache = BootstrapCache(seed=seed) if bootstrap_cache is None else bootstrap_cache
    cache.cluster_count += 1
    result = dict(selected_model=None, selected_fit=None, fits={}, tests=[], status='unresolvable', curve_established=False, significant_structures=[], unresolved_gates=[g.get('candidate') for g in cluster.gate_evidence if g.get('verdict') == 'unresolvable'], bootstrap_direct_used=False, flags=[])
    kind = report.observation_model['kind']
    if kind in {'exact', 'exact_plus_corridor'}:
        result['status'] = 'exact_geometry'
        return result
    if kind == 'corridor':
        result['status'] = 'not tested (corridor)'
        return result
    if report.noise is None or not report.noise.estimates:
        result['status'] = 'noise model unavailable'
        return result
    if uses_moment_report(report):
        result['status'] = 'moment floor'
        return result
    try:
        if prepared is not None and prepared.get('unavailable'):
            raise LocalFrameUnavailable(prepared['unavailable'])
        if prepared is None:
            problem, frame, indices = _make_problem(xy, left, right, cluster, report)
        else:
            problem, frame, indices = (prepared[k] for k in ('problem', 'frame', 'observation_indices'))
    except LocalFrameUnavailable as error:
        result.update(status='local frame unavailable', failure_reasons=[str(error)])
        result['flags'].append(str(error))
        return result
    first_test = None if prepared is None else prepared['first_test']
    calibration = None if prepared is None else prepared['calibration']
    result.update(problem=problem, frame=frame, observation_indices=indices)
    if 'DP_suspected' in report.flags or kind == 'simulation_likelihood_preferred':
        result['flags'].append('uncertified_DP_suspected')
    zero_net = cluster.pi_xy is None
    if zero_net:
        result['flags'].append('zero-net test null is a line; rejection is not a test against every non-reverse shape')
        if not _gate_allowed(cluster, 'line_vs_reverse'):
            return result
        test = first_test if first_test is not None else prepare_test(problem, 'line_vs_reverse')
        record, values = _bootstrap_test(test, None, cache, 0.05, calibration=calibration)
        result['tests'].append(record)
        result['bootstrap_direct_used'] = record['bootstrap_direct']
        if record['decision'] == 'reject':
            fitted = test.best_fit()
            result.update(selected_model=fitted['model'], selected_fit=fitted, status='structure established', significant_structures=['reverse'])
            result['fits'][fitted['model']] = fitted
        else:
            result['status'] = 'unknown'
    else:
        if not _gate_allowed(cluster, 'angle_vs_arc'):
            return result
        rung = first_test if first_test is not None else prepare_test(problem, 'angle_vs_arc')
        record, values = _bootstrap_test(rung, None, cache, 0.05, calibration=calibration)
        result['tests'].append(record)
        result['bootstrap_direct_used'] = record['bootstrap_direct']
        angle = rung.best_fit(which='null')
        arc = rung.best_fit()
        result['fits'].update(angle_point=angle)
        if arc['model'] != 'arc':
            arc = problem.fit('arc', maxiter=60)
        result['fits']['arc'] = arc
        if record['decision'] != 'reject':
            result.update(selected_model='angle_point_or_curve', selected_fit=angle, status='angle point or curve')
        else:
            refined = problem.fit('arc', initial=arc, maxiter=60)
            if refined['success'] and refined['rss'] <= arc['rss']:
                arc = refined
            result['fits']['arc'] = arc
            result.update(curve_established=True, selected_model='arc', selected_fit=arc, status='curve established')
            pending = []
            families = [f for f in TEST_FAMILIES[1:] if _gate_allowed(cluster, f)]
            levels = [0.05 / j for j in range(1, len(families) + 1)]
            for family in families:
                test = prepare_test(problem, family, arc)
                evidence, draws = _bootstrap_test(test, None, cache, 0.05, near_levels=levels)
                pending.append((test, evidence, draws))
                result['bootstrap_direct_used'] |= evidence['bootstrap_direct']
            ordered = sorted(range(len(pending)), key=lambda i: pending[i][1]['p'])
            proceed = True
            rejected = set()
            for rank, index in enumerate(ordered):
                evidence = pending[index][1]
                level = 0.05 / (len(pending) - rank)
                significant = proceed and evidence['p'] <= level and (evidence['statistic'] > _critical(pending[index][2], level))
                evidence.update(multiple_testing='Holm across gate-enabled structure families', decision_alpha=level, critical_value=_critical(pending[index][2], level), decision='reject' if significant else 'not significant')
                if significant:
                    rejected.add(index)
                else:
                    proceed = False
            for index, (test, evidence, draws) in enumerate(pending):
                result['tests'].append(evidence)
                if index in rejected:
                    fitted = test.best_fit()
                    result['fits'][fitted['model']] = fitted
                    result['significant_structures'].append(fitted['model'])
                    if result['selected_model'] == 'arc':
                        result.update(selected_model=fitted['model'], selected_fit=fitted, status='structure established')
    selected = result['selected_fit']
    if selected is not None and result['selected_model'] not in {'arc', 'angle_point_or_curve', 'line'}:
        refined = problem.fit(selected['model'], initial=selected, maxiter=60)
        if refined['success'] and observed_support_feasible(problem.stations, refined['model'], refined['parameters']) and np.isfinite(refined['rss']) and (refined['rss'] <= selected['rss']):
            result['selected_fit'] = refined
            result['fits'][selected['model']] = refined
    result['fit_search'] = 'bounded continuous refinement of selected model after finite-bank tests'
    result['fitted_separation'] = _fitted_separation(problem, result, zero_net)
    cache.per_cluster_direct += int(result['bootstrap_direct_used'])
    cache.clusters_tested += int(bool(result['tests']))
    result['flags'] += ['joint affine outer-tangent nuisance refit', 'finite-bank model choice; no continuous optimum claim']
    return result
