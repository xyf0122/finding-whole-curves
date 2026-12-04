"""ROCA (Andrasik and Bil 2016; Bil et al. 2018): naive Bayes vertex classes with kernel densities."""
from scipy.stats import ks_2samp
import numpy as np
from .common import _as_xy, _net_turn, _record, _runs, kasa_fit
from ..geometry import stations, turning_angles
ROCA_DEFAULTS = dict(dp_tolerance_m=0.1, r_max_m=2000.0, ks_alpha=0.05, max_loops=10)

def douglas_peucker(xy, tolerance):
    """Douglas-Peucker (1973) line generalization; returns kept indices."""
    p = np.asarray(xy, float)
    n = len(p)
    if n <= 2 or tolerance <= 0:
        return np.arange(n)
    keep = np.zeros(n, bool)
    keep[[0, -1]] = True
    stack = [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        seg = p[b] - p[a]
        length = np.hypot(*seg)
        rel = p[a + 1:b] - p[a]
        if length > 0:
            dist = np.abs(seg[0] * rel[:, 1] - seg[1] * rel[:, 0]) / length
        else:
            dist = np.hypot(rel[:, 0], rel[:, 1])
        k = int(np.argmax(dist))
        if dist[k] > tolerance:
            keep[a + 1 + k] = True
            stack += [(a, a + 1 + k), (a + 1 + k, b)]
    return np.flatnonzero(keep)

def roca_features(p):
    """Andrasik & Bil (2016) Table 1, evaluated at every vertex of p."""
    p = np.asarray(p, float)
    n = len(p)
    a1 = np.zeros(n)
    if n >= 3:
        a1[1:-1] = np.rad2deg(np.abs(turning_angles(p)))
    pad = np.r_[0.0, 0.0, a1, 0.0, 0.0]
    ca3 = pad[1:-3] + pad[2:-2] + pad[3:-1]
    ca5 = pad[:-4] + ca3 + pad[4:]
    rcc = np.full(n, np.inf)
    roc = np.full(n, np.inf)
    if n >= 3:
        chord = np.linalg.norm(p[2:] - p[:-2], axis=1)
        s = np.sin(np.deg2rad(a1[1:-1]))
        with np.errstate(divide='ignore', invalid='ignore'):
            rcc[1:-1] = np.where(s > 0, chord / (2 * s), np.inf)
        tang = np.full((n, 2), np.nan)
        tang[1:-1] = (p[2:] - p[:-2]) / chord[:, None]
        if n >= 5:
            dt = np.linalg.norm(tang[3:-1] - tang[1:-3], axis=1)
            with np.errstate(divide='ignore', invalid='ignore'):
                roc[2:-2] = np.where(dt > 0, chord[1:-1] / dt, np.inf)
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    dist = np.r_[d, d[-1:]] if len(d) else np.zeros(n)
    return np.c_[a1, ca3, ca5, rcc, roc, dist]

def _transform(features):
    f = np.array(features, float, copy=True)
    f[:, 3:] = np.log10(np.clip(np.nan_to_num(f[:, 3:], posinf=1000000.0), 0.1, 1000000.0))
    return f

class BinnedKDE:
    """Univariate Gaussian kernel density on a 2048-bin grid (binned KDE)."""

    def __init__(self, values, lo, hi, pooled_sd, bins=2048):
        v = np.asarray(values, float)
        h = max(float(np.std(v)) * len(v) ** (-0.2), 0.01 * pooled_sd, 1e-06)
        pad = 4 * h
        self.edges = np.linspace(lo - pad, hi + pad, bins + 1)
        width = self.edges[1] - self.edges[0]
        counts, _ = np.histogram(v, self.edges)
        half = min(int(np.ceil(4 * h / width)), bins // 2 - 1)
        x = np.arange(-half, half + 1) * width
        kernel = np.exp(-0.5 * (x / h) ** 2)
        dens = np.convolve(counts, kernel / kernel.sum(), mode='same') / (len(v) * width)
        self.centres = (self.edges[:-1] + self.edges[1:]) / 2
        self.density = np.maximum(dens, 1e-12)
        self.bandwidth = h

    def __call__(self, x):
        return np.interp(x, self.centres, self.density, left=1e-12, right=1e-12)

class RocaClassifier:
    """Naive Bayes with univariate kernel densities per class and feature (Bil et al. 2018 Eq. 1-4; John & Langley kernel estimation)."""

    def __init__(self, priors='frequency'):
        if priors not in ('frequency', 'equal'):
            raise ValueError(priors)
        self.priors = priors

    def fit(self, features, labels):
        x = _transform(features)
        y = np.asarray(labels, int)
        if set(np.unique(y)) != {0, 1}:
            raise ValueError('training needs both tangent (0) and curve (1) vertices')
        self.kdes = {}
        for c in (0, 1):
            self.kdes[c] = [BinnedKDE(x[y == c, k], x[:, k].min(), x[:, k].max(), float(np.std(x[:, k])) or 1.0) for k in range(x.shape[1])]
        freq = y.mean()
        self.log_prior = {1: np.log(freq if self.priors == 'frequency' else 0.5), 0: np.log(1 - freq if self.priors == 'frequency' else 0.5)}
        self.n_train = dict(curve=int(y.sum()), tangent=int((1 - y).sum()))
        return self

    def log_posterior_ratio(self, features):
        """log P(curve|EV) - log P(tangent|EV) up to the common Z."""
        x = _transform(features)
        out = np.full(len(x), self.log_prior[1] - self.log_prior[0])
        for k in range(x.shape[1]):
            out += np.log(self.kdes[1][k](x[:, k])) - np.log(self.kdes[0][k](x[:, k]))
        return out

    def predict(self, features):
        return self.log_posterior_ratio(features) > 0

def geometric_circle_fit(points):
    """Least-squares (geometric) circle, Gander, Golub & Strebel (1994): Gauss-Newton from the Kasa start; returns (cx, cy, R) or R = inf."""
    q = np.asarray(points, float)
    cx, cy, r = kasa_fit(q)
    if not np.isfinite(r):
        return (cx, cy, r)
    c = np.array([cx, cy])
    for _ in range(20):
        d = q - c
        dist = np.hypot(d[:, 0], d[:, 1])
        if np.any(dist == 0):
            break
        jac = -d / dist[:, None]
        res = dist - dist.mean()
        jm = jac - jac.mean(axis=0)
        step, *_ = np.linalg.lstsq(jm, -res, rcond=None)
        c = c + step
        if np.linalg.norm(step) < 1e-09 * max(1.0, dist.mean()):
            break
    dist = np.hypot(*(q - c).T)
    return (float(c[0]), float(c[1]), float(dist.mean()))

def _ks_pvalue(x, y):
    """Two-sample Kolmogorov-Smirnov p-value (scipy 'auto' method); scipy's notice when the exact method falls back to the asymptotic one is muted."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        return float(ks_2samp(x, y).pvalue)

def _roca_parts(cls, turns, roc, alpha):
    """Curves from runs of curve vertices after heuristics 4 and 3."""
    parts = []
    for a, b in _runs(cls):
        cuts = [k for k in range(a, b) if turns[k] * turns[k + 1] < 0]
        for lo0, hi0 in zip([a] + [k + 1 for k in cuts], cuts + [b]):
            pending = [(lo0, hi0)]
            while pending:
                lo, hi = pending.pop()
                best, tests = (None, 0)
                for k in range(lo + 2, hi - 2):
                    x, y = (roc[lo:k + 1], roc[k + 1:hi + 1])
                    x, y = (x[np.isfinite(x)], y[np.isfinite(y)])
                    if len(x) and len(y):
                        tests += 1
                        pv = _ks_pvalue(x, y)
                        if best is None or pv < best[0]:
                            best = (pv, k)
                if best is not None and best[0] < alpha / tests:
                    pending += [(lo, best[1]), (best[1] + 1, hi)]
                else:
                    parts.append((lo, hi))
    return sorted(parts)

def _roca_support(p, a, b):
    """Points used for a curve's circle: its curve vertices, widened to the adjacent vertices when it has fewer than three."""
    lo, hi = (a - 1, b + 1) if b - a < 2 else (a, b)
    return p[max(lo, 0):min(hi, len(p) - 1) + 1]

def roca_classify(p, classifier, cfg):
    """Vertex classes and curves after the 2016 post-processing loop (Sec. 2.4)."""
    feats = roca_features(p)
    cls = classifier.predict(feats)
    cls[[0, -1]] = False
    roc = feats[:, 4]
    turns = np.r_[0.0, turning_angles(p), 0.0] if len(p) >= 3 else np.zeros(len(p))
    alpha = cfg['ks_alpha']

    def ks_same(x, y):
        x, y = (x[np.isfinite(x)], y[np.isfinite(y)])
        if len(x) < 1 or len(y) < 1:
            return True
        return _ks_pvalue(x, y) >= alpha

    def radius_ok(a, b):
        radius = geometric_circle_fit(_roca_support(p, a, b))[2]
        return bool(np.isfinite(radius) and radius <= cfg['r_max_m'])
    for _ in range(cfg['max_loops']):
        before = cls.copy()
        for a, b in _roca_parts(cls, turns, roc, alpha):
            if not radius_ok(a, b):
                cls[a:b + 1] = False
        runs = _runs(cls)
        for (a, b), (c, d) in zip(runs, runs[1:]):
            if c == b + 2 and ks_same(roc[a:b + 1], roc[c:d + 1]):
                cls[b + 1] = True
        cls[[0, -1]] = False
        if np.array_equal(before, cls):
            break
    curves = []
    for a, b in _roca_parts(cls, turns, roc, alpha):
        if radius_ok(a, b):
            curves.append((a, b))
        else:
            cls[a:b + 1] = False
    return (cls, curves, feats)

def roca_vertex_classes(xy, classifier, **params):
    """Fidelity helper: (kept original indices, naive Bayes classes, classes after the 2016 heuristics) on the DP-generalized vertices of xy."""
    cfg = dict(ROCA_DEFAULTS, **params)
    raw = _as_xy(xy)
    keep = douglas_peucker(raw, cfg['dp_tolerance_m'])
    p = raw[keep]
    raw_cls = classifier.predict(roca_features(p))
    cls, _, _ = roca_classify(p, classifier, cfg)
    return (keep, raw_cls, cls)

def roca_records(xy, route_id='route', *, classifier, **params):
    """ROCA curves on one piece: DP generalization -> six EVs -> naive Bayes vertex classes -> 2016 heuristics -> one mark per curve run."""
    cfg = dict(ROCA_DEFAULTS, **params)
    raw = _as_xy(xy)
    if len(raw) < 3:
        return []
    keep = douglas_peucker(raw, cfg['dp_tolerance_m'])
    p = raw[keep]
    if len(p) < 3:
        return []
    s = stations(raw)[keep]
    cls, curves, feats = roca_classify(p, classifier, cfg)
    records = []
    for a, b in curves:
        lo, hi = (a - 1, b + 1) if a == b else (a, b)
        fit = geometric_circle_fit(_roca_support(p, a, b))
        net = _net_turn(p[a - 1:b + 2])
        sign = np.sign(net) or 1.0
        delta = float(sign * (s[hi] - s[lo]) / fit[2])
        records.append(_record('roca', route_id, len(records), s[lo], s[hi], p[lo], p[hi], sign, delta, fit[2], s[hi] - s[lo], ['published-method reimplementation'], dict(method='ROCA 2018 / Andrasik-Bil 2016', curve_vertices=[int(keep[k]) for k in range(a, b + 1)], parameters={k: float(v) for k, v in cfg.items()}, dp_kept=int(len(keep)), classifier_training=getattr(classifier, 'n_train', None)), 'roca_curve' + str(len(records))))
    return records

def roca_training_rows(xy, curve_supports, dp_tolerance_m=ROCA_DEFAULTS['dp_tolerance_m'], domain=None):
    raw = _as_xy(xy)
    keep = douglas_peucker(raw, dp_tolerance_m)
    p = raw[keep]
    s = stations(raw)[keep]
    label = np.zeros(len(p), int)
    for lo, hi in curve_supports:
        label[(s >= lo) & (s <= hi)] = 1
    label[[0, -1]] = 0
    rows = roca_features(p)
    if domain is not None:
        inside = np.zeros(len(p), bool)
        for lo, hi in domain:
            inside |= (s >= lo) & (s <= hi)
        rows, label = (rows[inside], label[inside])
    return (rows, label)

def roca_training_from_labels(xy, labels, dp_tolerance_m=ROCA_DEFAULTS['dp_tolerance_m']):
    """Training rows from expert vertex classes (ROCA training file): the section is generalized (ROCA Fig. 4 step 2) and kept vertices keep their expert class."""
    p = np.asarray(xy, float)
    y = np.asarray(labels, int)
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0]
    p, y = (p[keep], y[keep])
    kept = douglas_peucker(p, dp_tolerance_m)
    return (roca_features(p[kept]), y[kept])

def read_roca_vertices(path):
    """Read ROCA's published vertex files (training-data.txt, testing-data-vertices.txt): tab-separated id, x, y, class (1 = curve), EPSG 5514 metres. Returns {section id: (xy, classes)} in file order."""
    rows = {}
    with open(path, encoding='utf-8-sig') as handle:
        header = handle.readline().split()
        if [h.lower() for h in header[:4]] != ['id', 'x', 'y', 'class']:
            raise ValueError('unexpected ROCA vertex header: ' + ' '.join(header))
        for line in handle:
            if line.strip():
                key, x, y, c = line.split()[:4]
                rows.setdefault(key, []).append((float(x), float(y), int(c)))
    return {k: (np.array([r[:2] for r in v]), np.array([r[2] for r in v], int)) for k, v in rows.items()}

def train_from_vertex_file(path, priors='equal', dp_tolerance_m=0.1):
    """Train a ROCA classifier on expert vertex classes in the published file format (id, x, y, class)."""
    features = []
    labels = []
    for xy, classes in read_roca_vertices(path).values():
        x, y = roca_training_from_labels(xy, classes, dp_tolerance_m)
        features.append(x)
        labels.append(y)
    return RocaClassifier(priors).fit(np.concatenate(features), np.concatenate(labels))
