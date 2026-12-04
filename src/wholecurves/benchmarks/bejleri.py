"""Bejleri et al. (2021): deflection thresholds by posted speed and vertex density."""
import numpy as np
import re
from .common import FT, _as_xy, _net_turn, _record
from ..geometry import stations, turning_angles
BEJLERI_TABLE1 = ((65, 1.25, 600.0), (55, 2.25, 560.0), (41, 2.5, 520.0), (31, 2.75, 480.0), (0, 3.75, 440.0))
BEJLERI_DEFAULTS = dict(density_standard_per_100ft=1.0, threshold_scale=1.0, max_deflection_deg=None)

def bejleri_bin(speed_mph):
    """Table 1 row for a posted speed (mph); 65-80 covers speeds above 80."""
    v = float(speed_mph)
    for low, angle, straight in BEJLERI_TABLE1:
        if v >= low:
            return (angle, straight)
    return BEJLERI_TABLE1[-1][1:]

def density_clusters(p, s):
    from scipy.spatial import cKDTree
    n = len(p)
    k = max(1, int(round(np.sqrt(n / 2))))
    labels = np.minimum(np.arange(n) * k // n, k - 1)
    for _ in range(200):
        counts = np.bincount(labels, minlength=k).astype(float)
        cent = np.c_[np.bincount(labels, p[:, 0], k), np.bincount(labels, p[:, 1], k)] / counts[:, None]
        new = cKDTree(cent).query(p)[1]
        if np.array_equal(new, labels):
            break
        present = np.unique(new)
        labels = np.searchsorted(present, new)
        k = len(present)
    chord = np.diff(s)
    own = np.zeros(n)
    own[:-1] += chord / 2
    own[1:] += chord / 2
    length_ft = np.bincount(labels, own, k) / FT
    count = np.bincount(labels, minlength=k)
    with np.errstate(divide='ignore'):
        per_cluster = np.where(length_ft > 0, count / (length_ft / 100.0), np.inf)
    return (labels, per_cluster[labels])

def _bejleri_radius(p, a, b):
    """Fig. 7(b): PC and PT are the first and last vertices above the threshold; the tangents are the chords PC'-PC and PT-PT' (PC', PT' the adjacent vertices below it) and meet at PI. The shorter of PI-PC and PI-PT is used on both sides (the virtual PT* or PC*), so R = T / tan(D/2) with D the deflection between the tangents (the total turn at the vertices PC..PT). Returns (R or None, D)."""
    u = p[a] - p[a - 1]
    v = p[b + 1] - p[b]
    defl = abs(_net_turn(p[a - 1:b + 2]))
    den = u[0] * v[1] - u[1] * v[0]
    if a == b or abs(den) < 1e-12 or defl <= 0 or (defl >= np.pi):
        return (None, defl)
    w = p[b] - p[a]
    t = (w[0] * v[1] - w[1] * v[0]) / den
    pi = p[a] + t * u
    tangent = min(np.linalg.norm(pi - p[a]), np.linalg.norm(pi - p[b]))
    return (float(tangent / np.tan(defl / 2)), defl)

def bejleri_records(xy, route_id='route', *, speed_mph, **params):
    """Bejleri et al. (2021) curves on one dissolved route piece."""
    cfg = dict(BEJLERI_DEFAULTS, **params)
    p = _as_xy(xy)
    if len(p) < 3:
        return []
    s = stations(p)
    base_angle, straight_ft = bejleri_bin(speed_mph)
    straight_m = straight_ft * FT
    _, dens = density_clusters(p, s)
    turns = np.r_[0.0, turning_angles(p), 0.0]
    defl = np.rad2deg(np.abs(turns))
    thr = cfg['threshold_scale'] * base_angle * cfg['density_standard_per_100ft'] / dens
    active = defl > thr
    if cfg['max_deflection_deg'] is not None:
        active &= defl < cfg['max_deflection_deg']
    active[[0, -1]] = False
    curves = []
    current = None
    straight_start = None
    for i in range(1, len(p) - 1):
        if active[i]:
            sign = np.sign(turns[i])
            if current is None:
                current = [[i, i, sign]]
            elif current[-1][2] == sign and straight_start is None:
                current[-1][1] = i
            else:
                current.append([i, i, sign])
            straight_start = None
        elif current is not None:
            if straight_start is None:
                straight_start = i
            if s[i + 1] - s[current[-1][1]] > straight_m:
                curves.append(current)
                current = None
                straight_start = None
    if current is not None:
        curves.append(current)
    records = []
    for number, curve in enumerate(curves):
        groups = []
        for seg in curve:
            if groups and groups[-1][-1][2] == seg[2]:
                groups[-1].append(seg)
            else:
                groups.append([seg])
        ctype = 'horizontal angle point' if len(curve) == 1 and curve[0][0] == curve[0][1] else 'independent horizontal curve' if len(curve) == 1 else 'reverse curve' if len(groups) > 1 else 'compound curve'
        for group in groups:
            a, b = (group[0][0], group[-1][1])
            lo, hi = (a - 1, a + 1) if a == b else (a, b)
            radius, total = _bejleri_radius(p, a, b)
            sign = group[0][2]
            records.append(_record('bej', route_id, len(records), s[lo], s[hi], p[lo], p[hi], sign, sign * total, radius, s[hi] - s[lo], ['published-method reimplementation', 'spiral flag not computed'], dict(method='Bejleri et al. 2021', curve_type=ctype, curved_segments=len(group), speed_mph=float(speed_mph), threshold_deg_unadjusted=float(base_angle), threshold_deg_adjusted=[float(t) for t in thr[a:b + 1]], straight_threshold_m=float(straight_m), parameters={k: v for k, v in cfg.items()}), 'bej_curve' + str(number)))
    return records

def speed_proxy(state, route_id):
    """Posted-speed class from the road identifier alone: 65 mph for an Interstate prefix in Iowa and Kentucky, otherwise 55 mph."""
    text = str(route_id).upper().strip()
    if state not in ('IA', 'KY'):
        return 55.0
    pattern = '^(?:I(?:NTERSTATE)?[ -]*\\d)' if state == 'IA' else '^(?:\\d{3}[-_ ]?)?I(?:NTERSTATE)?[ -]*\\d'
    return 65.0 if re.search(pattern, text) else 55.0
