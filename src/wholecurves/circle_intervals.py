"""Interval arithmetic for circle fits."""
from numba import njit
from numba.core.errors import NumbaError
import math
import numpy as np
_strict = njit(cache=False, parallel=False, fastmath=False, error_model='numpy')
_COMPONENT_MIN = 2.0 ** (-100)
_COMPONENT_MAX = 2.0 ** 100
_OPERATION_MIN = 2.0 ** (-800)
_OPERATION_MAX = 2.0 ** 800

@_strict
def _outward(lower, upper, lower_exact_zero, upper_exact_zero):
    if not (np.isfinite(lower) and np.isfinite(upper) and (lower <= upper)):
        return (np.nan, np.nan)
    if lower == 0 and (not lower_exact_zero) or (upper == 0 and (not upper_exact_zero)) or (lower != 0 and (not _OPERATION_MIN <= abs(lower) <= _OPERATION_MAX)) or (upper != 0 and (not _OPERATION_MIN <= abs(upper) <= _OPERATION_MAX)):
        return (np.nan, np.nan)
    return (np.nextafter(lower, -np.inf) if lower != 0 else 0.0, np.nextafter(upper, np.inf) if upper != 0 else 0.0)

@_strict
def _add(a, b):
    return _outward(a[0] + b[0], a[1] + b[1], a[0] == -b[0], a[1] == -b[1])

@_strict
def _subtract(a, b):
    return _outward(a[0] - b[1], a[1] - b[0], a[0] == b[1], a[1] == b[0])

@_strict
def _scale(interval, scalar):
    lo, hi = interval if scalar >= 0 else (interval[1], interval[0])
    return _outward(lo * scalar, hi * scalar, lo == 0 or scalar == 0, hi == 0 or scalar == 0)

@_strict
def _divide(a, b):
    if not (np.isfinite(a[0]) and np.isfinite(a[1]) and (b[0] > 0 or b[1] < 0)):
        return (np.nan, np.nan)
    lo, hi = (np.inf, -np.inf)
    for numerator in a:
        for denominator in b:
            quotient = numerator / denominator
            if not np.isfinite(quotient) or (quotient == 0 and numerator != 0) or (quotient != 0 and (not _OPERATION_MIN <= abs(quotient) <= _OPERATION_MAX)):
                return (np.nan, np.nan)
            lo, hi = (min(lo, quotient), max(hi, quotient))
    return _outward(lo, hi, True, True)

@_strict
def _squared_norm(x, y):
    return _add(_scale((x, x), x), _scale((y, y), y))

@_strict
def _safe_component(value):
    return value == 0 or _COMPONENT_MIN <= abs(value) <= _COMPONENT_MAX

@_strict
def _safe_center(interval):
    lo, hi = interval
    return lo == 0 and hi == 0 or _COMPONENT_MIN <= lo <= hi <= _COMPONENT_MAX or -_COMPONENT_MAX <= lo <= hi <= -_COMPONENT_MIN

@_strict
def _dyadic_upper(value):
    return math.ldexp(1.0, math.frexp(value)[1])

@_strict
def _reject_seed(p, i, tolerance):
    x, y = (p[i + 1, 0] - p[i, 0], p[i + 1, 1] - p[i, 1])
    ux, uy = (p[i + 2, 0] - p[i, 0], p[i + 2, 1] - p[i, 1])
    vx, vy = (p[i + 3, 0] - p[i, 0], p[i + 3, 1] - p[i, 1])
    if not (_safe_component(x) and _safe_component(y) and _safe_component(ux) and _safe_component(uy) and _safe_component(vx) and _safe_component(vy)):
        return False
    q_bound = _dyadic_upper(max(abs(x), abs(y), abs(ux), abs(uy), abs(vx), abs(vy)))
    det = _subtract(_scale((ux, ux), vy), _scale((uy, uy), vx))
    det_lower = max(det[0], -det[1])
    if not np.isfinite(det_lower) or det_lower <= tolerance * max(4 * q_bound, 1.0):
        return False
    uu, vv = (_squared_norm(ux, uy), _squared_norm(vx, vy))
    denominator = _scale(det, 2.0)
    cx = _divide(_subtract(_scale(uu, vy), _scale(vv, uy)), denominator)
    cy = _divide(_subtract(_scale(vv, ux), _scale(uu, vx)), denominator)
    if not (_safe_center(cx) and _safe_center(cy)):
        return False
    if cx[0] == 0 and cx[1] == 0 and (cy[0] == 0) and (cy[1] == 0):
        return False
    bound = _dyadic_upper(max(q_bound, abs(cx[0]), abs(cx[1]), abs(cy[0]), abs(cy[1])))
    numerator = _subtract(_squared_norm(x, y), _add(_scale(cx, 2 * x), _scale(cy, 2 * y)))
    if not (np.isfinite(numerator[0]) and np.isfinite(numerator[1])):
        return False
    minimum = max(numerator[0], -numerator[1])
    if minimum <= 0:
        return False
    lower = _divide((minimum, minimum), (8 * bound, 8 * bound))[0]
    return np.isfinite(lower) and lower > 8 * tolerance

@_strict
def _seed_mask(p, tolerance):
    rejected = np.zeros(max(0, len(p) - 3), dtype=np.bool_)
    for i in range(len(rejected)):
        rejected[i] = _reject_seed(p, i, tolerance)
    return rejected

def seed_mask(p, tolerance):
    """First invocation compiles naturally. Unsupported compilation uses scalar verification."""
    try:
        return _seed_mask(p, tolerance)
    except (NumbaError, OSError):
        return None
