"""Compiled recurrences of the dynamic programs."""
from functools import lru_cache
from typing import NamedTuple
import numpy as np

class _Compiled(NamedTuple):
    suffix_gram: object
    hinge_information: object
    pelt_parents: object

@lru_cache(maxsize=1)
def compiled():
    """Create dispatchers on first eligible use. Compilation occurs at the call."""
    try:
        from numba import njit
    except (ImportError, OSError):
        return None
    strict = njit(cache=False, fastmath=False, error_model='numpy')
    return _Compiled(strict(_suffix_gram), strict(_hinge_information), strict(_pelt_parents))

def _suffix_gram(design, transition, gain, variance):
    """Backward suffix quadratic, preserving the matrix update before the state update."""
    n, columns = design.shape
    gram = np.zeros((n + 1, columns, columns), np.float64)
    linear = np.zeros(columns, np.float64)
    quadratic = 0.0
    for i in range(n - 1, -1, -1):
        a = transition[i]
        k = gain[i]
        p = a * (1.0 - k)
        inv = 1.0 / variance[i]
        factor = inv + quadratic * k * k
        for j in range(columns):
            for h in range(columns):
                gram[i, j, h] = gram[i + 1, j, h] + factor * (design[i, j] * design[i, h]) + k * (design[i, j] * linear[h] + linear[j] * design[i, h])
        term = quadratic * k * p - a * inv
        for j in range(columns):
            linear[j] = p * linear[j] + term * design[i, j]
        quadratic = a * a * inv + quadratic * p * p
    return gram

def _hinge_information(transition, process, level, white, x, span, scale, zero):
    """fixed lateral frame and finite grid. Preserve each knot and covariance."""
    count, n = transition.shape
    result = np.empty((count, n - 2), np.float64)
    uncertain = np.zeros((count, n - 2), np.bool_)
    for j in range(count):
        gain = np.empty(n, np.float64)
        inverse = np.empty(n, np.float64)
        m0 = np.empty(n, np.float64)
        m1 = np.empty(n, np.float64)
        state0 = state1 = posterior = 0.0
        i00 = i01 = i11 = 0.0
        for i in range(n):
            a = transition[j, i]
            prior = level[j] if i == 0 else a * a * posterior + process[j, i]
            inv = 1.0 / np.maximum(prior + white[j], 1e-20)
            k = prior * inv
            e0 = 1.0 - a * state0
            e1 = x[i] - a * state1
            i00 += e0 * e0 * inv
            i01 += e0 * e1 * inv
            i11 += e1 * e1 * inv
            state0 = a * state0 + k * e0
            state1 = a * state1 + k * e1
            m0[i] = state0
            m1[i] = state1
            gain[i] = k
            inverse[i] = inv
            posterior = (1.0 - k) * prior
        det = i00 * i11 - i01 * i01
        a00 = a01 = a11 = b0 = b1 = c = 0.0
        for i in range(n - 1, 0, -1):
            a = transition[j, i]
            k = gain[i]
            inv = inverse[i]
            p = a * (1.0 - k)
            u = x[i]
            factor = inv + c * k * k
            a00 += factor + 2.0 * k * b0
            a01 += factor * u + k * (b1 + u * b0)
            a11 += factor * u * u + 2.0 * k * u * b1
            term = c * k * p - a * inv
            b0 = p * b0 + term
            b1 = p * b1 + term * u
            c = a * a * inv + c * p * p
            knot = i - 1
            if knot == 0:
                continue
            t = x[knot]
            linear = b1 - t * b0
            norm = a11 - 2.0 * t * a01 + t * t * a00
            cross0 = a01 - t * a00 + m0[knot] * linear
            cross1 = a11 - t * a01 + m1[knot] * linear
            profile = norm - (i11 * cross0 * cross0 - 2.0 * i01 * cross0 * cross1 + i00 * cross1 * cross1) / det
            result[j, knot - 1] = profile * span * span / scale[j]
            uncertain[j, knot - 1] = not zero[j] and (not np.isfinite(profile) or profile <= np.maximum(abs(norm) * 1e-10, 1e-24))
    return (result, uncertain)

def _pelt_parents(sums, penalty, cap):
    """Finite objectives, first minimum on ties, stable cap ordering as in NumPy."""
    n = sums.shape[1] - 1
    objective = np.full(n + 1, np.inf, np.float64)
    objective[0] = -penalty
    parent = np.zeros(n + 1, np.int64)
    active = np.empty(cap + 1, np.int64)
    active[0] = 0
    size = 1
    keep = np.empty(cap + 1, np.int64)
    order = np.empty(cap + 1, np.int64)
    scores = np.empty(cap + 1, np.float64)
    for end in range(2, n + 1):
        if end >= 4:
            active[size] = end - 2
            size += 1
        best = 0
        for j in range(size):
            i = active[j]
            w = sums[0, end] - sums[0, i]
            x = sums[1, end] - sums[1, i]
            xx = sums[2, end] - sums[2, i]
            y = sums[3, end] - sums[3, i]
            xy = sums[4, end] - sums[4, i]
            yy = sums[5, end] - sums[5, i]
            raw_det = w * xx - x * x
            det = np.maximum(raw_det, 1e-30)
            raw_cost = yy - (xx * y * y - 2.0 * x * y * xy + w * xy * xy) / det
            scores[j] = objective[i] + np.maximum(0.0, raw_cost)
            if not (np.isfinite(raw_det) and np.isfinite(raw_cost) and np.isfinite(scores[j])):
                return (parent, False)
            if scores[j] < scores[best]:
                best = j
        objective[end] = scores[best] + penalty
        if not np.isfinite(objective[end]):
            return (parent, False)
        parent[end] = active[best]
        count = 0
        for j in range(size):
            if scores[j] <= objective[end] + 1e-10:
                keep[count] = active[j]
                count += 1
        if count > cap:
            for j in range(size):
                pos = j
                while pos > 0 and scores[order[pos - 1]] > scores[j]:
                    order[pos] = order[pos - 1]
                    pos -= 1
                order[pos] = j
            for j in range(cap):
                keep[j] = active[order[j]]
            count = cap
        if count == 0:
            return (parent, False)
        for j in range(count):
            active[j] = keep[j]
        size = count
    return (parent, True)
