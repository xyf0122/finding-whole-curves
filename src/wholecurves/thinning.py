"""Removal of vertices that were interpolated on straight chords, with the map back to the source vertices."""
from dataclasses import dataclass
import numpy as np
from .geometry import stations

@dataclass
class ThinningMap:
    xy: np.ndarray
    kept_indices: np.ndarray
    source_stations: np.ndarray
    solver_stations: np.ndarray
    tolerance: float

    @property
    def removed(self):
        return len(self.source_stations) - len(self.xy)

    def detached_copy(self):
        """Distinct publicly writable arrays for another of this map."""
        return ThinningMap(self.xy.copy(), self.kept_indices.copy(), self.source_stations.copy(), self.solver_stations.copy(), self.tolerance)

    def to_source_station(self, value):
        """Monotone piecewise-linear station map; no extrapolation."""
        value = np.asarray(value, float)
        if np.any((value < 0) | (value > self.solver_stations[-1])):
            raise ValueError('station outside solver route')
        return np.interp(value, self.solver_stations, self.source_stations[self.kept_indices])

    def to_solver_station(self, value):
        value = np.asarray(value, float)
        if np.any((value < 0) | (value > self.source_stations[-1])):
            raise ValueError('station outside source route')
        return np.interp(value, self.source_stations[self.kept_indices], self.solver_stations)

    def to_source_measure(self, value, source_measures):
        """Map through ALL original vertex measures, including removed ones."""
        m = np.asarray(source_measures, float)
        if m.shape != self.source_stations.shape or not np.isfinite(m).all():
            raise ValueError('finite source M required at every original vertex')
        return np.interp(self.to_source_station(value), self.source_stations, m)

def _same_retained_map(xy, mapping):
    """Reuse only an unmodified retained object within its originating call."""
    if mapping is not None and xy is mapping.xy and (not mapping.removed):
        return mapping
    return thin_interpolated(xy)

def thin_interpolated(xy):
    """: iteratively remove precision-collinear interior vertices."""
    from .lineage import coordinate_precision
    p = np.asarray(xy, float)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or (not np.isfinite(p).all()):
        raise ValueError('finite (n,2) route required')
    original = stations(p)
    tol = coordinate_precision(p)
    unique = np.flatnonzero(np.r_[True, np.any(np.diff(p, axis=0) != 0, axis=1)])
    if len(unique) < 2:
        raise ValueError('at least two distinct vertices required')
    q = p[unique]
    v = q[2:] - q[:-2]
    w = q[1:-1] - q[:-2]
    length2 = np.sum(v * v, axis=1)
    dot = np.sum(w * v, axis=1)
    distance = abs(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0])
    if not np.any((length2 > 0) & (dot > 0) & (dot < length2) & (distance <= tol * np.sqrt(length2))):
        return ThinningMap(q, unique, original, stations(q), tol)
    stack = []
    for index in unique:
        stack.append(int(index))
        while len(stack) >= 3:
            a, b, c = p[stack[-3:]]
            v = c - a
            w = b - a
            length2 = float(v @ v)
            if length2 == 0:
                break
            t = float(w @ v / length2)
            distance = abs(v[0] * w[1] - v[1] * w[0]) / np.sqrt(length2)
            if not (0 < t < 1 and distance <= tol):
                break
            stack.pop(-2)
    ids = np.asarray(stack, int)
    q = p[ids]
    return ThinningMap(q, ids, original, stations(q), tol)
