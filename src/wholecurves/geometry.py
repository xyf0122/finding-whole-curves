"""Chords, headings, turning angles and circle geometry of a polyline."""
from scipy.special import fresnel
import numpy as np

def chords(points):
    return np.linalg.norm(np.diff(np.asarray(points, float), axis=0), axis=1)

def stations(points):
    """Cumulative polyline chord length, not the truth's arc-length station."""
    return np.r_[0.0, np.cumsum(chords(points))]

def headings(points):
    d = np.diff(np.asarray(points, float), axis=0)
    return np.arctan2(d[:, 1], d[:, 0])

def turning_angles(points):
    a = np.diff(headings(points))
    return (a + np.pi) % (2 * np.pi) - np.pi

def circumradius(p0, p1, p2):
    """Unsigned radii; collinear or coincident triples have infinite radius."""
    a, b, c = (np.asarray(p1) - p0, np.asarray(p2) - p1, np.asarray(p2) - p0)
    cross = a[..., 0] * c[..., 1] - a[..., 1] * c[..., 0]
    num = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) * np.linalg.norm(c, axis=-1)
    return np.divide(num, 2 * abs(cross), out=np.full_like(num, np.inf), where=cross != 0)

def sagitta(chord, radius):
    c, r = (np.asarray(chord), np.asarray(radius))
    return c * c / 4 / (r + np.sqrt(np.maximum(r * r - c * c / 4, 0.0)))

def sagitta_proxy(chord, turning):
    """exact for equal adjacent chords on a circle; unsigned."""
    return np.asarray(chord) / 2 * np.tan(abs(np.asarray(turning)) / 4)

def _nonlinear_displacement(t, k, r):
    """clothoid displacement for nonzero rates on float64 array operands."""
    scale = np.sqrt(np.pi / abs(r))
    v0 = k / r / scale
    s0, c0 = fresnel(v0)
    s1, c1 = fresnel(v0 + t / scale)
    return scale * np.exp(-0.5j * k * k / r) * (c1 - c0 + 1j * np.sign(r) * (s1 - s0))

def curvature_geometry(u, k0, rate):
    """Physical displacement, heading and curvature for k(s)=k0+rate*s."""
    u, k0, rate = np.broadcast_arrays(np.asarray(u, dtype=float), np.asarray(k0, dtype=float), np.asarray(rate, dtype=float))
    heading = k0 * u + rate * u * u / 2
    displacement = np.empty(u.shape, complex)
    linear = rate == 0
    h = k0[linear] * u[linear]
    displacement[linear] = u[linear] * np.sinc(h / (2 * np.pi)) * np.exp(0.5j * h)
    if np.any(~linear):
        r = rate[~linear]
        k = k0[~linear]
        t = u[~linear]
        displacement[~linear] = _nonlinear_displacement(t, k, r)
    return (displacement, heading, k0 + rate * u)
