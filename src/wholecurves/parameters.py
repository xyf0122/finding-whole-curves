"""Curve parameter conventions and unit constants."""
from collections.abc import Mapping
import math
import numpy as np
INTERNATIONAL_FOOT_M = 0.3048
PI_LIMIT = math.radians(170.0)
DERIVED = ('tangent', 'external', 'middle', 'long_chord', 'degree')

def get(record, name, default=None):
    """Read a deployed dataclass or its serialized mapping without mutation."""
    return record.get(name, default) if isinstance(record, Mapping) else getattr(record, name, default)

def finite(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None

def xy_point(value):
    try:
        point = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return tuple(map(float, point)) if point.shape == (2,) and np.isfinite(point).all() else None

def circular_parameters(radius_m, delta_rad):
    """Simple circular values in metres/radians, except degree in degrees/100 ft."""
    radius, delta = (finite(radius_m), finite(delta_rad))
    radius = radius if radius is not None and radius > 0 else None
    out = dict(radius=radius, delta=delta, length=None, **dict.fromkeys(DERIVED))
    if radius is not None:
        out['degree'] = finite(5729.578 * INTERNATIONAL_FOOT_M / radius)
    if radius is None or delta is None or abs(delta) >= math.pi:
        return out
    angle = abs(delta)
    sine = math.sin(angle / 4)
    out.update(length=finite(radius * angle), tangent=finite(radius * math.tan(angle / 2)), external=finite(radius * (2 * sine * sine / math.cos(angle / 2))), middle=finite(2 * radius * sine * sine), long_chord=finite(2 * radius * math.sin(angle / 2)))
    return out

def chord_pi(pc_xy, pt_xy, delta_rad):
    """Circular tangent intersection from endpoint chord and signed Delta."""
    pc, pt, delta = (xy_point(pc_xy), xy_point(pt_xy), finite(delta_rad))
    if pc is None or pt is None or delta is None or (abs(delta) >= PI_LIMIT):
        return None
    chord = np.asarray(pt) - pc
    if not np.any(chord):
        return None
    with np.errstate(over='ignore', invalid='ignore'):
        result = (np.asarray(pc) + pt) / 2 + 0.5 * math.tan(delta / 2) * np.array([chord[1], -chord[0]])
    return xy_point(result)
