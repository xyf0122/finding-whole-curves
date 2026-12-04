"""Calibration cells and intervals of the bend test."""
from dataclasses import replace
from math import isfinite
from math import radians
import numpy as np
from .segmentation import apply_conformal, stratum

def sharp_key(record):
    radius, length = stratum(record)
    return f'R{radius}/L{length}/S{int(abs(record.delta) >= radians(60.0))}'

def layer_retained_spacing(routes):
    """Median retained chord spacing across every input route, without inventory."""
    lengths = [np.diff(route.source_mapping.solver_stations) for route in routes if len(route.source_mapping.solver_stations) > 1]
    return float(np.median(np.concatenate(lengths))) if lengths else None

def spacing_bin(record):
    spacing = record.fit_diagnostics.get('layer_retained_h')
    if spacing is None or not isfinite(spacing) or spacing <= 0:
        return None
    return str(int(np.searchsorted([2.0, 4.0, 8.0], record.length / spacing, side='right')))

def predicted_cell(record):
    """Use the original retained L/h and turn bin edges on observable estimates."""
    code = spacing_bin(record)
    if code is None or not np.isfinite(record.delta):
        return None
    turn = int(np.searchsorted([20.0, 60.0], abs(np.degrees(record.delta)), side='right'))
    return f'LH{code}/turn{turn}'

def intervals(record, model, lineage):
    """Apply a within-lineage quantile to unchanged estimates and model scales."""
    layer = model[lineage]
    requested = predicted_cell(record)
    key = requested if requested in layer['cells'] else 'all'
    source = f'calibration roads / {lineage} / {key}'
    cal = {'source': source, 'alpha': layer['alpha'], 'strata': {'all': layer['cells'][key]}}
    out = replace(record, fit_diagnostics=dict(record.fit_diagnostics), measurements=dict(record.measurements))
    apply_conformal(out, cal)
    out.fit_diagnostics['conformal'].update(lineage=lineage, stratum=key, requested_cell=requested, fallback=requested != key)
    out.tag = f'inferred (split conformal, {lineage})'
    return out

def layer_stratum(lineage):
    """A positive densification flag precedes mixed lineage; neither uses inventory or region."""
    label = lineage['layer_class']
    flags = set(lineage['layer_flags'])
    if 'densified_after_digitising' in flags:
        return label + ' / densified'
    if 'mixed_lineage' in flags:
        return label + ' / mixed'
    return label + ' / unmixed'
