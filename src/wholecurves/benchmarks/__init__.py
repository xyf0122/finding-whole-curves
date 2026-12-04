"""Re-implementations of four published curve-identification methods, with the settings used in the paper.

    records = run('ai_tsai', xy)
    records = run('roca', xy, classifier=load_classifier('roca_held_out_IA'))

Each method returns one record per curve with its stations along xy, its turn
direction, deflection and radius. The implementations follow the published
descriptions; the modules name the source of every step.
"""
from pathlib import Path
import gzip, pickle

MODEL = Path(__file__).resolve().parents[1]/'model'
SETTINGS = {
    'ai_tsai': dict(spacing_m=5.0, tie_tol_m=0.2, delta_min_deg=5.0, r_max_m=float('inf'), defl_min_deg=0.0),
    'bejleri': dict(threshold_scale=1.0),
    'curvefinder': dict(threshold_degrees=1.25),
    'roca': dict(dp_tolerance_m=0.1, r_max_m=2000.0),
}
CLASSIFIERS = ('roca_same_state_IA', 'roca_same_state_KY', 'roca_same_state_PA',
               'roca_held_out_IA', 'roca_held_out_KY', 'roca_held_out_PA', 'roca_czech')


def load_classifier(name):
    """A trained ROCA classifier shipped with the package.

    roca_same_state_XX was trained on reference curves of state XX, roca_held_out_XX
    on the two other states, and roca_czech on the ROCA authors' training file.
    """
    if name not in CLASSIFIERS:
        raise ValueError('classifier must be one of '+', '.join(CLASSIFIERS))
    with gzip.open(MODEL/(name+'.pkl.gz'), 'rb') as stream:
        return pickle.load(stream)


def run(method, xy, road_id='road', *, state=None, classifier=None, **settings):
    """Curve records of one benchmark on one road, with the paper's settings unless overridden."""
    if method not in SETTINGS:
        raise ValueError('method must be one of '+', '.join(SETTINGS))
    chosen = dict(SETTINGS[method], **settings)
    if method == 'ai_tsai':
        from .ai_tsai import ai_records
        return ai_records(xy, road_id, **chosen)
    if method == 'curvefinder':
        from .curvefinder import curvefinder_records
        return curvefinder_records(xy, road_id, **chosen)
    if method == 'bejleri':
        from .bejleri import bejleri_records, speed_proxy
        speed = chosen.pop('speed_mph', None)
        return bejleri_records(xy, road_id, speed_mph=speed_proxy(state, road_id) if speed is None else speed, **chosen)
    from .roca import roca_records
    if classifier is None:
        raise ValueError('ROCA needs a classifier: load_classifier(name) or roca.train_from_vertex_file(path)')
    return roca_records(xy, road_id, classifier=classifier, **chosen)
