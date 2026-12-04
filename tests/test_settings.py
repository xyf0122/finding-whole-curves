"""config/settings.json states the values the code uses."""
from pathlib import Path
import json

from wholecurves import benchmarks, map_check, pipeline, settings

CONFIG = json.loads((Path(__file__).resolve().parents[1]/'config/settings.json').read_text(encoding='utf8'))


def test_model_settings():
    assert CONFIG['model'] == pipeline.DEFAULTS
    assert CONFIG['seed'] == pipeline.SEED
    assert CONFIG['model']['admission']['default'] == settings.DEFAULT_ADMISSION
    assert CONFIG['model']['admission']['screening'] == settings.SCREENING_ADMISSION
    assert tuple(CONFIG['presets']) == settings.PRESETS


def test_map_check_settings():
    assert CONFIG['map_check'] == dict(safety_factor=map_check.SAFETY, roughness_quantile=map_check.QUANTILE,
                                       minimum_roughness_values=map_check.MIN_COUNT)


def test_safety_filter():
    filters = settings.OutputFilters()
    assert CONFIG['safety_filter']['radius_ft'] == filters.r_max_ft
    assert CONFIG['safety_filter']['deflection_deg'] == filters.delta_min_deg
    assert round(filters.r_max_ft*0.3048, 1) == CONFIG['safety_filter']['radius_m']


def test_benchmark_settings():
    plain = {k: {a: ('inf' if b == float('inf') else b) for a, b in v.items()} for k, v in benchmarks.SETTINGS.items()}
    assert CONFIG['benchmarks'] == plain


def test_fitted_files_load():
    model = pipeline.fitted_model()
    assert set(model) == {'calibration', 'empirical', 'shift', 'learned'}
    for name in benchmarks.CLASSIFIERS:
        assert benchmarks.load_classifier(name) is not None
