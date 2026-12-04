"""Rebuild the paper's tables from data/results.

    python scripts/reproduce_tables.py            writes tables/*.md and tables/tables.json
    python scripts/reproduce_tables.py --print    also prints the tables

Tables 1, 2, 3, B.2, B.3, C.1, C.2, E.2 and E.3. Values are computed from the
shipped counts and rates; nothing is copied from the paper.
"""
from pathlib import Path
import argparse, csv, gzip, io, json

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'data/results'
MILE = 1.609344
STATES = ('IA', 'KY', 'PA')
SAMPLINGS = ('uniform5', 'uniform10', 'uniform20', 'uniform30', 'clustered')
BENCHMARKS = ('AiTsai', 'ROCA', 'ROCA-CZ', 'ROCA-xstate', 'Bejleri', 'curvefinder')
NAMES = {'default': 'Ours', 'AiTsai': 'Ai–Tsai', 'ROCA': 'ROCA', 'ROCA-CZ': 'ROCA-CZ', 'ROCA-xstate': 'ROCA-xstate', 'Bejleri': 'Bejleri',
         'curvefinder': 'CurveFinder', 'AiTsai_tuned': 'Ai–Tsai, tuned', 'ROCA_tuned': 'ROCA, tuned', 'Bejleri_tuned': 'Bejleri, tuned',
         'ROCA-IA': 'ROCA-IA', 'ROCA-KY': 'ROCA-KY', 'ROCA-PA': 'ROCA-PA', 'repaired': 'Ours, repaired'}
SAFETY = 'safety R<=600'


def load(name):
    path = RESULTS/(name+'.csv')
    if path.exists():
        stream = open(path, encoding='utf8', newline='')
    else:
        stream = io.TextIOWrapper(gzip.open(RESULTS/(name+'.csv.gz')), encoding='utf8', newline='')
    with stream:
        return list(csv.DictReader(stream))


def pick(rows, **where):
    out = [r for r in rows if all(r.get(k, '') == v for k, v in where.items())]
    return out


def one(rows, **where):
    found = pick(rows, **where)
    if len(found) != 1:
        raise ValueError(f'{len(found)} rows for {where}')
    return found[0]


def num(value):
    return float(value)


# ---------------------------------------------------------------- simulated roads
def simulated(methods):
    rows = load('simulated_roads'); found = []; false = []
    for panel in ('gentle', 'sharp'):
        for method, tier, label in methods:
            cells = [int(one(rows, panel=panel, scenario=s, method=method, tier=tier)['detected_n']) for s in SAMPLINGS]
            found.append([panel.capitalize()+', found', label, *cells])
    for method, tier, label in methods:
        false.append(['False marks per mile (gentle panel)', label,
                      *[num(one(rows, panel='gentle', scenario=s, method=method, tier=tier)['false_marks_per_km'])*MILE for s in SAMPLINGS]])
    return found+false


def table_1a():
    methods = [('ours_default', 'combined', 'Ours, both tiers'), ('ours_default', 'curve', 'Ours, confirmed tier'), ('AiTsai', 'combined', 'Ai–Tsai'),
               ('ROCA', 'combined', 'ROCA'), ('Bejleri', 'combined', 'Bejleri'), ('curvefinder', 'combined', 'CurveFinder')]
    return dict(header=['Panel', 'Method', '16 ft', '33 ft', '66 ft', '98 ft', 'Clustered'], rows=simulated(methods))


def table_b2():
    methods = [('AiTsai_tuned', 'combined', 'Ai–Tsai, tuned'), ('ROCA_tuned', 'combined', 'ROCA, tuned'), ('Bejleri_tuned', 'combined', 'Bejleri, tuned')]
    return dict(header=['Panel', 'Method', '16 ft', '33 ft', '66 ft', '98 ft', 'Clustered'], rows=simulated(methods))


# ---------------------------------------------------------------- unseen counties
def standard(rows, state, metric, method, tier=None, **where):
    """One pooled rate of the unseen counties (no comparator, all visibility bins together)."""
    found = [r for r in rows if r['state'] == state and r['metric'] == metric and r['method'] == method and r['footprint'] == 'full'
             and not r['comparator'] and not r['lambda_bin'] and (tier is None or r['tier'] == tier)
             and all(r.get(k, '') == v for k, v in where.items())]
    if len(found) != 1:
        raise ValueError(f'{len(found)} rows for {state} {metric} {method} {tier} {where}')
    return found[0]


MEASURES = {'credit': dict(metric='detection', rule='c1_visible', population=SAFETY),
            'half': dict(metric='covered_half', population=SAFETY),
            'precision': dict(metric='survey_touch_precision', rule='c1_visible'),
            'false': dict(metric='false_marks_per_mile', rule='c1_visible'),
            'strict': dict(metric='strict_precision')}


def measure(rows, state, name, method, tier=None):
    value = num(standard(rows, state, method=method, tier=tier, **MEASURES[name])['value'])
    return value if name == 'false' else 100*value


def table_1b():
    rows = load('unseen_counties'); out = []
    for name, label, best in (('precision', 'Precision (%)', max), ('false', 'False marks per mile', min), ('strict', 'Strict precision (%)', max),
                              ('credit', 'Credit (%)', max)):
        for state in STATES:
            others = {m: measure(rows, state, name, m) for m in BENCHMARKS}
            winner = best(others, key=others.get)
            out.append([label, state, measure(rows, state, name, 'default', 'curve'),
                        None if name == 'strict' else measure(rows, state, name, 'default', 'combined'), (others[winner], NAMES[winner])])
    return dict(header=['Measure', 'State', 'Ours, confirmed tier', 'Ours, both tiers', 'Best benchmark'], rows=out)


def table_2():
    rows = [r for r in load('unseen_counties') if r['row_type'] == 'registered primary paired difference' and r['footprint'] == 'full']
    labels = (('credit_c1v', 'Credit (%)', 100, max), ('covered_half', 'Half covered (%)', 100, max),
              ('survey_touch_precision', 'Precision (%)', 100, max), ('false_marks_per_mile', 'False marks per mile', 1, min))
    out = []
    for state in STATES:
        for metric, label, scale, best in labels:
            part = {r['comparator']: r for r in rows if r['state'] == state and r['metric'] == metric}
            others = {m: num(part[m]['comparator_value'])*scale for m in BENCHMARKS}
            winner = best(others, key=others.get); d = part[winner]
            head = f"{state} ({d['county_n']} counties; {int(num(d['references'])):,} curves)" if metric == 'credit_c1v' else ''
            out.append([head, label, num(d['method_value'])*scale, *[others[m] for m in BENCHMARKS],
                        (num(d['value'])*scale, num(d['ci_low'])*scale, num(d['ci_high'])*scale)])
    return dict(header=['State', 'Measure', 'Ours', *[NAMES[m] for m in BENCHMARKS], 'Ours − best other [95 % CI]'], rows=out)


def table_3():
    rows = [r for r in load('crossing_tolerance') if r['cohort'] == 'unseen' and r['population'] == SAFETY]
    out = []
    for state in ('KY', 'PA'):
        for method, tier in (('default', 'combined'), ('ROCA', 'curve'), ('ROCA-xstate', 'curve'), ('Bejleri', 'curve'), ('AiTsai', 'curve')):
            out.append([state, NAMES[method], *[100*num(one(rows, state=state, method=method, tier=tier, tolerance=t)['credit_rate'])
                                                for t in ('1h', '1.5h', '2h', '3h', 'sign_only')]])
    return dict(header=['State', 'Method', '1', '1.5', '2', '3', 'No denial'], rows=out)


def table_b3():
    rows = load('unseen_counties'); out = []
    steps = [r for r in load('detection_steps') if r['cohort'] == 'unseen' and r['footprint'] == 'full' and r['population'] == SAFETY]
    for state in STATES:
        for method in ('AiTsai_tuned', 'ROCA_tuned', 'Bejleri_tuned'):
            half = 100*num(one(steps, state=state, metric='covered_half', method=method)['value'])
            out.append([state, NAMES[method], measure(rows, state, 'credit', method), half,
                        *[measure(rows, state, name, method) for name in ('precision', 'false', 'strict')]])
    return dict(header=['State', 'Method', 'Credit (%)', 'Half covered (%)', 'Precision (%)', 'False marks per mile', 'Strict precision (%)'], rows=out)


# ---------------------------------------------------------------- counties scored before registration
EARLIER = ('earlier_confirmatory', 'earlier_held_out', 'earlier_descriptive')


def pooled(rows, state, method, tier, **where):
    """Sum numerators and denominators over the three earlier groups of counties."""
    found = [r for r in rows if r['cohort'] in EARLIER and r['state'] == state and r['method'] == method and r['footprint'] == 'full'
             and (tier is None or r['tier'] == tier) and not r.get('lambda_bin') and all(r.get(k, '') == v for k, v in where.items())]
    if len(found) != 3 and not (state == 'IA' and len(found) == 2):
        raise ValueError(f'{len(found)} rows for {state} {method} {tier} {where}')
    return found


def table_c1():
    groups = load('county_groups'); steps = load('detection_steps'); out = []
    for state in STATES:
        for method, tier, label in (('default', 'combined', 'Ours, both tiers'), ('default', 'curve', 'Ours, confirmed tier'),
                                    *[(m, None, NAMES[m]) for m in BENCHMARKS]):
            credit = pooled(steps, state, method, tier, metric='credit_c1v', population=SAFETY)
            half = pooled(steps, state, method, tier, metric='covered_half', population=SAFETY)
            precision = pooled(groups, state, method, tier, metric='survey_touch_precision', rule='c1_visible')
            false = pooled(groups, state, method, tier, metric='false_marks_per_mile', rule='c1_visible')
            rate = lambda part: sum(num(r['numerator']) for r in part)/sum(num(r['denominator']) for r in part)
            head = ''
            if label == 'Ours, both tiers':
                head = f"{state} ({sum(int(r['county_n']) for r in credit)} counties; {int(sum(num(r['denominator']) for r in credit)):,} curves)"
            out.append([head, label, 100*rate(credit), 100*rate(half), 100*rate(precision),
                        sum(num(r['numerator']) for r in false)/sum(num(r['tangent_miles']) for r in false)])
    return dict(header=['State', 'Method', 'Credit (%)', 'Half covered (%)', 'Precision (%)', 'False marks per mile'], rows=out)


def table_c2():
    rows = load('runtime'); out = []
    for method, label in (('default', 'Ours'), ('curvefinder', 'CurveFinder'), ('AiTsai', 'Ai–Tsai'), ('ROCA', 'ROCA'), ('Bejleri', 'Bejleri'),
                          ('AiTsai_tuned', 'Ai–Tsai, tuned'), ('ROCA_tuned', 'ROCA, tuned'), ('Bejleri_tuned', 'Bejleri, tuned')):
        out.append([label, *[num(one(rows, state=s, method=method)['median_seconds']) for s in STATES],
                    *[num(one(rows, state=s, method=method)['seconds_per_10000_vertices']) for s in STATES]])
    return dict(header=['Method', 'IA, s', 'KY, s', 'PA, s', 'IA, s per 10,000 vertices', 'KY, s per 10,000 vertices', 'PA, s per 10,000 vertices'],
                rows=out)


# ---------------------------------------------------------------- reference curves and Czech roads
def table_e2():
    steps = load('detection_steps'); unseen = load('unseen_counties')
    def count(cohort, population):
        return [int(num(one(steps, cohort=cohort, state=s, footprint='full', metric='touch_any', population=population, method='default',
                                tier='combined')['denominator'])) for s in STATES]
    out = [['All 286 counties'], ['All curves', *count('all_counties', 'all')], ['Map-visible curves', *count('all_counties', 'map-visible')],
           ['Safety curves, radius ≤ 1,969 ft', *count('all_counties', SAFETY)], ['Safety curves, radius ≤ 984 ft', *count('all_counties', 'safety R<=300')],
           ['123 unseen counties'], ['All curves', *count('unseen', 'all')], ['Map-visible curves', *count('unseen', 'map-visible')],
           ['Safety curves, radius ≤ 984 ft', *count('unseen', 'safety R<=300')],
           ['Surveyed straight road for false marks (miles)',
            *[num(standard(unseen, s, 'false_marks_per_mile', 'default', 'combined', rule='c1_visible')['tangent_miles']) for s in STATES]]]
    return dict(header=['', 'Iowa', 'Kentucky', 'Pennsylvania'], rows=out)


def table_e3():
    rows = [r for r in load('czech_roads') if r['split'] == 'test' and r['status_scope'] == 'all']
    roads = [r for r in load('czech_roads_by_road') if r['split'] == 'test']
    out = []
    for method, tier, label in (('default', 'combined', 'Ours, frozen'), ('repaired', 'combined', 'Ours, repaired'), ('AiTsai', 'curve', 'Ai–Tsai'),
                                ('Bejleri', 'curve', 'Bejleri'), ('curvefinder', 'curve', 'CurveFinder'), ('ROCA-CZ', 'curve', 'ROCA-CZ'),
                                ('ROCA-IA', 'curve', 'ROCA-IA'), ('ROCA-KY', 'curve', 'ROCA-KY'), ('ROCA-PA', 'curve', 'ROCA-PA')):
        r = one(rows, method=method, tier=tier)
        processed = len({x['road'] for x in roads if x['method'] == method and x['route_status'].startswith('processed')}) \
            if method in ('default', 'repaired') else int(r['roads'])
        out.append([label, processed, *[100*num(r[k]) for k in ('touch_same_rate', 'covered_half_rate', 'mark_precision', 'vertex_agreement', 'credit_1h_rate')]])
    return dict(header=['Method', 'Roads processed', 'Curves touched (%)', 'Half covered (%)', 'Marks on expert curves (%)', 'Vertex agreement (%)',
                        'Credit, one chord (%)'], rows=out)


TABLES = {'1a': table_1a, '1b': table_1b, '2': table_2, '3': table_3, 'B.2': table_b2, 'B.3': table_b3, 'C.1': table_c1, 'C.2': table_c2,
          'E.2': table_e2, 'E.3': table_e3}


def text(cell):
    if cell is None: return '—'
    if isinstance(cell, tuple) and len(cell) == 3: return f'{cell[0]:.3g} [{cell[1]:.3g}, {cell[2]:.3g}]'
    if isinstance(cell, tuple): return f'{cell[0]:.3g} ({cell[1]})'
    if isinstance(cell, float): return f'{cell:.3g}' if abs(cell) < 100 else f'{cell:,.0f}'
    if isinstance(cell, int): return f'{cell:,}'
    return str(cell)


def markdown(table):
    lines = ['| '+' | '.join(table['header'])+' |', '|'+'---|'*len(table['header'])]
    lines += ['| '+' | '.join(text(c) for c in row)+' |' for row in table['rows']]
    return '\n'.join(lines)+'\n'


def build():
    return {name: function() for name, function in TABLES.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--print', action='store_true', help='print the tables')
    parser.add_argument('--out', default=str(ROOT/'tables'), help='output folder')
    args = parser.parse_args()
    tables = build(); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        (out/('table_'+name.replace('.', '').lower()+'.md')).write_text(f'Table {name}\n\n'+markdown(table), encoding='utf8')
        if args.print: print(f'Table {name}\n\n'+markdown(table))
    (out/'tables.json').write_text(json.dumps(tables, indent=1, ensure_ascii=False)+'\n', encoding='utf8')
    print(f'{len(tables)} tables written to {out}')
