"""Published (coarse) ranges of the lookup materials under the registered range rule.

Usage: python deploy_lookup.py   (writes $RHEO_OUT/published_ranges.json)
"""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import LOOKUP as LOOKUP_DIR, OUT  # noqa: E402

DOMAIN = dict(K=(1e-3, 100.), rho=(800., 1600.), tau_y=(0., 200.), n=(.25, 1.5), lam=(0., .1))

LOOKUP = LOOKUP_DIR / 'literature_rheology.csv'
INFERRED = ('Wheat starch suspension 35 wt%',)

# material -> (CSV material class, formulation regex or None, Newtonian?)
MATERIALS = {
    'Water': ('Water', None, True),
    'Glycerol-water 50 wt%': ('Glycerol-water mixture', r'^50 wt%', True),
    'Glycerol-water 70 wt%': ('Glycerol-water mixture', r'^70 wt%', True),
    'Glycerol-water 85 wt%': ('Glycerol-water mixture', r'^85 wt%', True),
    'Glycerol': ('Glycerol (anhydrous)', None, True),
    'Honey': ('Honey', r'^(?!ling heather)', True),
    'Glucose syrup': ('Corn syrup (glucose syrup)', r'GlucoWheat|GlucoSweet|Karo|corn syrup', True),
    'Xanthan 0.1 wt%': ('Xanthan gum solution', r'^0\.1', False),
    'Xanthan 0.25 wt%': ('Xanthan gum solution', r'2500 ppm|0\.3 wt%', False),
    'Xanthan 0.5 wt%': ('Xanthan gum solution', r'^0\.5', False),
    'Xanthan 1 wt%': ('Xanthan gum solution', r'^1', False),
    'Carbopol about 0.1 wt%': ('Carbopol gel', r'0\.1 wt%|0\.12 wt%|1 g/L', False),
    'Carbopol 0.2-0.3 wt%': ('Carbopol gel', r'2\.2 g/L|3 g/L', False),
    'Carbopol 0.6 wt%': ('Carbopol gel', r'6 g/L', False),
    'Tomato ketchup': ('Tomato ketchup', r'^commercial', False),
    'Mayonnaise': ('Mayonnaise', r'^commercial', False),
    'Hand-sanitizer gel': ('Hand-sanitizer gel', r'^commercial', False),
    'Hair gel': ('Hair gel', None, False),
    'Shampoo': ('Shampoo', None, False),
    'Molasses': ('Molasses', None, True),
    # so Carbopol 0.6 wt% and hair gel are back
    'Wheat starch suspension 20 wt%': ('Wheat starch suspension (unheated)', None, False),
    'PVA-borax slime': ('PVA-borax gel (slime)', None, False),
    'Chocolate milk': ('Chocolate milk drink', None, False),
    'Golden syrup': ('Golden syrup', None, True),
    'Silicone oil': ('Silicone oil (PDMS)', None, True),
    'Dulce de leche': ('Dulce de leche', None, False),
    'Milk starch pudding': ('Milk starch pudding', None, False),
    'Custard dessert': ('Custard-type dairy dessert', None, False),
    'Creamy salad dressing': ('Creamy salad dressing', None, False),
    'Italian salad dressing': ('Italian salad dressing', None, False),
    'Cosmetic cream': ('Cosmetic cream', None, False),
    'Body lotion': ('Body lotion', None, False),
    'Apple puree': ('Apple puree', None, False),
    'Heavy cream': ('Heavy cream', None, False),
    'Drinking kefir': ('Drinking kefir', None, False),
    'Tomato puree': ('Tomato puree', None, False),
}


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        m = re.match(r'\s*([0-9.eE+-]+)\s*-\s*([0-9.eE+-]+)', str(value))
        return (float(m.group(1)), float(m.group(2))) if m else None


def _temperature_ok(t):
    s = str(t)
    if s.startswith('approx. 20') or s.startswith('approx. 19'):
        return True
    m = re.match(r'\s*([0-9.]+)', s)
    return bool(m) and 20.0 <= float(m.group(1)) <= 25.0


def _span(values):
    flat = []
    for v in values:
        flat += list(v) if isinstance(v, tuple) else [v]
    return (min(flat), max(flat)) if flat else None


def build(material, return_rows=False):
    cls, pattern, newtonian = MATERIALS[material]
    d = pd.read_csv(LOOKUP)
    rows = d[d['material'] == cls]
    if pattern:
        rows = rows[rows['formulation'].str.contains(pattern, regex=True)]
    rows = rows[~rows['notes'].astype(str).str.contains('LOW CONFIDENCE')]
    flags = []
    timed = rows[rows['temperature_C'].map(_temperature_ok)]
    if len(timed):
        rows = timed
    else:
        flags.append('no row at 20-25 C; rows without temperature used')
    box, sources = {}, {}
    if newtonian:
        K = [_num(v) for v in rows['K_Pa_s_n'] if _num(v) is not None]
        box['K'] = _span(K); sources['K'] = rows['citation'].nunique()
        box['n'] = (0.95, 1.05); box['tau_y'] = (0.0, 1.0)
    else:
        hb = rows[rows['model'].astype(str).str.contains('Herschel|HB|Bingham', case=False) & rows['K_Pa_s_n'].map(lambda v: _num(v) is not None)]
        kn = hb if len(hb) else rows[rows['K_Pa_s_n'].map(lambda v: _num(v) is not None)]
        if not len(hb):
            flags.append('K and n from power-law fits')
        box['K'] = _span([_num(v) for v in kn['K_Pa_s_n']]); box['n'] = _span([_num(v) for v in kn['n'] if _num(v) is not None])
        sources['K'] = sources['n'] = kn['citation'].nunique()
        ty_rows = rows[rows['model'].astype(str).str.contains('Herschel|HB|Bingham|vane|yield', case=False) & rows['tau_y_Pa'].map(lambda v: _num(v) is not None)]
        ty = [_num(v) for v in ty_rows['tau_y_Pa']]
        if ty:
            box['tau_y'] = _span(ty); sources['tau_y'] = ty_rows['citation'].nunique()
        else:
            box['tau_y'] = (0.0, 1.0); flags.append('no yield-stress measurement; tau_y set to [0, 1] Pa')
    # R5 single-source widening
    if sources.get('K', 2) < 2 and box.get('K'):
        box['K'] = (box['K'][0] / 2, box['K'][1] * 2); flags.append('K widened (single source)')
    if not newtonian and sources.get('n', 2) < 2 and box.get('n'):
        box['n'] = (box['n'][0] - .05, box['n'][1] + .05); flags.append('n widened (single source)')
    if not newtonian and sources.get('tau_y', 2) < 2 and box['tau_y'][1] > 1:
        box['tau_y'] = (box['tau_y'][0] / 1.5, box['tau_y'][1] * 1.5); flags.append('tau_y widened (single source)')
    for name in ('K', 'n'):
        if box.get(name) is None:
            box[name] = DOMAIN[name]; flags.append(f'{name} not found; full domain')
    rho = [_num(v) for v in rows['rho_kg_m3'] if _num(v) is not None]
    box['rho'] = (min(rho) * .98, max(rho) * 1.02) if rho else DOMAIN['rho']
    if not rho:
        flags.append('density not found; full domain')
    box['lam'] = DOMAIN['lam']
    if return_rows:
        return box, flags, rows['citation'].nunique(), len(rows), rows
    return box, flags, rows['citation'].nunique(), len(rows)


def main():
    """Published ranges of all lookup materials; the inferred range of the 35 wt% starch suspension is carried over."""
    table = []
    for material in MATERIALS:
        box, flags, n_src, n_rows = build(material)
        table.append(dict(material=material, rows=n_rows, sources=n_src,
                          range={k: [float(v[0]), float(v[1])] for k, v in box.items()}, flags=flags))
        print(f"{material:32s} K {box['K'][0]:8.3g}-{box['K'][1]:<8.3g} n {box['n'][0]:.2f}-{box['n'][1]:.2f} "
              f"tau_y {box['tau_y'][0]:6.1f}-{box['tau_y'][1]:<6.1f}")
    registered = json.loads((LOOKUP_DIR / 'registration/lookup_decisions_20261113.json').read_text())
    table += [r for r in registered if r['material'] in INFERRED]
    (OUT / 'published_ranges.json').write_text(json.dumps(table, indent=2) + '\n')


if __name__ == '__main__':
    main()
