"""Comparable curve features on one fixed, non-extrapolated real-time window."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import trapezoid

WEIGHTS = dict(curve=.55, slope=.20, time=.15, fixed=.10)


def clean_curve(t, y):
    t, y = np.asarray(t, float), np.asarray(y, float)
    if t.shape != y.shape or t.ndim != 1 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(y)):
        raise ValueError('curve must contain paired finite times and values')
    order = np.argsort(t)
    t, y = t[order], y[order]
    unique, inverse = np.unique(t, return_inverse=True)
    y = np.bincount(inverse, weights=y) / np.bincount(inverse)
    if len(unique) < 3:
        raise ValueError('curve needs at least three unique samples')
    return unique, y


def crossing(t, y, target):
    """First upward threshold crossing; never normalize by the last reading."""
    if y[0] >= target:
        return None, 'at_or_before_window'
    hits = np.flatnonzero((y[:-1] < target) & (y[1:] >= target))
    if not len(hits):
        return None, 'unreached'
    i = hits[0]
    return float(t[i] + (target-y[i]) * (t[i+1]-t[i]) / (y[i+1]-y[i])), 'observed'


def comparison_window(simulations, repeats, max_shift):
    """Same domain for every lambda, repeat and admissible shift."""
    start = max(0., *(t[0]+max_shift for t, _ in simulations), *(t[0] for t, _ in repeats))
    end = min(*(t[-1]-max_shift for t, _ in simulations), *(t[-1] for t, _ in repeats))
    if end-start < 2.:
        raise ValueError('less than 2 seconds of common coverage after shift margins')
    return float(start), float(end)


def features(t, y):
    """All features use the supplied common grid, including shifted simulation."""
    start, end = float(t[0]), float(t[-1])
    f = PchipInterpolator(t, y, extrapolate=False)
    fixed = {f'mass_at_{x:g}s_pct': float(f(x)) for x in (1., 2., 5., 10., 20., 40.) if start <= x <= end}
    fixed['mass_at_window_end_pct'] = float(y[-1])
    fixed['mean_mass_pct'] = float(trapezoid(y, t)/(end-start))
    slopes = {}
    for lo, hi in ((.5, 2.), (2., 5.), (5., 10.)):
        if start <= lo and hi <= end:
            xx = np.linspace(lo, hi, 31)
            slopes[f'slope_{lo:g}_{hi:g}_pct_per_s'] = float(np.polyfit(xx, f(xx), 1)[0])
    if not slopes:
        slopes['slope_window_pct_per_s'] = float(np.polyfit(t, y, 1)[0])
    times = {f't{q}_s': crossing(t, y, q) for q in (25, 50, 75)}
    return dict(fixed=fixed, slope=slopes, time=times)


class CurveComparison:
    """Cache one repeat; all loss terms honor the same candidate time shift.

    delta > 0 evaluates simulation at (real time + delta). Real observed
    threshold times receive a boundary-distance penalty if simulation is
    censored. Thresholds already crossed or unreached in the real window do
    not contribute to time loss; their statuses remain in the report.
    """
    def __init__(self, real_t, real_y, window):
        self.window = window
        self.grid = np.linspace(*window, max(101, int((window[1]-window[0])*10)+1))
        self.real = PchipInterpolator(real_t, real_y, extrapolate=False)(self.grid)
        self.real_features = features(self.grid, self.real)
        self.active_times = [k for k, (_, state) in self.real_features['time'].items() if state == 'observed']
        self.weights = {k: v for k, v in WEIGHTS.items() if k != 'time' or self.active_times}
        norm = sum(self.weights.values())
        self.weights = {k: v/norm for k, v in self.weights.items()}

    def evaluate(self, interpolator, delta):
        sim = np.asarray(interpolator(self.grid+delta))
        if not np.all(np.isfinite(sim)):
            raise ValueError('comparison would extrapolate')
        sf, rf = features(self.grid, sim), self.real_features
        terms = dict(curve=float(np.mean(np.abs(sim-self.real))/100.))
        terms['slope'] = float(np.mean([abs(sf['slope'][k]-v)/max(abs(v), 1.) for k, v in rf['slope'].items()]))
        terms['fixed'] = float(np.mean([abs(sf['fixed'][k]-v)/100. for k, v in rf['fixed'].items()]))
        time_errors = []
        for key in self.active_times:
            value, state = sf['time'][key]
            if value is None:
                value = self.window[0] if state == 'at_or_before_window' else self.window[1]
            time_errors.append(abs(value-rf['time'][key][0])/(self.window[1]-self.window[0]))
        terms['time'] = float(np.mean(time_errors)) if time_errors else None
        loss = sum(w*terms[k] for k, w in self.weights.items())
        return float(loss), terms, sf
